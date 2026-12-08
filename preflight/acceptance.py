"""Deterministic acceptance matrix and scale probe.

This module turns the operational acceptance criteria into executable checks:

* incompatible evidence combinations must always produce ``blocked``
  (zero false allowances);
* legal mixed driver/CUDA/NCCL/operator combinations must have a false
  rejection rate below one percent;
* a large in-process preflight run must stay inside the ten-second budget.

The harness uses synthetic evidence derived from the maintained ABI catalog.
It does not touch GPUs, training libraries, NCCL or the network.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .auditor import PreflightAuditor
from .evidence import EvidenceBundle
from .graph import CompatibilityGraphBuilder

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "tests" / "fixtures" / "cluster" / "abi_catalog.json"

DIGEST_GOOD = "sha256:" + "a" * 64
DIGEST_OLD = "sha256:" + "b" * 64
DIGEST_OTHER = "sha256:" + "c" * 64
IMAGE_GOOD = "sha256:" + "d" * 64

PERFORMANCE_BUDGET_SECONDS = 10.0
MAX_FALSE_REJECTION_RATE = 0.01


class NullStore:
    """In-memory store used by the matrix; no audit file is written."""

    def append(self, envelope: Dict[str, Any]) -> Dict[str, Any]:
        envelope["sequence"] = 1
        return envelope


def load_catalog(path: Optional[Path] = None) -> Dict[str, Any]:
    catalog_path = Path(path or CATALOG_PATH)
    return json.loads(catalog_path.read_text(encoding="utf-8"))


def _library(
    node_id: str,
    soname: str,
    kind: str,
    version: str,
    abi_id: str = "",
    family: str = "",
    **extra: Any,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "node": node_id,
        "soname": soname,
        "path": "/opt/evidence/%s" % soname,
        "version": version,
        "kind": kind,
    }
    if abi_id:
        record["abi_id"] = abi_id
    if family:
        record["family"] = family
    record.update(extra)
    return record


def golden_bundle(catalog: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build one fully compatible one-node evidence bundle."""
    catalog = catalog if catalog is not None else load_catalog()
    node_id = "node-good"
    return {
        "abi_catalog": catalog,
        "sbom": {
            "image": "registry.internal/training/acceptance",
            "tag": "matrix",
            "digest": IMAGE_GOOD,
            "components": [],
        },
        "frameworks": [
            {
                "name": "pytorch",
                "version": "2.4.1+cu124",
                "build_summary": "sha256:" + "f" * 64,
                "source_commit": "acceptance-pt241",
                "requires": {
                    "cuda": {
                        "abi_id": "cuda-12.4",
                        "family": "cuda12",
                        "version": "12.4",
                        "min_runtime": "12.0",
                    },
                    "nccl": {"abi_id": "nccl-2.21", "family": "nccl2", "version": "2.21"},
                    "cxx11_abi": {
                        "abi_id": "cxx11abi-1",
                        "family": "cxx11",
                        "version": "1",
                        "tags": {"GLIBCXX_USE_CXX11_ABI": "1"},
                    },
                    "driver_min_version": "525.60.13",
                },
            }
        ],
        "operators": {
            "operator_builds": [
                {
                    "name": "fused_attention",
                    "package": "custom_ops_attn",
                    "version": "1.2.0",
                    "build_summary": DIGEST_GOOD,
                    "source_commit": "acceptance-op-1",
                    "toolchain": "gcc-11.4.0",
                    "cuda_version": "12.4.1",
                    "cuda_abi_id": "cuda-12.4",
                    "nccl_abi_id": "nccl-2.21",
                    "cxx11_abi": "1",
                    "archs": ["sm_90", "sm_80"],
                }
            ]
        },
        "nodes": [
            {
                "node_id": node_id,
                "hostname": "acceptance-good",
                "labels": {"role": "trainer", "matrix": "golden"},
                "image_digest": IMAGE_GOOD,
                "health": "healthy",
                "driver": {
                    "version": "550.54.14",
                    "max_cuda_version": "12.4",
                    "capabilities": ["sm_90", "nvlink", "nccl_p2p", "cuda_graphs"],
                },
                "gpus": [
                    {
                        "index": 0,
                        "name": "NVIDIA H100 80GB HBM3",
                        "compute_capability": "9.0",
                        "memory_mb": 81920,
                    }
                ],
                "operators": [
                    {
                        "name": "fused_attention",
                        "package": "custom_ops_attn",
                        "version": "1.2.0",
                        "build_summary": DIGEST_GOOD,
                        "cxx11_abi": "1",
                        "archs": ["sm_90", "sm_80"],
                    }
                ],
            }
        ],
        "libraries": [
            _library(node_id, "libcuda.so.550.54.14", "driver", "550.54.14"),
            _library(
                node_id,
                "libcudart.so.12.4.1",
                "cuda_runtime",
                "12.4.1",
                "cuda-12.4",
                "cuda12",
            ),
            _library(
                node_id,
                "libnccl.so.2.21.5",
                "nccl",
                "2.21.5",
                "nccl-2.21",
                "nccl2",
            ),
            _library(
                node_id,
                "libnccl-net-ib.so",
                "nccl_net_plugin",
                "2.21.5",
                transport="ib",
                nccl_interface="ncclNet_v12",
                built_against_abi="nccl-2.21",
            ),
        ],
        "tasks": [
            {
                "task_id": "acceptance-task",
                "name": "Acceptance one-node training task",
                "required_nodes": 1,
                "framework": {"name": "pytorch", "version": "2.4.1+cu124"},
                "driver": {
                    "min_version": "525.60.13",
                    "required_capabilities": ["sm_90", "nccl_p2p"],
                },
                "cuda": {"abi_id": "cuda-12.4", "family": "cuda12", "version": "12.4", "fallback": "allow"},
                "nccl": {"abi_id": "nccl-2.21", "family": "nccl2", "version": "2.21", "fallback": "deny"},
                "nccl_plugin": {"interface": "ncclNet_v12"},
                "operators": [
                    {
                        "name": "fused_attention",
                        "package": "custom_ops_attn",
                        "build_summary": DIGEST_GOOD,
                    }
                ],
                "collective": {"uniform_nccl_abi": True},
                "non_fallback_conditions": [
                    "driver_capability",
                    "operator_build_summary",
                    "nccl_abi_exact",
                    "nccl_plugin_abi",
                    "cxx11_abi",
                ],
            }
        ],
    }


@dataclass
class MatrixCase:
    name: str
    expected: str
    mutate: Optional[Callable[[Dict[str, Any]], None]] = None
    codes: Tuple[str, ...] = ()
    category: str = "mixed"


@dataclass
class MatrixOutcome:
    name: str
    category: str
    expected: str
    actual: str
    passed: bool
    missing_codes: List[str] = field(default_factory=list)
    blocking_codes: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "expected": self.expected,
            "actual": self.actual,
            "passed": self.passed,
            "missing_codes": self.missing_codes,
            "blocking_codes": self.blocking_codes,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


def _find_library(raw: Dict[str, Any], kind: str, soname_contains: str = "") -> Dict[str, Any]:
    for library in raw["libraries"]:
        if library.get("kind") == kind and (
            not soname_contains or soname_contains in library.get("soname", "")
        ):
            return library
    raise KeyError("library not found: %s %s" % (kind, soname_contains))


def _set_driver_version(version: str) -> Callable[[Dict[str, Any]], None]:
    def mutate(raw: Dict[str, Any]) -> None:
        raw["nodes"][0]["driver"]["version"] = version
        driver_lib = _find_library(raw, "driver")
        driver_lib["version"] = version
        driver_lib["soname"] = "libcuda.so.%s" % version
    return mutate


def _cuda_variant(
    abi_id: str,
    version: str,
    soname: str,
    max_cuda: str = "12.4",
    fallback: str = "allow",
) -> Callable[[Dict[str, Any]], None]:
    def mutate(raw: Dict[str, Any]) -> None:
        cuda_lib = _find_library(raw, "cuda_runtime")
        cuda_lib.update(
            abi_id=abi_id,
            family="cuda11" if abi_id.startswith("cuda-11") else "cuda12",
            version=version,
            soname=soname,
        )
        raw["nodes"][0]["driver"]["max_cuda_version"] = max_cuda
        raw["tasks"][0]["cuda"]["fallback"] = fallback
    return mutate


def _a100_node(raw: Dict[str, Any]) -> None:
    node = raw["nodes"][0]
    node["driver"].update(
        version="550.54.14",
        max_cuda_version="12.4",
        capabilities=["sm_80", "nvlink", "nccl_p2p"],
    )
    node["gpus"] = [
        {"index": 0, "name": "NVIDIA A100-SXM4-80GB", "compute_capability": "8.0", "memory_mb": 81920}
    ]


def _a100_profile(raw: Dict[str, Any]) -> None:
    _a100_node(raw)
    raw["tasks"][0]["driver"]["required_capabilities"] = ["sm_80", "nccl_p2p"]


def _legal_sample(index: int) -> MatrixCase:
    profiles = [
        {
            "name": "h100-exact",
            "driver": "550.54.14",
            "max_cuda": "12.4",
            "caps": ["sm_90", "nvlink", "nccl_p2p"],
            "gpu": ("NVIDIA H100 80GB HBM3", "9.0"),
            "required": ["sm_90", "nccl_p2p"],
            "cuda": ("cuda-12.4", "12.4.1", "libcudart.so.12.4.1"),
        },
        {
            "name": "a100-sm80",
            "driver": "525.60.13",
            "max_cuda": "12.4",
            "caps": ["sm_80", "nvlink", "nccl_p2p"],
            "gpu": ("NVIDIA A100-SXM4-80GB", "8.0"),
            "required": ["sm_80", "nccl_p2p"],
            "cuda": ("cuda-12.4", "12.4.1", "libcudart.so.12.4.1"),
        },
        {
            "name": "gpu-capability-evidence",
            "driver": "535.183.06",
            "max_cuda": "12.4",
            "caps": ["nvlink", "nccl_p2p"],
            "gpu": ("NVIDIA H100 80GB HBM3", "9.0"),
            "required": ["sm_90", "nccl_p2p"],
            "cuda": ("cuda-12.1", "12.1.4", "libcudart.so.12.1.4"),
        },
        {
            "name": "cuda126-forward",
            "driver": "560.28.03",
            "max_cuda": "12.6",
            "caps": ["sm_90", "nvlink", "nccl_p2p"],
            "gpu": ("NVIDIA H100 80GB HBM3", "9.0"),
            "required": ["sm_90", "nccl_p2p"],
            "cuda": ("cuda-12.6", "12.6.0", "libcudart.so.12.6.0"),
        },
        {
            "name": "a100-cuda121-fallback",
            "driver": "570.86.16",
            "max_cuda": "12.4",
            "caps": ["sm_80", "nvlink", "nccl_p2p"],
            "gpu": ("NVIDIA A100-SXM4-80GB", "8.0"),
            "required": ["sm_80", "nccl_p2p"],
            "cuda": ("cuda-12.1", "12.1.4", "libcudart.so.12.1.4"),
        },
    ]
    profile = profiles[index % len(profiles)]
    nccl_version = ["2.21.5", "2.21.0", "2.21.99"][index % 3]
    plugin_version = ["2.21.5", "1.3.0", "9.9.9"][index % 3]

    def mutate(raw: Dict[str, Any]) -> None:
        node = raw["nodes"][0]
        node["node_id"] = "node-sample-%03d" % index
        node["hostname"] = "sample-%03d" % index
        node["driver"].update(version=profile["driver"], max_cuda_version=profile["max_cuda"],
                               capabilities=list(profile["caps"]))
        node["gpus"] = [
            {"index": 0, "name": profile["gpu"][0], "compute_capability": profile["gpu"][1],
             "memory_mb": 81920}
        ]
        raw["tasks"][0]["driver"]["required_capabilities"] = list(profile["required"])
        cuda_abi, cuda_version, cuda_soname = profile["cuda"]
        cuda_lib = _find_library(raw, "cuda_runtime")
        cuda_lib.update(abi_id=cuda_abi, family="cuda12", version=cuda_version, soname=cuda_soname)
        nccl_lib = _find_library(raw, "nccl")
        nccl_lib["version"] = nccl_version
        plugin = _find_library(raw, "nccl_net_plugin")
        plugin["version"] = plugin_version
        for library in raw["libraries"]:
            if library.get("node") == "node-good":
                library["node"] = node["node_id"]

    return MatrixCase(
        name="legal-sample-%03d-%s" % (index, profile["name"]),
        expected="runnable",
        mutate=mutate,
        category="legal-combination",
    )


def explicit_cases() -> List[MatrixCase]:
    cases: List[MatrixCase] = [
        MatrixCase("legal-golden", "runnable", category="legal-baseline"),
        MatrixCase("legal-driver-floor-exact", "runnable", _set_driver_version("525.60.13"),
                   category="legal-driver"),
        MatrixCase("legal-driver-newer", "runnable", _set_driver_version("580.65.06"),
                   category="legal-driver"),
        MatrixCase(
            "legal-sm90-from-gpu-report",
            "runnable",
            lambda raw: raw["nodes"][0]["driver"]["capabilities"].remove("sm_90"),
            category="legal-driver",
        ),
        MatrixCase("legal-a100-sm80", "runnable", _a100_profile, category="legal-hardware"),
        MatrixCase(
            "legal-cuda-121-minor-fallback",
            "runnable",
            _cuda_variant("cuda-12.1", "12.1.4", "libcudart.so.12.1.4"),
            category="legal-cuda",
        ),
        MatrixCase(
            "legal-cuda-120-family-fallback",
            "runnable",
            _cuda_variant("cuda-12.0", "12.0.1", "libcudart.so.12.0.1"),
            category="legal-cuda",
        ),
        MatrixCase(
            "legal-cuda-126-forward-fallback",
            "runnable",
            _cuda_variant("cuda-12.6", "12.6.0", "libcudart.so.12.6.0", max_cuda="12.6"),
            category="legal-cuda",
        ),
        MatrixCase(
            "legal-nccl-patch-version-same-abi",
            "runnable",
            lambda raw: _find_library(raw, "nccl") .update(version="2.21.99"),
            category="legal-nccl",
        ),
        MatrixCase(
            "legal-plugin-version-string-relabeled",
            "runnable",
            lambda raw: _find_library(raw, "nccl_net_plugin").update(version="9.9.9"),
            category="legal-nccl-plugin",
        ),
        MatrixCase(
            "legal-unregistered-digest-with-local-cxx-and-arch",
            "runnable",
            lambda raw: (
                raw["operators"]["operator_builds"].clear(),
                raw["nodes"][0]["operators"][0].update(
                    build_summary=DIGEST_OTHER, cxx11_abi="1", archs=["sm_90"]
                ),
                raw["tasks"][0]["operators"][0].update(build_summary=DIGEST_OTHER),
            ),
            category="legal-operator",
        ),
        MatrixCase(
            "legal-pinned-image-digest",
            "runnable",
            lambda raw: raw["tasks"][0].update(image_digest=IMAGE_GOOD),
            category="legal-image",
        ),

        MatrixCase(
            "blocked-unhealthy-node",
            "blocked",
            lambda raw: raw["nodes"][0].update(health="unhealthy"),
            ("NODE_UNHEALTHY",),
            "incompatible-health",
        ),
        MatrixCase(
            "blocked-image-digest-mismatch",
            "blocked",
            lambda raw: raw["tasks"][0].update(image_digest="sha256:" + "e" * 64),
            ("IMAGE_DIGEST_MISMATCH",),
            "incompatible-image",
        ),
        MatrixCase(
            "blocked-driver-too-old",
            "blocked",
            _set_driver_version("525.60.12"),
            ("DRIVER_VERSION_TOO_OLD",),
            "incompatible-driver",
        ),
        MatrixCase(
            "blocked-driver-version-missing",
            "blocked",
            _set_driver_version(""),
            ("DRIVER_VERSION_TOO_OLD",),
            "incompatible-driver",
        ),
        MatrixCase(
            "blocked-driver-max-cuda-too-old",
            "blocked",
            lambda raw: raw["nodes"][0]["driver"].update(max_cuda_version="12.1"),
            ("DRIVER_CUDA_TOO_OLD",),
            "incompatible-driver",
        ),
        MatrixCase(
            "blocked-sm90-capability-on-a100",
            "blocked",
            _a100_node,
            ("DRIVER_CAPABILITY_MISSING",),
            "incompatible-driver",
        ),
        MatrixCase(
            "blocked-sm100-capability-on-h100",
            "blocked",
            lambda raw: raw["tasks"][0]["driver"].update(
                required_capabilities=["sm_100", "nccl_p2p"]
            ),
            ("DRIVER_CAPABILITY_MISSING",),
            "incompatible-driver",
        ),
        MatrixCase(
            "blocked-cuda-major-family",
            "blocked",
            lambda raw: (
                _cuda_variant("cuda-11.8", "11.8.0", "libcudart.so.11.8.0")(raw),
                raw["tasks"][0]["cuda"].update(min_runtime="11.0"),
            ),
            ("CUDA_MAJOR_ABI_MISMATCH",),
            "incompatible-cuda",
        ),
        MatrixCase(
            "blocked-cuda-unregistered-same-family",
            "blocked",
            _cuda_variant("cuda-12.99", "12.99.0", "libcudart.so.12.99.0"),
            ("ABI_UNVERIFIED",),
            "incompatible-cuda",
        ),
        MatrixCase(
            "blocked-cuda-fallback-denied",
            "blocked",
            _cuda_variant("cuda-12.1", "12.1.4", "libcudart.so.12.1.4", fallback="deny"),
            ("FALLBACK_POLICY_DENIED",),
            "incompatible-cuda",
        ),
        MatrixCase(
            "blocked-cuda-runtime-missing",
            "blocked",
            lambda raw: raw["libraries"].remove(_find_library(raw, "cuda_runtime")),
            ("CUDA_RUNTIME_MISSING",),
            "incompatible-cuda",
        ),
        MatrixCase(
            "blocked-cuda-runtime-below-minimum",
            "blocked",
            lambda raw: (
                _cuda_variant("cuda-12.1", "12.1.4", "libcudart.so.12.1.4")(raw),
                raw["tasks"][0]["cuda"].update(min_runtime="12.2"),
            ),
            ("CUDA_RUNTIME_BELOW_MIN",),
            "incompatible-cuda",
        ),
        MatrixCase(
            "blocked-nccl-abi-minor-drift",
            "blocked",
            lambda raw: _find_library(raw, "nccl").update(
                abi_id="nccl-2.18", family="nccl2", version="2.18.3", soname="libnccl.so.2.18.3"
            ),
            ("ABI_FAMILY_EXACT_ONLY",),
            "incompatible-nccl",
        ),
        MatrixCase(
            "blocked-nccl-host-missing",
            "blocked",
            lambda raw: raw["libraries"].remove(_find_library(raw, "nccl")),
            ("NCCL_LIBRARY_MISSING",),
            "incompatible-nccl",
        ),
        MatrixCase(
            "blocked-plugin-interface-and-build-abi",
            "blocked",
            lambda raw: _find_library(raw, "nccl_net_plugin").update(
                soname="libnccl-net-stale.so",
                version="2.21.5",
                nccl_interface="ncclNet_v10",
                built_against_abi="nccl-2.18",
                transport="ib",
            ),
            ("NCCL_PLUGIN_INTERFACE_MISMATCH", "NCCL_PLUGIN_ABI_MISMATCH"),
            "incompatible-nccl-plugin",
        ),
        MatrixCase(
            "blocked-plugin-build-abi-only",
            "blocked",
            lambda raw: _find_library(raw, "nccl_net_plugin").update(
                built_against_abi="nccl-2.18"
            ),
            ("NCCL_PLUGIN_ABI_MISMATCH",),
            "incompatible-nccl-plugin",
        ),
        MatrixCase(
            "blocked-duplicate-plugin-transport",
            "blocked",
            lambda raw: raw["libraries"].append(
                _library(
                    "node-good",
                    "libnccl-net-vendor.so",
                    "nccl_net_plugin",
                    "1.3.0",
                    transport="ib",
                    nccl_interface="ncclNet_v12",
                    built_against_abi="nccl-2.21",
                )
            ),
            ("NCCL_PLUGIN_DUPLICATE_TRANSPORT", "NCCL_PLUGIN_CONFLICT"),
            "incompatible-nccl-plugin",
        ),
        MatrixCase(
            "blocked-required-plugin-interface-missing",
            "blocked",
            lambda raw: _find_library(raw, "nccl_net_plugin").update(
                nccl_interface="ncclNet_v11"
            ),
            ("NCCL_PLUGIN_INTERFACE_MISSING",),
            "incompatible-nccl-plugin",
        ),
        MatrixCase(
            "blocked-plugin-present-without-host-nccl",
            "blocked",
            lambda raw: raw["libraries"].remove(_find_library(raw, "nccl")),
            ("NCCL_HOST_LIBRARY_MISSING",),
            "incompatible-nccl-plugin",
        ),
        MatrixCase(
            "blocked-operator-package-missing",
            "blocked",
            lambda raw: raw["nodes"][0].update(operators=[]),
            ("OPERATOR_PACKAGE_MISSING",),
            "incompatible-operator",
        ),
        MatrixCase(
            "blocked-operator-build-summary-mismatch",
            "blocked",
            lambda raw: raw["nodes"][0]["operators"][0].update(build_summary=DIGEST_OLD),
            ("OPERATOR_BUILD_MISMATCH",),
            "incompatible-operator",
        ),
        MatrixCase(
            "blocked-cxx11-tag-mismatch",
            "blocked",
            lambda raw: raw["operators"]["operator_builds"][0].update(cxx11_abi="0"),
            ("CXX11_ABI_MISMATCH",),
            "incompatible-operator",
        ),
        MatrixCase(
            "blocked-cxx11-metadata-unverified",
            "blocked",
            lambda raw: (
                raw["operators"]["operator_builds"].clear(),
                raw["nodes"][0]["operators"][0].update(
                    build_summary=DIGEST_OTHER, cxx11_abi="", archs=["sm_90"]
                ),
                raw["tasks"][0]["operators"][0].update(build_summary=DIGEST_OTHER),
            ),
            ("CXX11_ABI_UNVERIFIED",),
            "incompatible-operator",
        ),
        MatrixCase(
            "blocked-operator-arch-unsupported",
            "blocked",
            lambda raw: raw["operators"]["operator_builds"][0].update(archs=["sm_70"]),
            ("OPERATOR_ARCH_UNSUPPORTED",),
            "incompatible-operator",
        ),
        MatrixCase(
            "blocked-operator-cuda-abi-mismatch",
            "blocked",
            lambda raw: raw["operators"]["operator_builds"][0].update(
                cuda_abi_id="cuda-11.8", cuda_version="11.8.0"
            ),
            ("OPERATOR_CUDA_ABI_MISMATCH",),
            "incompatible-operator",
        ),
        MatrixCase(
            "blocked-operator-nccl-abi-mismatch",
            "blocked",
            lambda raw: raw["operators"]["operator_builds"][0].update(nccl_abi_id="nccl-2.18"),
            ("OPERATOR_NCCL_ABI_MISMATCH",),
            "incompatible-operator",
        ),
    ]
    return cases


def build_matrix_cases(legal_samples: int = 160) -> List[MatrixCase]:
    cases = explicit_cases()
    cases.extend(_legal_sample(index) for index in range(max(0, legal_samples)))
    return cases


def run_case(case: MatrixCase, catalog: Optional[Dict[str, Any]] = None) -> MatrixOutcome:
    raw = golden_bundle(catalog)
    if case.mutate is not None:
        case.mutate(raw)
    bundle = EvidenceBundle.from_dict(raw)
    graph = CompatibilityGraphBuilder().build(bundle)
    auditor = PreflightAuditor(NullStore())  # type: ignore[arg-type]
    started = time.perf_counter()
    result = auditor.audit(bundle.tasks[0], graph)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    blocking_codes = set(result.blocking_codes)
    check_codes = set()
    for verdict in result.node_verdicts:
        blocking_codes.update(verdict.blocking_codes)
        for check in verdict.checks:
            check_codes.add(check.code)
    missing_codes = [code for code in case.codes if code not in blocking_codes and code not in check_codes]
    passed = result.decision == case.expected and not missing_codes
    return MatrixOutcome(
        name=case.name,
        category=case.category,
        expected=case.expected,
        actual=result.decision,
        passed=passed,
        missing_codes=missing_codes,
        blocking_codes=sorted(blocking_codes),
        elapsed_ms=elapsed_ms,
    )


@dataclass
class MatrixReport:
    outcomes: List[MatrixOutcome]
    elapsed_seconds: float

    @property
    def total(self) -> int:
        return len(self.outcomes)

    @property
    def legal_total(self) -> int:
        return sum(1 for item in self.outcomes if item.expected == "runnable")

    @property
    def incompatible_total(self) -> int:
        return sum(1 for item in self.outcomes if item.expected == "blocked")

    @property
    def false_allowances(self) -> List[MatrixOutcome]:
        return [item for item in self.outcomes if item.expected == "blocked" and item.actual == "runnable"]

    @property
    def false_rejections(self) -> List[MatrixOutcome]:
        return [item for item in self.outcomes if item.expected == "runnable" and item.actual == "blocked"]

    @property
    def false_rejection_rate(self) -> float:
        if self.legal_total == 0:
            return 1.0
        return len(self.false_rejections) / self.legal_total

    @property
    def passed(self) -> bool:
        return (
            not self.false_allowances
            and self.false_rejection_rate < MAX_FALSE_REJECTION_RATE
            and all(item.passed for item in self.outcomes)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "legal_total": self.legal_total,
            "incompatible_total": self.incompatible_total,
            "false_allowance_count": len(self.false_allowances),
            "false_rejection_count": len(self.false_rejections),
            "false_rejection_rate": round(self.false_rejection_rate, 6),
            "max_false_rejection_rate": MAX_FALSE_REJECTION_RATE,
            "passed": self.passed,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "false_allowances": [item.to_dict() for item in self.false_allowances],
            "false_rejections": [item.to_dict() for item in self.false_rejections],
            "failures": [item.to_dict() for item in self.outcomes if not item.passed],
        }


def run_matrix(cases: Optional[List[MatrixCase]] = None) -> MatrixReport:
    selected_cases = cases if cases is not None else build_matrix_cases()
    started = time.perf_counter()
    outcomes = [run_case(case) for case in selected_cases]
    return MatrixReport(outcomes=outcomes, elapsed_seconds=time.perf_counter() - started)


def benchmark_scale(node_count: int = 256, task_count: int = 4) -> Dict[str, Any]:
    raw = golden_bundle()
    base_node = copy.deepcopy(raw["nodes"][0])
    base_libraries = copy.deepcopy(raw["libraries"])
    base_task = copy.deepcopy(raw["tasks"][0])
    raw["nodes"] = []
    raw["libraries"] = []
    raw["tasks"] = []

    for index in range(node_count):
        node_id = "node-scale-%04d" % index
        node = copy.deepcopy(base_node)
        node["node_id"] = node_id
        node["hostname"] = node_id
        raw["nodes"].append(node)
        for library in base_libraries:
            record = copy.deepcopy(library)
            record["node"] = node_id
            raw["libraries"].append(record)

    for index in range(task_count):
        task = copy.deepcopy(base_task)
        task["task_id"] = "scale-task-%02d" % index
        task["required_nodes"] = min(8, node_count)
        raw["tasks"].append(task)

    started = time.perf_counter()
    bundle = EvidenceBundle.from_dict(raw)
    fingerprint_seconds = time.perf_counter() - started

    graph_started = time.perf_counter()
    graph = CompatibilityGraphBuilder().build(bundle)
    graph_seconds = time.perf_counter() - graph_started

    auditor = PreflightAuditor(NullStore())  # type: ignore[arg-type]
    audit_started = time.perf_counter()
    results = auditor.audit_all(raw["tasks"], graph)
    audit_seconds = time.perf_counter() - audit_started

    serialize_started = time.perf_counter()
    serialized = json.dumps([result.to_dict() for result in results], ensure_ascii=False)
    serialize_seconds = time.perf_counter() - serialize_started
    total_seconds = time.perf_counter() - started

    return {
        "node_count": node_count,
        "task_count": task_count,
        "fingerprint_seconds": round(fingerprint_seconds, 6),
        "graph_seconds": round(graph_seconds, 6),
        "audit_seconds": round(audit_seconds, 6),
        "serialize_seconds": round(serialize_seconds, 6),
        "total_seconds": round(total_seconds, 6),
        "budget_seconds": PERFORMANCE_BUDGET_SECONDS,
        "within_budget": total_seconds <= PERFORMANCE_BUDGET_SECONDS,
        "serialized_bytes": len(serialized.encode("utf-8")),
        "decisions": [
            {"task_id": result.task_id, "decision": result.decision,
             "runnable_nodes": result.runnable_nodes}
            for result in results
        ],
    }


def acceptance_report(legal_samples: int = 160, scale_nodes: int = 256, scale_tasks: int = 4) -> Dict[str, Any]:
    started = time.perf_counter()
    matrix = run_matrix(build_matrix_cases(legal_samples=legal_samples))
    scale = benchmark_scale(node_count=scale_nodes, task_count=scale_tasks)
    report = {
        "passed": matrix.passed and scale["within_budget"],
        "thresholds": {
            "false_allowance_count": 0,
            "max_false_rejection_rate": MAX_FALSE_REJECTION_RATE,
            "preflight_seconds": PERFORMANCE_BUDGET_SECONDS,
        },
        "matrix": matrix.to_dict(),
        "scale": scale,
        "elapsed_seconds": round(time.perf_counter() - started, 6),
    }
    return report
