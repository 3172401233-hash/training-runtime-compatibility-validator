"""Pre-run auditor with persistent preflight results.

The auditor consumes a :class:`~preflight.graph.CompatibilityGraph` and a
task definition, evaluates every node against the resolved requirements,
selects a coherent runnable fleet and records the result in a JSON store.

Key policy:

* driver version floors are checked numerically, but a passing floor never
  substitutes for explicit driver capabilities (e.g. ``sm_90``);
* ABI matching uses the catalog (exact / policy-gated fallback / mismatch);
* custom operators match on ``(name, build_summary)``, never on package
  name alone;
* NCCL plugin/collective ABI gates are non-fallback;
* every audit run is appended to the persistent store so recovery
  trajectories remain observable.
"""
from __future__ import annotations

import json
import os
import threading
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .abi import EXACT, FALLBACK, AbiCatalog
from .graph import CompatibilityGraph, NodeProfile, ResolvedTask
from .models import AbiRef, NodeInfo, sm_capability_tuple
from .versions import version_parts, version_gte

GATE_LABELS = {
    "health": "节点健康",
    "image": "镜像摘要",
    "driver_version": "驱动最低版本",
    "driver_cuda": "驱动支持的 CUDA",
    "driver_capability": "驱动能力",
    "cuda_abi": "CUDA ABI",
    "nccl_abi": "NCCL ABI",
    "nccl_plugin": "NCCL 插件",
    "cxx_abi": "C++11 ABI",
    "operator": "自定义算子构建摘要",
    "collective": "集合通信一致性",
}

CONDITION_GATES = {
    "driver_version_floor": ["driver_version"],
    "driver_capability": ["driver_capability"],
    "operator_build_summary": ["operator"],
    "nccl_abi_exact": ["nccl_abi"],
    "nccl_plugin_abi": ["nccl_plugin"],
    "cxx11_abi": ["cxx_abi"],
}

CONDITION_LABELS = {
    "driver_version_floor": "驱动版本下限（数值比较）",
    "driver_capability": "驱动能力齐全（版本达标不等于能力满足）",
    "operator_build_summary": "自定义算子按构建摘要精确匹配",
    "nccl_abi_exact": "NCCL ABI 精确一致（集合通信不可回退）",
    "nccl_plugin_abi": "NCCL 插件接口与构建 ABI 无冲突",
    "cxx11_abi": "C++11 ABI 标志一致",
}


@dataclass
class CheckResult:
    gate: str
    status: str  # passed | failed | fallback | skipped
    code: str
    message: str
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class NodeVerdict:
    node_id: str
    eligible: bool
    selected: bool = False
    checks: List[CheckResult] = field(default_factory=list)
    blocking_codes: List[str] = field(default_factory=list)
    fallback_events: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "eligible": self.eligible,
            "selected": self.selected,
            "blocking_codes": list(self.blocking_codes),
            "fallback_events": list(self.fallback_events),
            "checks": [check.to_dict() for check in self.checks],
        }


@dataclass
class GateCondition:
    id: str
    label: str
    fallback_allowed: bool
    status: str  # satisfied | violated
    evidence: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuditResult:
    task_id: str
    task_name: str
    decision: str  # runnable | blocked
    required_nodes: int
    runnable_nodes: List[str]
    candidate_nodes: List[str]
    node_verdicts: List[NodeVerdict]
    non_fallback_conditions: List[GateCondition]
    fallback_events: List[Dict[str, Any]]
    blocking_codes: List[str]
    shortfall: int
    evidence_fingerprint: str
    sequence: Optional[int] = None
    recorded_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_name": self.task_name,
            "decision": self.decision,
            "required_nodes": self.required_nodes,
            "runnable_nodes": list(self.runnable_nodes),
            "candidate_nodes": list(self.candidate_nodes),
            "shortfall": self.shortfall,
            "blocking_codes": list(self.blocking_codes),
            "fallback_events": list(self.fallback_events),
            "non_fallback_conditions": [condition.to_dict() for condition in self.non_fallback_conditions],
            "node_verdicts": [verdict.to_dict() for verdict in self.node_verdicts],
            "evidence_fingerprint": self.evidence_fingerprint,
            "sequence": self.sequence,
            "recorded_at": self.recorded_at,
        }


def _cc_tuple(value: str) -> tuple:
    return version_parts(value)


def _tuple_ge(left: tuple, right: tuple) -> bool:
    length = max(len(left), len(right))
    left_padded = left + (0,) * (length - len(left))
    right_padded = right + (0,) * (length - len(right))
    return left_padded >= right_padded


def capability_satisfied(capability: str, node: NodeInfo) -> Dict[str, Any]:
    """Check one driver capability against declared caps and GPU reports."""
    available = list(node.driver.capabilities)
    if capability in available:
        return {
            "satisfied": True,
            "matched_by": "driver_capabilities",
            "capability": capability,
            "available": available,
        }
    if capability.lower().startswith("sm_"):
        required_tuple = sm_capability_tuple(capability)
        gpu_evidence = [
            {
                "name": gpu.name,
                "compute_capability": gpu.compute_capability,
                "sm_tag": gpu.sm_tag(),
            }
            for gpu in node.gpus
        ]
        for gpu in node.gpus:
            gpu_tuple = _cc_tuple(gpu.compute_capability)
            if required_tuple and gpu_tuple and _tuple_ge(gpu_tuple, required_tuple):
                return {
                    "satisfied": True,
                    "matched_by": "gpu_compute_capability",
                    "capability": capability,
                    "required_compute_capability": "%d.%d" % (required_tuple[0], required_tuple[1] if len(required_tuple) > 1 else 0),
                    "gpu": gpu.name,
                    "compute_capability": gpu.compute_capability,
                    "driver_capabilities": available,
                }
        return {
            "satisfied": False,
            "capability": capability,
            "required_compute_capability": "%d.%d"
            % (required_tuple[0] if required_tuple else 0,
               required_tuple[1] if len(required_tuple) > 1 else 0),
            "driver_version": node.driver.version,
            "driver_capabilities": available,
            "gpus": gpu_evidence,
        }
    return {
        "satisfied": False,
        "capability": capability,
        "driver_version": node.driver.version,
        "driver_capabilities": available,
    }


def _architecture_keys(node: NodeInfo) -> List[str]:
    """Collect GPU/driver architecture tags that can prove kernel coverage."""
    keys = set()
    for gpu in node.gpus:
        tag = gpu.sm_tag()
        if tag and tag != "sm_unknown":
            keys.add(tag.lower())
    for capability in node.driver.capabilities:
        text = str(capability or "").strip().lower()
        if text.startswith("sm_"):
            keys.add(text)
    return sorted(keys)


def operator_arch_match(archs: List[Any], node: NodeInfo) -> tuple:
    """Return whether one declared operator arch exactly covers a node arch."""
    required_archs = [str(arch) for arch in archs if str(arch or "").strip()]
    required_parsed = [
        (arch, sm_capability_tuple(arch)) for arch in required_archs
    ]
    required_parsed = [(arch, parts) for arch, parts in required_parsed if parts]
    observed_keys = _architecture_keys(node)
    observed_parsed = [
        (key, sm_capability_tuple(key)) for key in observed_keys
    ]
    observed_parsed = [(key, parts) for key, parts in observed_parsed if parts]
    for required_arch, required_tuple in required_parsed:
        for observed_arch, observed_tuple in observed_parsed:
            length = max(len(required_tuple), len(observed_tuple))
            required_padded = required_tuple + (0,) * (length - len(required_tuple))
            observed_padded = observed_tuple + (0,) * (length - len(observed_tuple))
            if required_padded == observed_padded:
                return True, {
                    "matched_arch": required_arch,
                    "observed_arch": observed_arch,
                    "required_archs": required_archs,
                    "observed_architectures": observed_keys,
                }
    return False, {
        "required_archs": required_archs,
        "observed_architectures": observed_keys,
    }


def evaluate_node(
    profile: NodeProfile,
    req: ResolvedTask,
    catalog: AbiCatalog,
) -> NodeVerdict:
    """Evaluate every gate of one node; fallback checks stay eligible."""
    node = profile.node
    verdict = NodeVerdict(node_id=node.node_id, eligible=True)

    def record(
        gate: str,
        status: str,
        code: str,
        message: str,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> CheckResult:
        check = CheckResult(gate=gate, status=status, code=code, message=message, evidence=evidence or {})
        verdict.checks.append(check)
        if status == "failed":
            verdict.blocking_codes.append(code)
            verdict.eligible = False
        elif status == "fallback":
            verdict.fallback_events.append(
                {"gate": gate, "code": code, "node_id": node.node_id, "evidence": check.evidence}
            )
        return check

    # Health ----------------------------------------------------------------
    if node.health and node.health != "healthy":
        record(
            "health", "failed", "NODE_UNHEALTHY",
            "Node reports health=%s" % node.health, {"health": node.health},
        )
    else:
        record("health", "passed", "NODE_HEALTHY", "Node reports healthy", {"health": node.health or "unknown"})

    # Image digest (only when the task pins one) -----------------------------
    if req.image_digest:
        if node.image_digest == req.image_digest:
            record("image", "passed", "IMAGE_DIGEST_MATCH", "Node image digest matches the task pin",
                   {"digest": node.image_digest})
        else:
            record("image", "failed", "IMAGE_DIGEST_MISMATCH",
                   "Node image %s does not match required %s" % (node.image_digest, req.image_digest),
                   {"actual": node.image_digest, "required": req.image_digest})

    # Driver version floor ----------------------------------------------------
    if req.driver_min_version:
        if version_gte(node.driver.version, req.driver_min_version):
            record(
                "driver_version", "passed", "DRIVER_VERSION_OK",
                "Driver %s satisfies minimum %s" % (node.driver.version, req.driver_min_version),
                {"actual": node.driver.version, "minimum": req.driver_min_version},
            )
        else:
            record(
                "driver_version", "failed", "DRIVER_VERSION_TOO_OLD",
                "Driver %s is below minimum %s" % (node.driver.version, req.driver_min_version),
                {"actual": node.driver.version, "minimum": req.driver_min_version},
            )

    # Driver-reported maximum CUDA ------------------------------------------
    cuda_build_version = str(req.cuda_spec.get("version", "") or "")
    if cuda_build_version and node.driver.max_cuda_version:
        if version_gte(node.driver.max_cuda_version, cuda_build_version):
            record(
                "driver_cuda", "passed", "DRIVER_CUDA_SUPPORT_OK",
                "Driver supports CUDA %s (framework built against %s)"
                % (node.driver.max_cuda_version, cuda_build_version),
                {"driver_max_cuda": node.driver.max_cuda_version, "required_cuda": cuda_build_version},
            )
        else:
            record(
                "driver_cuda", "failed", "DRIVER_CUDA_TOO_OLD",
                "Driver max CUDA %s is below framework CUDA %s"
                % (node.driver.max_cuda_version, cuda_build_version),
                {"driver_max_cuda": node.driver.max_cuda_version, "required_cuda": cuda_build_version},
            )

    # Driver capabilities (version floor is not enough) ---------------------
    for capability in req.required_capabilities:
        outcome = capability_satisfied(capability, node)
        if outcome.get("satisfied"):
            record(
                "driver_capability", "passed", "DRIVER_CAPABILITY_OK",
                "Required capability %s satisfied via %s" % (capability, outcome.get("matched_by")),
                outcome,
            )
        else:
            record(
                "driver_capability", "failed", "DRIVER_CAPABILITY_MISSING",
                "Driver version %s meets the numeric floor but lacks required capability %s"
                % (node.driver.version or "unknown", capability),
                outcome,
            )

    # CUDA ABI ---------------------------------------------------------------
    cuda_required = req.cuda_ref()
    if cuda_required is not None:
        if profile.cuda_ref is None:
            record("cuda_abi", "failed", "CUDA_RUNTIME_MISSING",
                   "No CUDA runtime dynamic library observed on the node", {})
        else:
            min_runtime = str(req.cuda_spec.get("min_runtime", "") or "")
            if min_runtime and profile.cuda_ref.version and not version_gte(profile.cuda_ref.version, min_runtime):
                record(
                    "cuda_abi", "failed", "CUDA_RUNTIME_BELOW_MIN",
                    "Observed CUDA runtime %s is below declared minimum %s"
                    % (profile.cuda_ref.version, min_runtime),
                    {"observed": profile.cuda_ref.to_dict(), "min_runtime": min_runtime},
                )
            else:
                fallback_allowed = str(req.cuda_spec.get("fallback", "allow")).lower() != "deny"
                decision = catalog.decide(cuda_required, profile.cuda_ref, fallback_allowed=fallback_allowed)
                if decision.status == EXACT:
                    record("cuda_abi", "passed", "CUDA_ABI_EXACT", decision.message, decision.evidence)
                elif decision.status == FALLBACK:
                    record("cuda_abi", "fallback", decision.code, decision.message, decision.evidence)
                else:
                    record("cuda_abi", "failed", decision.code or "CUDA_ABI_MISMATCH",
                           decision.message, decision.evidence)

    # NCCL ABI (fallback denied by default for collectives) -----------------
    nccl_required = req.nccl_ref()
    if nccl_required is not None:
        if profile.nccl_ref is None:
            record("nccl_abi", "failed", "NCCL_LIBRARY_MISSING",
                   "No host libnccl dynamic library observed on the node", {})
        else:
            fallback_allowed = str(req.nccl_spec.get("fallback", "deny")).lower() != "deny"
            decision = catalog.decide(nccl_required, profile.nccl_ref, fallback_allowed=fallback_allowed)
            if decision.status == EXACT:
                record("nccl_abi", "passed", "NCCL_ABI_EXACT", decision.message, decision.evidence)
            elif decision.status == FALLBACK:
                record("nccl_abi", "failed", "NCCL_FALLBACK_NOT_ALLOWED",
                       "NCCL minor fallback is forbidden for collective tasks: %s" % decision.message,
                       decision.evidence)
            else:
                record("nccl_abi", "failed", decision.code or "NCCL_ABI_MISMATCH",
                       decision.message, decision.evidence)

    # NCCL plugins / conflicts ----------------------------------------------
    plugin_findings = [finding for finding in profile.findings if finding.gate == "nccl_plugin"]
    for finding in plugin_findings:
        record("nccl_plugin", "failed", finding.code, finding.message, finding.evidence)

    if req.plugin_interface:
        providers = [plugin for plugin in profile.plugin_records if plugin.nccl_interface == req.plugin_interface]
        good_providers: List[Any] = []
        for plugin in providers:
            compatible = True
            if plugin.built_against_abi and profile.nccl_ref is not None:
                descriptor = catalog.describe("nccl", plugin.built_against_abi) or {}
                built_ref = AbiRef(
                    kind="nccl",
                    abi_id=plugin.built_against_abi,
                    version=str(descriptor.get("version", "") or ""),
                    family=str(descriptor.get("family", "") or ""),
                )
                compatible = catalog.decide(built_ref, profile.nccl_ref, fallback_allowed=False).compatible
            if compatible:
                good_providers.append(plugin)
        conflict_codes = sorted({finding.code for finding in plugin_findings})
        provider_evidence = {
            "interface": req.plugin_interface,
            "providers": [plugin.soname for plugin in good_providers],
            "conflict_codes": conflict_codes,
            "all_plugins": [
                {
                    "soname": plugin.soname,
                    "version": plugin.version,
                    "interface": plugin.nccl_interface,
                    "built_against_abi": plugin.built_against_abi,
                    "transport": plugin.transport,
                }
                for plugin in profile.plugin_records
            ],
        }
        if good_providers and not plugin_findings:
            record(
                "nccl_plugin", "passed", "NCCL_PLUGIN_INTERFACE_OK",
                "Plugin provides required interface %s with a compatible build ABI" % req.plugin_interface,
                provider_evidence,
            )
        elif good_providers and plugin_findings:
            record(
                "nccl_plugin", "failed", "NCCL_PLUGIN_CONFLICT",
                "Interface %s is present but the plugin set has conflicts: %s"
                % (req.plugin_interface, ", ".join(conflict_codes)),
                provider_evidence,
            )
        else:
            record(
                "nccl_plugin", "failed", "NCCL_PLUGIN_INTERFACE_MISSING",
                "No compatible NCCL plugin provides interface %s" % req.plugin_interface,
                provider_evidence,
            )
    elif profile.plugin_records and not plugin_findings:
        record(
            "nccl_plugin", "passed", "NCCL_PLUGIN_OK",
            "NCCL plugins present without conflict findings",
            {"plugins": [plugin.soname for plugin in profile.plugin_records]},
        )

    # C++11 ABI of matched operator builds ---------------------------------
    if req.cxx_ref is not None:
        cxx_evidence = []
        cxx_failures = []
        cxx_unverified = []
        for operator_req in req.operators:
            digest = str(operator_req.get("build_summary", "") or "")
            installed = [op for op in node.operators if op.build_summary == digest]
            if not installed:
                continue  # operator gate reports missing/mismatch
            build = profile.operator_builds.get(digest)
            cxx_value = ""
            if build is not None and build.cxx11_abi:
                cxx_value = build.cxx11_abi
            elif installed[0].cxx11_abi:
                cxx_value = installed[0].cxx11_abi
            if not cxx_value:
                unverified = {
                    "build_summary": digest,
                    "reason": "matched operator has no cxx11_abi in build registry or node inventory",
                }
                cxx_unverified.append(unverified)
                cxx_evidence.append({"build_summary": digest, "status": "metadata_missing"})
                continue
            provided_ref = AbiRef(
                kind="cxx11",
                abi_id="cxx11abi-%s" % cxx_value,
                version=cxx_value,
                family="cxx11",
                tags={"GLIBCXX_USE_CXX11_ABI": cxx_value},
            )
            decision = catalog.decide(req.cxx_ref, provided_ref, fallback_allowed=False)
            cxx_evidence.append({
                "build_summary": digest,
                "cxx11_abi": cxx_value,
                "decision": decision.to_dict(),
            })
            if not decision.compatible:
                cxx_failures.append({"code": decision.code, "message": decision.message, "build_summary": digest})
        if cxx_failures:
            record("cxx_abi", "failed", "CXX11_ABI_MISMATCH",
                   "Matched operator build uses an incompatible C++11 ABI: %s"
                   % "; ".join(item["code"] for item in cxx_failures),
                   {"failures": cxx_failures, "operators": cxx_evidence})
        elif cxx_unverified:
            record("cxx_abi", "failed", "CXX11_ABI_UNVERIFIED",
                   "Matched operator build lacks decisive C++11 ABI metadata; failing closed",
                   {"failures": cxx_unverified, "operators": cxx_evidence})
        elif cxx_evidence:
            record("cxx_abi", "passed", "CXX11_ABI_MATCH",
                   "Matched operator builds use the required C++11 ABI",
                   {"operators": cxx_evidence})
        else:
            record("cxx_abi", "skipped", "CXX11_ABI_UNVERIFIED",
                   "No operator build metadata available to verify the C++ ABI", {})

    # Custom operators: build-summary identity, not package name -------------
    for operator_req in req.operators:
        name = str(operator_req.get("name", "") or "")
        digest = str(operator_req.get("build_summary", "") or "")
        package_hint = str(operator_req.get("package", "") or "")
        same_name = [op for op in node.operators if op.name == name]
        exact = [op for op in same_name if op.build_summary == digest]
        if exact:
            installed = exact[0]
            build = profile.operator_builds.get(digest)
            record(
                "operator", "passed", "OPERATOR_BUILD_MATCH",
                "Operator %s matched by build summary %s (package %s)"
                % (name, digest, installed.package or package_hint or "unknown"),
                {
                    "name": name,
                    "package": installed.package,
                    "package_hint": package_hint,
                    "version": installed.version,
                    "build_summary": digest,
                    "source_commit": build.source_commit if build is not None else "",
                    "toolchain": build.toolchain if build is not None else "",
                    "archs": build.archs if build is not None else [],
                },
            )
            operator_archs = list(
                build.archs if build is not None and build.archs
                else installed.raw.get("archs", []) or []
            )
            if operator_archs:
                arch_ok, arch_evidence = operator_arch_match(operator_archs, node)
                if arch_ok:
                    record(
                        "operator", "passed", "OPERATOR_ARCH_SUPPORTED",
                        "Operator build %s covers node architecture %s"
                        % (digest, arch_evidence.get("observed_arch", "")),
                        arch_evidence,
                    )
                else:
                    record(
                        "operator", "failed", "OPERATOR_ARCH_UNSUPPORTED",
                        "Operator build %s does not declare a matching GPU architecture" % digest,
                        arch_evidence,
                    )
            if build is not None and build.cuda_abi_id and profile.cuda_ref is not None:
                cuda_descriptor = catalog.describe("cuda", build.cuda_abi_id) or {}
                operator_cuda_ref = AbiRef(
                    kind="cuda",
                    abi_id=build.cuda_abi_id,
                    version=build.cuda_version or str(cuda_descriptor.get("version", "") or ""),
                    family=str(cuda_descriptor.get("family", "") or ""),
                )
                cuda_fallback_allowed = str(req.cuda_spec.get("fallback", "allow")).lower() != "deny"
                operator_cuda_decision = catalog.decide(
                    operator_cuda_ref, profile.cuda_ref, fallback_allowed=cuda_fallback_allowed
                )
                if operator_cuda_decision.compatible:
                    record(
                        "operator", "passed", "OPERATOR_CUDA_ABI_COMPATIBLE",
                        "Operator build CUDA ABI %s is compatible with observed node CUDA %s"
                        % (build.cuda_abi_id, profile.cuda_ref.abi_id),
                        {"build_summary": digest, "decision": operator_cuda_decision.to_dict()},
                    )
                else:
                    record(
                        "operator", "failed", "OPERATOR_CUDA_ABI_MISMATCH",
                        "Operator build CUDA ABI %s is incompatible with observed node CUDA %s: %s"
                        % (build.cuda_abi_id, profile.cuda_ref.abi_id, operator_cuda_decision.message),
                        {"build_summary": digest, "decision": operator_cuda_decision.to_dict()},
                    )
            if build is not None and build.nccl_abi_id and profile.nccl_ref is not None:
                nccl_descriptor = catalog.describe("nccl", build.nccl_abi_id) or {}
                operator_nccl_ref = AbiRef(
                    kind="nccl",
                    abi_id=build.nccl_abi_id,
                    version=str(nccl_descriptor.get("version", "") or ""),
                    family=str(nccl_descriptor.get("family", "") or ""),
                )
                operator_nccl_decision = catalog.decide(
                    operator_nccl_ref, profile.nccl_ref, fallback_allowed=False
                )
                if operator_nccl_decision.compatible:
                    record(
                        "operator", "passed", "OPERATOR_NCCL_ABI_COMPATIBLE",
                        "Operator build NCCL ABI %s matches observed host NCCL %s"
                        % (build.nccl_abi_id, profile.nccl_ref.abi_id),
                        {"build_summary": digest, "decision": operator_nccl_decision.to_dict()},
                    )
                else:
                    record(
                        "operator", "failed", "OPERATOR_NCCL_ABI_MISMATCH",
                        "Operator build NCCL ABI %s is incompatible with host NCCL %s: %s"
                        % (build.nccl_abi_id, profile.nccl_ref.abi_id, operator_nccl_decision.message),
                        {"build_summary": digest, "decision": operator_nccl_decision.to_dict()},
                    )
        elif not same_name:
            record(
                "operator", "failed", "OPERATOR_PACKAGE_MISSING",
                "Required operator %s build %s is not installed on the node" % (name, digest),
                {
                    "required_name": name,
                    "required_package": package_hint,
                    "required_build_summary": digest,
                    "installed_operators": [op.name for op in node.operators],
                    "installed_packages": sorted({op.package for op in node.operators if op.package}),
                },
            )
        else:
            record(
                "operator", "failed", "OPERATOR_BUILD_MISMATCH",
                "Operator %s package is present but build summary does not match: required %s"
                % (name, digest),
                {
                    "required_name": name,
                    "required_package": package_hint,
                    "required_build_summary": digest,
                    "installed": [
                        {
                            "name": op.name,
                            "package": op.package,
                            "version": op.version,
                            "build_summary": op.build_summary,
                        }
                        for op in same_name
                    ],
                },
            )

    return verdict


def _build_conditions(
    req: ResolvedTask,
    verdicts: List[NodeVerdict],
    selected_ids: List[str],
    decision: str,
) -> List[GateCondition]:
    scope = set(selected_ids) if decision == "runnable" else None
    conditions: List[GateCondition] = []
    for condition_id in req.non_fallback:
        gate_names = CONDITION_GATES.get(condition_id, [condition_id])
        evidence: List[Dict[str, Any]] = []
        violated = False
        for verdict in verdicts:
            if scope is not None and verdict.node_id not in scope:
                continue
            for check in verdict.checks:
                if check.gate not in gate_names:
                    continue
                evidence.append({
                    "node_id": verdict.node_id,
                    "gate": check.gate,
                    "status": check.status,
                    "code": check.code,
                    "message": check.message,
                })
                if check.status == "failed":
                    violated = True
        conditions.append(GateCondition(
            id=condition_id,
            label=CONDITION_LABELS.get(condition_id, condition_id),
            fallback_allowed=False,
            status="violated" if violated else "satisfied",
            evidence=evidence,
        ))
    return conditions


def evaluate_task(graph: CompatibilityGraph, req: ResolvedTask) -> AuditResult:
    profiles = list(graph.node_profiles.values())
    verdicts = [evaluate_node(profile, req, graph.catalog or AbiCatalog({})) for profile in profiles]
    verdict_by_node = {verdict.node_id: verdict for verdict in verdicts}
    node_order = {profile.node.node_id: index for index, profile in enumerate(profiles)}

    eligible = [verdict for verdict in verdicts if verdict.eligible]

    # Collective coherence: eligible nodes must share the host NCCL ABI.
    groups: Dict[str, List[NodeVerdict]] = {}
    for verdict in eligible:
        profile = graph.node_profiles[verdict.node_id]
        group_key = profile.nccl_ref.abi_id if profile.nccl_ref is not None else "nccl:<missing>"
        groups.setdefault(group_key, []).append(verdict)

    best_key = ""
    best_group: List[NodeVerdict] = []
    for key, members in groups.items():
        ordered = sorted(members, key=lambda item: node_order[item.node_id])
        if len(ordered) > len(best_group):
            best_key = key
            best_group = ordered
    candidate_ids = [verdict.node_id for verdict in sorted(best_group, key=lambda item: item.node_id)]
    shortfall = max(0, req.required_nodes - len(candidate_ids))

    selected_ids: List[str] = []
    decision = "blocked"
    if len(candidate_ids) >= req.required_nodes:
        selected_ids = candidate_ids[: req.required_nodes]
        for node_id in selected_ids:
            verdict_by_node[node_id].selected = True
        decision = "runnable"
        collective_check = CheckResult(
            gate="collective",
            status="passed",
            code="COLLECTIVE_NCCL_UNIFORM",
            message="Selected %d nodes share NCCL ABI %s and satisfy plugin interface %s"
            % (len(selected_ids), best_key, req.plugin_interface or "unspecified"),
            evidence={
                "nccl_abi": best_key,
                "plugin_interface": req.plugin_interface,
                "nodes": list(selected_ids),
            },
        )
        for node_id in selected_ids:
            verdict_by_node[node_id].checks.append(collective_check)
    else:
        collective_code = "COLLECTIVE_NCCL_INCOHERENT" if len(groups) > 1 else "INSUFFICIENT_RUNNABLE_NODES"
        collective_check = CheckResult(
            gate="collective",
            status="failed",
            code=collective_code,
            message="Task needs %d coherent nodes but only %d are available in group %s"
            % (req.required_nodes, len(candidate_ids), best_key or "<none>"),
            evidence={
                "required_nodes": req.required_nodes,
                "coherent_group": candidate_ids,
                "groups": {key: [v.node_id for v in members] for key, members in groups.items()},
            },
        )

    fleet_for_fallback = [verdict_by_node[node_id] for node_id in selected_ids] if selected_ids else best_group
    fallback_events: List[Dict[str, Any]] = []
    for verdict in fleet_for_fallback:
        fallback_events.extend(verdict.fallback_events)

    conditions = _build_conditions(req, verdicts, selected_ids, decision)

    blocking_codes = sorted({code for verdict in verdicts for code in verdict.blocking_codes})
    if decision == "blocked":
        blocking_codes = sorted(set(blocking_codes) | {collective_check.code})

    return AuditResult(
        task_id=req.task_id,
        task_name=req.name,
        decision=decision,
        required_nodes=req.required_nodes,
        runnable_nodes=selected_ids if decision == "runnable" else [],
        candidate_nodes=candidate_ids,
        node_verdicts=verdicts,
        non_fallback_conditions=conditions,
        fallback_events=fallback_events,
        blocking_codes=blocking_codes,
        shortfall=shortfall,
        evidence_fingerprint=graph.evidence_fingerprint,
    )


class PreflightStore:
    """JSON file store of append-only preflight records per task."""

    def __init__(self, path: str):
        self.path = Path(path)
        self._lock = threading.RLock()

    def _read(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": 1, "tasks": {}}
        with self.path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _write(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=".%s." % self.path.name, suffix=".tmp", dir=str(self.path.parent)
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(temporary), str(self.path))
        except BaseException:
            try:
                temporary.unlink()
            except OSError:
                pass
            raise

    def append(self, envelope: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_name(self.path.name + ".lock")
            with lock_path.open("a+b") as lock_handle:
                try:
                    import fcntl

                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                except ImportError:
                    pass
                try:
                    data = self._read()
                    tasks = data.setdefault("tasks", {})
                    bucket = tasks.setdefault(str(envelope["task_id"]), {"records": []})
                    records = bucket.setdefault("records", [])
                    saved = dict(envelope)
                    saved["sequence"] = len(records) + 1
                    records.append(saved)
                    self._write(data)
                    return saved
                finally:
                    try:
                        import fcntl

                        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                    except ImportError:
                        pass

    def records(self, task_id: str) -> List[Dict[str, Any]]:
        return list(self._read().get("tasks", {}).get(task_id, {}).get("records", []))

    def latest(self, task_id: str) -> Optional[Dict[str, Any]]:
        records = self.records(task_id)
        return records[-1] if records else None

    def task_ids(self) -> List[str]:
        return sorted(self._read().get("tasks", {}).keys())

    def exists(self) -> bool:
        return self.path.exists()


class PreflightAuditor:
    """Runs task audits against a graph and persists each result."""

    def __init__(
        self,
        store: PreflightStore,
        clock: Optional[Callable[[], datetime]] = None,
    ):
        self.store = store
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def audit(self, task: Dict[str, Any], graph: CompatibilityGraph) -> AuditResult:
        resolved = graph.resolve_task(task)
        result = evaluate_task(graph, resolved)
        recorded_at = self._clock().astimezone(timezone.utc).isoformat()
        envelope = {
            "schema_version": 1,
            "task_id": result.task_id,
            "recorded_at": recorded_at,
            "input_fingerprint": result.evidence_fingerprint,
            "result": result.to_dict(),
        }
        saved = self.store.append(envelope)
        result.sequence = saved["sequence"]
        result.recorded_at = saved["recorded_at"]
        return result

    def audit_all(self, tasks: List[Dict[str, Any]], graph: CompatibilityGraph) -> List[AuditResult]:
        return [self.audit(task, graph) for task in tasks]

    def latest(self, task_id: str) -> Optional[Dict[str, Any]]:
        return self.store.latest(task_id)
