"""Data structures shared by the graph builder and the auditor."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .versions import version_parts


@dataclass(frozen=True)
class AbiRef:
    """Explicit ABI identity.

    ``abi_id``/``family``/``tags`` are the matching keys; ``version`` is
    human-readable evidence and must never be treated as an ABI proof by
    itself.
    """

    kind: str
    abi_id: str
    version: str = ""
    family: str = ""
    tags: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Finding:
    """A static compatibility issue detected while building the graph."""

    code: str
    severity: str  # "error" | "warning"
    node_id: str
    message: str
    gate: Optional[str] = None
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sm_capability_tuple(capability: str) -> tuple:
    """Parse ``sm_90`` -> ``(9, 0)`` and ``sm_100`` -> ``(10, 0)``."""
    body = str(capability).strip().lower()
    if body.startswith("sm_"):
        body = body[3:]
    digits = "".join(ch for ch in body if ch.isdigit())
    if not digits:
        return ()
    if len(digits) == 1:
        return (int(digits), 0)
    return (int(digits[:-1]), int(digits[-1]))


@dataclass
class GpuInfo:
    index: int
    name: str
    compute_capability: str
    memory_mb: Optional[int] = None

    def compute_capability_tuple(self) -> tuple:
        return version_parts(self.compute_capability)

    def sm_tag(self) -> str:
        parts = self.compute_capability_tuple()
        if not parts:
            return "sm_unknown"
        major = parts[0]
        minor = parts[1] if len(parts) > 1 else 0
        return "sm_%d%d" % (major, minor)


@dataclass
class DriverInfo:
    version: str = ""
    max_cuda_version: str = ""
    capabilities: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "DriverInfo":
        data = data or {}
        return cls(
            version=str(data.get("version", "") or ""),
            max_cuda_version=str(data.get("max_cuda_version", "") or ""),
            capabilities=[str(c) for c in (data.get("capabilities", []) or [])],
        )


@dataclass
class LibraryRecord:
    """One observed dynamic library / plugin on a node."""

    node_id: str
    soname: str
    path: str = ""
    version: str = ""
    kind: str = "library"
    abi_id: str = ""
    family: str = ""
    tags: Dict[str, str] = field(default_factory=dict)
    transport: str = ""
    nccl_interface: str = ""
    built_against_abi: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def abi_ref(self, kind: Optional[str] = None) -> AbiRef:
        return AbiRef(
            kind=kind or self.kind or "library",
            abi_id=self.abi_id or self.soname,
            version=self.version,
            family=self.family,
            tags=dict(self.tags),
        )


@dataclass
class InstalledOperator:
    """A custom operator installation reported by the node inventory."""

    name: str
    package: str = ""
    version: str = ""
    build_summary: str = ""
    path: str = ""
    cxx11_abi: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InstalledOperator":
        data = data or {}
        return cls(
            name=str(data.get("name", "") or ""),
            package=str(data.get("package", "") or ""),
            version=str(data.get("version", "") or ""),
            build_summary=str(data.get("build_summary", "") or ""),
            path=str(data.get("path", "") or ""),
            cxx11_abi=str(data.get("cxx11_abi", "") or ""),
            raw=dict(data),
        )


@dataclass
class NodeInfo:
    node_id: str
    hostname: str = ""
    labels: Dict[str, str] = field(default_factory=dict)
    image_digest: str = ""
    health: str = "healthy"
    driver: DriverInfo = field(default_factory=DriverInfo)
    gpus: List[GpuInfo] = field(default_factory=list)
    operators: List[InstalledOperator] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NodeInfo":
        data = data or {}
        gpus = [
            GpuInfo(
                index=int(gpu.get("index", index) or index),
                name=str(gpu.get("name", "") or ""),
                compute_capability=str(gpu.get("compute_capability", "") or ""),
                memory_mb=gpu.get("memory_mb"),
            )
            for index, gpu in enumerate(data.get("gpus", []) or [])
        ]
        return cls(
            node_id=str(data.get("node_id", "") or ""),
            hostname=str(data.get("hostname", "") or ""),
            labels={str(k): str(v) for k, v in (data.get("labels", {}) or {}).items()},
            image_digest=str(data.get("image_digest", "") or ""),
            health=str(data.get("health", "healthy") or "healthy"),
            driver=DriverInfo.from_dict(data.get("driver")),
            gpus=gpus,
            operators=[InstalledOperator.from_dict(op) for op in data.get("operators", []) or []],
            raw=dict(data),
        )


@dataclass
class OperatorBuild:
    """Immutable build-summary record for a custom operator."""

    name: str
    package: str = ""
    version: str = ""
    build_summary: str = ""
    source_commit: str = ""
    toolchain: str = ""
    cuda_version: str = ""
    cuda_abi_id: str = ""
    nccl_abi_id: str = ""
    cxx11_abi: str = ""
    archs: List[str] = field(default_factory=list)
    build_inputs: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OperatorBuild":
        data = data or {}
        return cls(
            name=str(data.get("name", "") or ""),
            package=str(data.get("package", "") or ""),
            version=str(data.get("version", "") or ""),
            build_summary=str(data.get("build_summary", "") or ""),
            source_commit=str(data.get("source_commit", "") or ""),
            toolchain=str(data.get("toolchain", "") or ""),
            cuda_version=str(data.get("cuda_version", "") or ""),
            cuda_abi_id=str(data.get("cuda_abi_id", "") or ""),
            nccl_abi_id=str(data.get("nccl_abi_id", "") or ""),
            cxx11_abi=str(data.get("cxx11_abi", "") or ""),
            archs=[str(a) for a in (data.get("archs", []) or [])],
            build_inputs=dict(data.get("build_inputs", {}) or {}),
        )
