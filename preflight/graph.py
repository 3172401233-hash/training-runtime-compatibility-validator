"""Compatibility graph builder.

Reads the normalized evidence bundle and builds a typed compatibility graph:

* entities: images, framework builds, ABI identities, operator builds,
  nodes, drivers, observed libraries/plugins and installed operators;
* edges: ``contains`` / ``requires_abi`` / ``built_against_abi`` /
  ``provides_library`` / ``declares_abi`` / ``installs_operator`` /
  ``matches_build_summary`` / ``abi_compatibility`` / conflict/drift edges;
* per-node :class:`NodeProfile` with resolved CUDA/NCCL facts and static
  findings (NCCL plugin conflicts, SBOM-vs-observed drift, ...).

The builder performs no version-only ABI inference: every compatibility
verdict goes through :class:`preflight.abi.AbiCatalog`.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .abi import AbiCatalog
from .evidence import EvidenceBundle
from .models import (
    AbiRef,
    Finding,
    LibraryRecord,
    NodeInfo,
    OperatorBuild,
)

DEFAULT_NON_FALLBACK = [
    "driver_capability",
    "operator_build_summary",
    "nccl_abi_exact",
    "nccl_plugin_abi",
    "cxx11_abi",
]


@dataclass
class Edge:
    src: str
    dst: str
    relation: str
    verdict: str = ""
    code: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "relation": self.relation,
            "verdict": self.verdict,
            "code": self.code,
            "evidence": self.evidence,
        }


@dataclass
class FrameworkBuild:
    name: str
    version: str
    build_summary: str = ""
    source_commit: str = ""
    requires: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameworkBuild":
        data = data or {}
        return cls(
            name=str(data.get("name", "") or ""),
            version=str(data.get("version", "") or ""),
            build_summary=str(data.get("build_summary", "") or ""),
            source_commit=str(data.get("source_commit", "") or ""),
            requires=dict(data.get("requires", {}) or {}),
        )

    def abi_ref(self, key: str, kind: str) -> Optional[AbiRef]:
        spec = self.requires.get(key)
        if not isinstance(spec, dict) or not spec.get("abi_id"):
            return None
        return AbiRef(
            kind=kind,
            abi_id=str(spec.get("abi_id")),
            version=str(spec.get("version", "") or ""),
            family=str(spec.get("family", "") or ""),
            tags=dict(spec.get("tags", {}) or {}),
        )

    def driver_min_version(self) -> str:
        return str(self.requires.get("driver_min_version", "") or "")


@dataclass
class ResolvedTask:
    """Task requirements merged with the referenced framework build."""

    task_id: str
    name: str
    required_nodes: int
    framework: Optional[FrameworkBuild]
    cuda_spec: Dict[str, Any]
    nccl_spec: Dict[str, Any]
    cxx_ref: Optional[AbiRef]
    plugin_interface: str
    driver_min_version: str
    required_capabilities: List[str]
    operators: List[Dict[str, str]]
    uniform_nccl: bool
    non_fallback: List[str]
    image_digest: str
    raw: Dict[str, Any]

    @classmethod
    def from_task(cls, task: Dict[str, Any], framework: Optional[FrameworkBuild]) -> "ResolvedTask":
        task = task or {}
        framework_requires = framework.requires if framework is not None else {}

        cuda_spec = dict(framework_requires.get("cuda", {}) or {})
        cuda_spec.update(task.get("cuda", {}) or {})
        cuda_spec.setdefault("fallback", "allow")

        nccl_spec = dict(framework_requires.get("nccl", {}) or {})
        nccl_spec.update(task.get("nccl", {}) or {})
        nccl_spec.setdefault("fallback", "deny")

        cxx_spec = framework_requires.get("cxx11_abi")
        cxx_ref = None
        if isinstance(cxx_spec, dict) and cxx_spec.get("abi_id"):
            cxx_ref = AbiRef(
                kind="cxx11",
                abi_id=str(cxx_spec["abi_id"]),
                version=str(cxx_spec.get("version", "") or ""),
                family=str(cxx_spec.get("family", "") or ""),
                tags=dict(cxx_spec.get("tags", {}) or {}),
            )

        plugin_spec = dict(framework_requires.get("nccl_plugin", {}) or {})
        plugin_spec.update(task.get("nccl_plugin", {}) or {})

        driver_spec = dict(task.get("driver", {}) or {})
        driver_min = driver_spec.get("min_version")
        if not driver_min and framework is not None:
            driver_min = framework.driver_min_version()

        collective = dict(task.get("collective", {}) or {})
        return cls(
            task_id=str(task.get("task_id", "") or ""),
            name=str(task.get("name", task.get("task_id", "")) or ""),
            required_nodes=int(task.get("required_nodes", 1) or 1),
            framework=framework,
            cuda_spec=cuda_spec,
            nccl_spec=nccl_spec,
            cxx_ref=cxx_ref,
            plugin_interface=str(plugin_spec.get("interface", "") or ""),
            driver_min_version=str(driver_min or ""),
            required_capabilities=[str(c) for c in (driver_spec.get("required_capabilities", []) or [])],
            operators=[dict(op) for op in (task.get("operators", []) or [])],
            uniform_nccl=bool(collective.get("uniform_nccl_abi", True)),
            non_fallback=[str(c) for c in (task.get("non_fallback_conditions", []) or DEFAULT_NON_FALLBACK)],
            image_digest=str(task.get("image_digest", "") or ""),
            raw=dict(task),
        )

    def cuda_ref(self) -> Optional[AbiRef]:
        if not self.cuda_spec.get("abi_id"):
            return None
        return AbiRef(
            kind="cuda",
            abi_id=str(self.cuda_spec["abi_id"]),
            version=str(self.cuda_spec.get("version", "") or ""),
            family=str(self.cuda_spec.get("family", "") or ""),
            tags=dict(self.cuda_spec.get("tags", {}) or {}),
        )

    def nccl_ref(self) -> Optional[AbiRef]:
        if not self.nccl_spec.get("abi_id"):
            return None
        return AbiRef(
            kind="nccl",
            abi_id=str(self.nccl_spec["abi_id"]),
            version=str(self.nccl_spec.get("version", "") or ""),
            family=str(self.nccl_spec.get("family", "") or ""),
            tags=dict(self.nccl_spec.get("tags", {}) or {}),
        )


@dataclass
class NodeProfile:
    node: NodeInfo
    libraries: List[LibraryRecord]
    findings: List[Finding] = field(default_factory=list)
    cuda_ref: Optional[AbiRef] = None
    nccl_ref: Optional[AbiRef] = None
    plugin_records: List[LibraryRecord] = field(default_factory=list)
    operator_builds: Dict[str, OperatorBuild] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node.node_id,
            "hostname": self.node.hostname,
            "image_digest": self.node.image_digest,
            "health": self.node.health,
            "driver": self.node.driver.__dict__,
            "gpus": [gpu.__dict__ for gpu in self.node.gpus],
            "cuda_abi": self.cuda_ref.to_dict() if self.cuda_ref else None,
            "nccl_abi": self.nccl_ref.to_dict() if self.nccl_ref else None,
            "plugins": [plugin.to_dict() for plugin in self.plugin_records],
            "libraries": [lib.to_dict() for lib in self.libraries],
            "findings": [finding.to_dict() for finding in self.findings],
            "operator_builds": {digest: build.__dict__ for digest, build in self.operator_builds.items()},
        }


class CompatibilityGraph:
    def __init__(self) -> None:
        self.entities: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Edge] = []
        self.node_profiles: Dict[str, NodeProfile] = {}
        self.catalog: Optional[AbiCatalog] = None
        self.framework_index: Dict[Tuple[str, str], FrameworkBuild] = {}
        self.operator_index: Dict[str, OperatorBuild] = {}
        self.sbom: Dict[str, Any] = {}
        self.evidence_fingerprint: str = ""

    def add_entity(self, entity_id: str, entity_kind: str, **attrs: Any) -> None:
        self.entities[entity_id] = {"id": entity_id, "kind": entity_kind, **attrs}

    def add_edge(self, src: str, dst: str, relation: str, **attrs: Any) -> Edge:
        edge = Edge(src=src, dst=dst, relation=relation, **attrs)
        self.edges.append(edge)
        return edge

    def edges_for(self, entity_id: str) -> List[Edge]:
        return [edge for edge in self.edges if edge.src == entity_id or edge.dst == entity_id]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entities": list(self.entities.values()),
            "edges": [edge.to_dict() for edge in self.edges],
            "nodes": [profile.to_dict() for profile in self.node_profiles.values()],
            "evidence_fingerprint": self.evidence_fingerprint,
        }

    def resolve_task(self, task: Dict[str, Any]) -> ResolvedTask:
        framework_ref = task.get("framework") or {}
        framework = None
        if isinstance(framework_ref, dict) and framework_ref.get("name"):
            framework = self.framework_index.get(
                (str(framework_ref.get("name", "")), str(framework_ref.get("version", "") or ""))
            )
        return ResolvedTask.from_task(task, framework)


def classify_library(lib: LibraryRecord) -> str:
    """Classify an observed library as cuda/nccl/nccl_plugin/driver/other."""
    kind = (lib.kind or "").lower()
    soname = (lib.soname or "").lower()
    if kind == "cuda_runtime" or kind.startswith("cuda") or soname.startswith("libcudart"):
        return "cuda"
    if kind in ("nccl_net_plugin", "nccl_plugin") or "nccl-net" in soname:
        return "nccl_plugin"
    if kind == "nccl" or soname.startswith("libnccl.so"):
        return "nccl"
    if kind == "driver" or soname.startswith("libcuda.so"):
        return "driver"
    return "other"


class CompatibilityGraphBuilder:
    """Builds a :class:`CompatibilityGraph` from an :class:`EvidenceBundle`."""

    def build(self, bundle: EvidenceBundle) -> CompatibilityGraph:
        graph = CompatibilityGraph()
        graph.catalog = AbiCatalog.from_dict(bundle.abi_catalog)
        graph.sbom = dict(bundle.sbom or {})
        graph.evidence_fingerprint = bundle.fingerprint
        catalog = graph.catalog

        self._index_frameworks(graph, bundle.frameworks)
        self._index_operator_builds(graph, bundle.operators)
        self._add_sbom_entities(graph)

        libs_by_node: Dict[str, List[LibraryRecord]] = defaultdict(list)
        for raw_lib in bundle.libraries:
            record = LibraryRecord(
                node_id=str(raw_lib.get("node", raw_lib.get("node_id", "")) or ""),
                soname=str(raw_lib.get("soname", "") or ""),
                path=str(raw_lib.get("path", "") or ""),
                version=str(raw_lib.get("version", "") or ""),
                kind=str(raw_lib.get("kind", "library") or "library"),
                abi_id=str(raw_lib.get("abi_id", "") or ""),
                family=str(raw_lib.get("family", "") or ""),
                tags=dict(raw_lib.get("tags", {}) or {}),
                transport=str(raw_lib.get("transport", "") or ""),
                nccl_interface=str(raw_lib.get("nccl_interface", "") or ""),
                built_against_abi=str(raw_lib.get("built_against_abi", "") or ""),
                raw=dict(raw_lib),
            )
            libs_by_node[record.node_id].append(record)

        for raw_node in bundle.nodes:
            node = NodeInfo.from_dict(raw_node)
            profile = NodeProfile(node=node, libraries=list(libs_by_node.get(node.node_id, [])))
            graph.node_profiles[node.node_id] = profile
            self._populate_node_facts(profile, graph)
            self._analyze_nccl_plugins(profile, graph)
            self._reconcile_sbom(profile, graph)
            self._index_installed_operators(profile, graph)

        self._add_framework_abi_edges(graph, catalog)
        return graph

    # -- indexing ---------------------------------------------------------

    def _index_frameworks(self, graph: CompatibilityGraph, raw_frameworks: List[Dict[str, Any]]) -> None:
        for raw in raw_frameworks:
            framework = FrameworkBuild.from_dict(raw)
            graph.framework_index[(framework.name, framework.version)] = framework
            fw_id = "framework:%s@%s" % (framework.name, framework.version)
            graph.add_entity(
                fw_id,
                "framework",
                name=framework.name,
                version=framework.version,
                build_summary=framework.build_summary,
                source_commit=framework.source_commit,
            )
            for key, kind in (("cuda", "cuda"), ("nccl", "nccl"), ("cxx11_abi", "cxx11")):
                ref = framework.abi_ref(key, kind)
                if ref is not None:
                    abi_id = "abi:%s:%s" % (kind, ref.abi_id)
                    graph.add_entity(abi_id, "abi", abi_kind=kind, abi_id=ref.abi_id, family=ref.family)
                    graph.add_edge(fw_id, abi_id, "requires_abi")

    def _index_operator_builds(self, graph: CompatibilityGraph, raw_operators: List[Dict[str, Any]]) -> None:
        for raw in raw_operators:
            build = OperatorBuild.from_dict(raw)
            if not build.build_summary:
                continue
            graph.operator_index[build.build_summary] = build
            op_id = "operator-build:%s" % build.build_summary
            graph.add_entity(
                op_id,
                "operator_build",
                name=build.name,
                package=build.package,
                version=build.version,
                source_commit=build.source_commit,
                toolchain=build.toolchain,
                cuda_abi=build.cuda_abi_id,
                nccl_abi=build.nccl_abi_id,
                cxx11_abi=build.cxx11_abi,
                archs=build.archs,
            )
            if build.cuda_abi_id:
                abi_id = "abi:cuda:%s" % build.cuda_abi_id
                graph.add_entity(abi_id, "abi", abi_kind="cuda", abi_id=build.cuda_abi_id)
                graph.add_edge(op_id, abi_id, "built_against_abi")
            if build.nccl_abi_id:
                abi_id = "abi:nccl:%s" % build.nccl_abi_id
                graph.add_entity(abi_id, "abi", abi_kind="nccl", abi_id=build.nccl_abi_id)
                graph.add_edge(op_id, abi_id, "built_against_abi")

    def _add_sbom_entities(self, graph: CompatibilityGraph) -> None:
        digest = str(graph.sbom.get("digest", "") or "")
        image_id = "image:%s" % digest if digest else "image:<sbom>"
        graph.add_entity(
            image_id,
            "image",
            image=graph.sbom.get("image", ""),
            tag=graph.sbom.get("tag", ""),
            digest=digest,
            built_at=graph.sbom.get("built_at", ""),
        )
        for component in graph.sbom.get("components", []) or []:
            if not isinstance(component, dict):
                continue
            cid = "sbom-component:%s@%s" % (component.get("name", ""), component.get("version", ""))
            graph.add_entity(cid, "sbom_component", **{
                key: value for key, value in component.items()
                if isinstance(value, (str, int, float, bool, list)) or value is None
            })
            graph.add_edge(image_id, cid, "contains")

    # -- per-node facts --------------------------------------------------

    def _populate_node_facts(self, profile: NodeProfile, graph: CompatibilityGraph) -> None:
        node = profile.node
        node_id = node.node_id
        graph.add_entity(
            "node:%s" % node_id,
            "node",
            node_id=node_id,
            hostname=node.hostname,
            health=node.health,
            image_digest=node.image_digest,
            labels=node.labels,
            driver_version=node.driver.version,
            driver_max_cuda=node.driver.max_cuda_version,
            capabilities=node.driver.capabilities,
        )
        driver_id = "driver:%s" % node_id
        graph.add_entity(
            driver_id,
            "driver",
            version=node.driver.version,
            max_cuda_version=node.driver.max_cuda_version,
            capabilities=node.driver.capabilities,
        )
        graph.add_edge("node:%s" % node_id, driver_id, "has_driver")
        for capability in node.driver.capabilities:
            graph.add_edge("node:%s" % node_id, "capability:%s" % capability, "has_capability")
        if node.image_digest:
            image_id = "image:%s" % node.image_digest
            graph.add_entity(image_id, "image", digest=node.image_digest)
            graph.add_edge("node:%s" % node_id, image_id, "runs_image")

        for lib in profile.libraries:
            kind = classify_library(lib)
            lib_id = "lib:%s:%s" % (node_id, lib.soname)
            graph.add_entity(
                lib_id,
                "library",
                soname=lib.soname,
                path=lib.path,
                version=lib.version,
                library_kind=lib.kind,
                classified_as=kind,
            )
            graph.add_edge("node:%s" % node_id, lib_id, "provides_library")

            if kind == "cuda":
                profile.cuda_ref = lib.abi_ref(kind="cuda")
            elif kind == "nccl":
                profile.nccl_ref = lib.abi_ref(kind="nccl")
            elif kind == "nccl_plugin":
                profile.plugin_records.append(lib)
            elif kind == "driver":
                if lib.version and node.driver.version and lib.version != node.driver.version:
                    self._add_finding(profile, Finding(
                        code="DRIVER_LIBRARY_DRIFT",
                        severity="warning",
                        node_id=node_id,
                        gate="driver_version",
                        message="Driver library %s version %s differs from reported driver %s"
                        % (lib.soname, lib.version, node.driver.version),
                        evidence={
                            "library_version": lib.version,
                            "driver_version": node.driver.version,
                            "soname": lib.soname,
                        },
                    ))

            abi_kind = "nccl_plugin" if kind == "nccl_plugin" else kind
            abi_id_value = lib.abi_id or lib.nccl_interface
            if abi_id_value and kind in ("cuda", "nccl", "nccl_plugin"):
                abi_entity = "abi:%s:%s" % (abi_kind, abi_id_value)
                graph.add_entity(abi_entity, "abi", abi_kind=abi_kind, abi_id=abi_id_value)
                graph.add_edge(lib_id, abi_entity, "declares_abi")

    def _analyze_nccl_plugins(self, profile: NodeProfile, graph: CompatibilityGraph) -> None:
        catalog = graph.catalog or AbiCatalog({})
        node_id = profile.node.node_id
        host = profile.nccl_ref

        if profile.plugin_records and host is None:
            self._add_finding(profile, Finding(
                code="NCCL_HOST_LIBRARY_MISSING",
                severity="error",
                node_id=node_id,
                gate="nccl_plugin",
                message="NCCL plugins are present but no host libnccl ABI was observed",
                evidence={"plugins": [p.soname for p in profile.plugin_records]},
            ))

        transport_groups: Dict[str, List[LibraryRecord]] = defaultdict(list)
        for plugin in profile.plugin_records:
            lib_id = "lib:%s:%s" % (node_id, plugin.soname)
            if plugin.transport:
                transport_groups[plugin.transport].append(plugin)

            if plugin.nccl_interface and host is not None:
                supported = catalog.supported_plugin_interfaces(host.abi_id)
                if supported and plugin.nccl_interface not in supported:
                    finding = Finding(
                        code="NCCL_PLUGIN_INTERFACE_MISMATCH",
                        severity="error",
                        node_id=node_id,
                        gate="nccl_plugin",
                        message="Plugin %s requests NCCL interface %s but host NCCL %s supports %s"
                        % (plugin.soname, plugin.nccl_interface, host.abi_id, ", ".join(supported)),
                        evidence={
                            "plugin": plugin.soname,
                            "plugin_version": plugin.version,
                            "requested_interface": plugin.nccl_interface,
                            "host_nccl_abi": host.abi_id,
                            "supported_interfaces": supported,
                        },
                    )
                    self._add_finding(profile, finding)
                    graph.add_edge(
                        lib_id,
                        "abi:nccl_plugin:%s" % plugin.nccl_interface,
                        "abi_conflict",
                        verdict="mismatch",
                        code=finding.code,
                        evidence=finding.evidence,
                    )

            if plugin.built_against_abi and host is not None:
                descriptor = catalog.describe("nccl", plugin.built_against_abi) or {}
                required = AbiRef(
                    kind="nccl",
                    abi_id=plugin.built_against_abi,
                    version=str(descriptor.get("version", "") or ""),
                    family=str(descriptor.get("family", "") or ""),
                )
                decision = catalog.decide(required, host, fallback_allowed=False)
                edge = graph.add_edge(
                    lib_id,
                    "abi:nccl:%s" % host.abi_id,
                    "abi_compatibility",
                    verdict=decision.status,
                    code=decision.code,
                    evidence=decision.evidence,
                )
                if not decision.compatible:
                    finding = Finding(
                        code="NCCL_PLUGIN_ABI_MISMATCH",
                        severity="error",
                        node_id=node_id,
                        gate="nccl_plugin",
                        message="Plugin %s was built against %s but host NCCL is %s: %s"
                        % (plugin.soname, plugin.built_against_abi, host.abi_id, decision.message),
                        evidence={
                            "plugin": plugin.soname,
                            "plugin_version": plugin.version,
                            "built_against_abi": plugin.built_against_abi,
                            "host_nccl_abi": host.abi_id,
                            "decision": decision.to_dict(),
                        },
                    )
                    self._add_finding(profile, finding)
                    edge.evidence["finding_code"] = finding.code

        for transport, members in transport_groups.items():
            sonames = sorted({member.soname for member in members})
            if len(sonames) > 1:
                finding = Finding(
                    code="NCCL_PLUGIN_DUPLICATE_TRANSPORT",
                    severity="error",
                    node_id=node_id,
                    gate="nccl_plugin",
                    message="Multiple NCCL plugins advertise transport %s: %s"
                    % (transport, ", ".join(sonames)),
                    evidence={"transport": transport, "plugins": sonames},
                )
                self._add_finding(profile, finding)

    def _reconcile_sbom(self, profile: NodeProfile, graph: CompatibilityGraph) -> None:
        node_id = profile.node.node_id
        components = graph.sbom.get("components", []) or []
        by_name = {str(component.get("name", "")): component for component in components if isinstance(component, dict)}

        cuda_component = by_name.get("cuda-runtime")
        if cuda_component is not None and profile.cuda_ref is not None:
            sbom_abi = str(cuda_component.get("abi_id", "") or "")
            sbom_version = str(cuda_component.get("version", "") or "")
            if sbom_abi and sbom_abi != profile.cuda_ref.abi_id:
                finding = Finding(
                    code="SBOM_LIBRARY_DRIFT",
                    severity="warning",
                    node_id=node_id,
                    gate="cuda_abi",
                    message="SBOM declares CUDA %s (%s) but node observes %s (%s)"
                    % (sbom_version, sbom_abi, profile.cuda_ref.version, profile.cuda_ref.abi_id),
                    evidence={
                        "sbom": {"name": "cuda-runtime", "version": sbom_version, "abi_id": sbom_abi},
                        "observed": {"version": profile.cuda_ref.version, "abi_id": profile.cuda_ref.abi_id},
                    },
                )
                self._add_finding(profile, finding)
                graph.add_edge(
                    "sbom-component:cuda-runtime@%s" % sbom_version,
                    "lib:%s:%s" % (node_id, profile.cuda_ref and _cuda_soname(profile) or "libcudart"),
                    "drift",
                    verdict="mismatch",
                    code=finding.code,
                    evidence=finding.evidence,
                )

        nccl_component = by_name.get("libnccl2")
        if nccl_component is not None and profile.nccl_ref is not None:
            sbom_abi = str(nccl_component.get("abi_id", "") or "")
            if sbom_abi and sbom_abi != profile.nccl_ref.abi_id:
                finding = Finding(
                    code="SBOM_LIBRARY_DRIFT",
                    severity="warning",
                    node_id=node_id,
                    gate="nccl_abi",
                    message="SBOM declares NCCL %s (%s) but node observes %s (%s)"
                    % (nccl_component.get("version", ""), sbom_abi,
                       profile.nccl_ref.version, profile.nccl_ref.abi_id),
                    evidence={
                        "sbom": {"name": "libnccl2", "version": nccl_component.get("version", ""), "abi_id": sbom_abi},
                        "observed": {"version": profile.nccl_ref.version, "abi_id": profile.nccl_ref.abi_id},
                    },
                )
                self._add_finding(profile, finding)

        installed_digests = {op.build_summary for op in profile.node.operators if op.build_summary}
        for component in components:
            if not isinstance(component, dict) or component.get("type") != "operator":
                continue
            digest = str(component.get("build_summary", "") or "")
            if not digest:
                continue
            if digest not in installed_digests:
                finding = Finding(
                    code="SBOM_OPERATOR_NOT_INSTALLED",
                    severity="warning",
                    node_id=node_id,
                    gate="operator",
                    message="SBOM operator %s build %s is not installed with the same build summary on this node"
                    % (component.get("name", ""), digest),
                    evidence={
                        "sbom_operator": component.get("name", ""),
                        "package": component.get("package", ""),
                        "build_summary": digest,
                        "installed_digests": sorted(installed_digests),
                    },
                )
                self._add_finding(profile, finding)

    def _index_installed_operators(self, profile: NodeProfile, graph: CompatibilityGraph) -> None:
        node_id = profile.node.node_id
        for operator in profile.node.operators:
            install_id = "operator-install:%s:%s" % (node_id, operator.name)
            graph.add_entity(
                install_id,
                "installed_operator",
                name=operator.name,
                package=operator.package,
                version=operator.version,
                build_summary=operator.build_summary,
                path=operator.path,
            )
            graph.add_edge("node:%s" % node_id, install_id, "installs_operator")
            build = graph.operator_index.get(operator.build_summary)
            if build is not None:
                profile.operator_builds[operator.build_summary] = build
                graph.add_edge(
                    install_id,
                    "operator-build:%s" % operator.build_summary,
                    "matches_build_summary",
                    verdict="exact",
                    code="OPERATOR_BUILD_SUMMARY_MATCH",
                    evidence={"name": operator.name, "package": operator.package, "version": operator.version},
                )
            else:
                self._add_finding(profile, Finding(
                    code="OPERATOR_BUILD_UNREGISTERED",
                    severity="warning",
                    node_id=node_id,
                    gate="operator",
                    message="Operator %s build %s is absent from the operator build registry"
                    % (operator.name, operator.build_summary),
                    evidence={
                        "name": operator.name,
                        "package": operator.package,
                        "version": operator.version,
                        "build_summary": operator.build_summary,
                    },
                ))
                graph.add_edge(
                    install_id,
                    "operator-build:%s" % operator.build_summary,
                    "build_summary_unverified",
                    verdict="unknown",
                    code="OPERATOR_BUILD_UNREGISTERED",
                )

    def _add_framework_abi_edges(self, graph: CompatibilityGraph, catalog: AbiCatalog) -> None:
        """Record framework-vs-node ABI verdicts as graph edges."""
        for framework in graph.framework_index.values():
            fw_id = "framework:%s@%s" % (framework.name, framework.version)
            for profile in graph.node_profiles.values():
                for key, kind, provided in (
                    ("cuda", "cuda", profile.cuda_ref),
                    ("nccl", "nccl", profile.nccl_ref),
                ):
                    required = framework.abi_ref(key, kind)
                    if required is None or provided is None:
                        continue
                    decision = catalog.decide(required, provided, fallback_allowed=True)
                    graph.add_edge(
                        fw_id,
                        "abi:%s:%s" % (kind, provided.abi_id),
                        "abi_compatibility",
                        verdict=decision.status,
                        code=decision.code,
                        evidence={"node_id": profile.node.node_id, "decision": decision.to_dict()},
                    )

    @staticmethod
    def _add_finding(profile: NodeProfile, finding: Finding) -> None:
        profile.findings.append(finding)


def _cuda_soname(profile: NodeProfile) -> str:
    for lib in profile.libraries:
        if classify_library(lib) == "cuda":
            return lib.soname
    return "libcudart.so"
