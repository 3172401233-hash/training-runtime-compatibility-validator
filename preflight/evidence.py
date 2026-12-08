"""Loading and content fingerprinting of preflight evidence documents.

The builder accepts either a directory containing the conventional JSON
files or a single bundled JSON document. All evidence is local data; no
network or runtime introspection is performed.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

EVIDENCE_FILES = {
    "sbom": "sbom.json",
    "libraries": "libraries.json",
    "frameworks": "frameworks.json",
    "abi_catalog": "abi_catalog.json",
    "operators": "operators.json",
    "nodes": "nodes.json",
    "tasks": "tasks.json",
}

LIST_WRAPPERS = {
    "libraries": "libraries",
    "frameworks": "frameworks",
    "operators": "operator_builds",
    "nodes": "nodes",
    "tasks": "tasks",
}

REQUIRED_DIRECTORY_FILES = ("abi_catalog.json", "nodes.json", "tasks.json")


class EvidenceValidationError(ValueError):
    """Raised when evidence is structurally incomplete or internally inconsistent."""


def canonical_json(obj: Any) -> str:
    """Deterministic JSON encoding used for evidence fingerprints."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint(obj: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def validate_bundle(bundle: "EvidenceBundle") -> None:
    """Validate the small cross-source invariants needed for fail-closed audit."""
    errors: List[str] = []

    if not isinstance(bundle.abi_catalog, dict) or not bundle.abi_catalog:
        errors.append("abi_catalog.json is empty")
    if not bundle.nodes:
        errors.append("nodes.json contains no nodes")
    if not bundle.tasks:
        errors.append("tasks.json contains no tasks")

    node_ids = set()
    for index, node in enumerate(bundle.nodes):
        if not isinstance(node, dict):
            errors.append("nodes[%d] must be an object" % index)
            continue
        if node.get("driver") is not None and not isinstance(node.get("driver"), dict):
            errors.append("nodes[%d].driver must be an object" % index)
        if "gpus" in node and not isinstance(node.get("gpus"), list):
            errors.append("nodes[%d].gpus must be a list" % index)
        if "operators" in node and not isinstance(node.get("operators"), list):
            errors.append("nodes[%d].operators must be a list" % index)
        node_id = str(node.get("node_id", "") or "")
        if not node_id:
            errors.append("nodes[%d].node_id is required" % index)
        elif node_id in node_ids:
            errors.append("duplicate node_id: %s" % node_id)
        else:
            node_ids.add(node_id)

    task_ids = set()
    for index, task in enumerate(bundle.tasks):
        if not isinstance(task, dict):
            errors.append("tasks[%d] must be an object" % index)
            continue
        task_id = str(task.get("task_id", "") or "")
        if not task_id:
            errors.append("tasks[%d].task_id is required" % index)
        elif task_id in task_ids:
            errors.append("duplicate task_id: %s" % task_id)
        else:
            task_ids.add(task_id)
        required_nodes = task.get("required_nodes", 1)
        if isinstance(required_nodes, bool) or not isinstance(required_nodes, int) or required_nodes < 1:
            errors.append("task %s has invalid required_nodes=%r" % (task_id or index, required_nodes))
        framework_ref = task.get("framework")
        if isinstance(framework_ref, dict) and framework_ref.get("name"):
            framework_key = (
                str(framework_ref.get("name", "") or ""),
                str(framework_ref.get("version", "") or ""),
            )
            framework_keys = {
                (str(framework.get("name", "") or ""), str(framework.get("version", "") or ""))
                for framework in bundle.frameworks
                if isinstance(framework, dict)
            }
            if framework_key not in framework_keys:
                errors.append(
                    "task %s references unresolved framework %s@%s"
                    % (task_id or index, framework_key[0], framework_key[1])
                )
        for operator_index, operator in enumerate(task.get("operators", []) or []):
            if not isinstance(operator, dict):
                errors.append("task %s operators[%d] must be an object" % (task_id or index, operator_index))
            elif not str(operator.get("name", "") or "") or not str(operator.get("build_summary", "") or ""):
                errors.append(
                    "task %s operators[%d] requires name and build_summary"
                    % (task_id or index, operator_index)
                )

    for index, library in enumerate(bundle.libraries):
        if not isinstance(library, dict):
            errors.append("libraries[%d] must be an object" % index)
            continue
        library_node = str(library.get("node", library.get("node_id", "")) or "")
        if library_node and node_ids and library_node not in node_ids:
            errors.append(
                "libraries[%d] references unknown node %s" % (index, library_node)
            )

    if errors:
        raise EvidenceValidationError("invalid evidence: " + "; ".join(errors))


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@dataclass
class EvidenceBundle:
    """Normalized, source-agnostic view of all preflight evidence."""

    sbom: Dict[str, Any] = field(default_factory=dict)
    libraries: List[Dict[str, Any]] = field(default_factory=list)
    frameworks: List[Dict[str, Any]] = field(default_factory=list)
    abi_catalog: Dict[str, Any] = field(default_factory=dict)
    operators: List[Dict[str, Any]] = field(default_factory=list)
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    tasks: List[Dict[str, Any]] = field(default_factory=list)
    source: str = "<memory>"
    fingerprint: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any], source: str = "<memory>") -> "EvidenceBundle":
        data = data or {}

        def list_value(key: str) -> List[Dict[str, Any]]:
            value = data.get(key, [])
            if isinstance(value, dict):
                value = value.get(LIST_WRAPPERS.get(key, key), [])
            if value is None:
                return []
            return list(value)

        sbom = data.get("sbom")
        abi_catalog = data.get("abi_catalog")
        bundle = cls(
            sbom=sbom if isinstance(sbom, dict) else {},
            libraries=list_value("libraries"),
            frameworks=list_value("frameworks"),
            abi_catalog=abi_catalog if isinstance(abi_catalog, dict) else {},
            operators=list_value("operators"),
            nodes=list_value("nodes"),
            tasks=list_value("tasks"),
            source=source,
        )
        bundle.fingerprint = fingerprint(bundle.normalized())
        return bundle

    def normalized(self) -> Dict[str, Any]:
        return {
            "sbom": self.sbom,
            "libraries": self.libraries,
            "frameworks": self.frameworks,
            "abi_catalog": self.abi_catalog,
            "operators": self.operators,
            "nodes": self.nodes,
            "tasks": self.tasks,
        }


def load_evidence(path: str) -> EvidenceBundle:
    """Load evidence from a directory of JSON files or one bundle JSON."""
    target = Path(path)
    if target.is_file():
        bundle = EvidenceBundle.from_dict(_load_json(target), source=str(target))
        validate_bundle(bundle)
        return bundle
    if target.is_dir():
        raw: Dict[str, Any] = {}
        for key, filename in EVIDENCE_FILES.items():
            candidate = target / filename
            if candidate.is_file():
                raw[key] = _load_json(candidate)
            elif key in ("sbom", "abi_catalog"):
                raw[key] = {}
            else:
                raw[key] = []
        missing_core = [
            filename for filename in REQUIRED_DIRECTORY_FILES
            if not (target / filename).is_file()
        ]
        if missing_core:
            raise EvidenceValidationError(
                "evidence directory %s is missing required file(s): %s"
                % (target, ", ".join(missing_core))
            )
        bundle = EvidenceBundle.from_dict(raw, source=str(target))
        validate_bundle(bundle)
        return bundle
    raise FileNotFoundError("evidence path not found: %s" % path)
