"""Declarative ABI compatibility policy engine.

ABI compatibility is decided from explicit ``abi_id`` / family policy /
declared compatibility edges / decisive tags. Raw version equality is never
used as an ABI proof: two components can share a version string while being
built against different ABI generations.

The catalog is project-maintained policy data (``abi_catalog.json``); the
engine fails closed for ABI identities it cannot verify.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .models import AbiRef

EXACT = "exact"
FALLBACK = "fallback"
MISMATCH = "mismatch"
UNKNOWN = "unknown"


@dataclass
class AbiDecision:
    status: str
    code: str
    message: str
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def compatible(self) -> bool:
        return self.status in (EXACT, FALLBACK)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "code": self.code,
            "message": self.message,
            "evidence": self.evidence,
        }


class AbiCatalog:
    """Loads ABI families, identities, fallback edges and plugin interfaces."""

    def __init__(self, raw: Optional[Dict[str, Any]] = None):
        self.raw = raw or {}
        self.kinds: Dict[str, Dict[str, Any]] = {}
        self.families: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.abi_index: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Dict[str, Any]] = []
        self.plugin_interfaces: Dict[str, List[str]] = {}
        self._parse()

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AbiCatalog":
        return cls(data or {})

    def _parse(self) -> None:
        if isinstance(self.raw, dict) and "abi" in self.raw:
            abi_block = self.raw.get("abi") or {}
        else:
            abi_block = self.raw or {}
        for kind, kind_data in (abi_block or {}).items():
            if not isinstance(kind_data, dict):
                continue
            self.kinds[kind] = kind_data
            self.families[kind] = {
                str(fid): dict(policy)
                for fid, policy in (kind_data.get("families", {}) or {}).items()
                if isinstance(policy, dict)
            }
            for version, descriptor in (kind_data.get("abi_versions", {}) or {}).items():
                if not isinstance(descriptor, dict):
                    continue
                abi_id = str(descriptor.get("abi_id") or version)
                self.abi_index["%s:%s" % (kind, abi_id)] = {
                    "kind": kind,
                    "abi_id": abi_id,
                    "version": str(version),
                    **descriptor,
                }
        self.edges = [dict(edge) for edge in (self.raw.get("compatibility_edges", []) or [])]
        self.plugin_interfaces = {
            str(abi_id): [str(item) for item in (interfaces or [])]
            for abi_id, interfaces in (self.raw.get("nccl_plugin_interfaces", {}) or {}).items()
        }

    def describe(self, kind: str, abi_id: str) -> Optional[Dict[str, Any]]:
        return self.abi_index.get("%s:%s" % (kind, abi_id))

    def supported_plugin_interfaces(self, nccl_abi_id: str) -> List[str]:
        return list(self.plugin_interfaces.get(nccl_abi_id, []) or [])

    def _find_edge(
        self, kind: str, required_abi: str, provided_abi: str
    ) -> Optional[Dict[str, Any]]:
        for edge in self.edges:
            if (
                edge.get("kind") == kind
                and edge.get("required_abi") == required_abi
                and edge.get("provided_abi") == provided_abi
            ):
                return edge
        return None

    def decide(
        self,
        required: AbiRef,
        provided: AbiRef,
        fallback_allowed: bool = True,
    ) -> AbiDecision:
        evidence = {
            "required": required.to_dict(),
            "provided": provided.to_dict(),
            "fallback_allowed": fallback_allowed,
        }
        if required.kind != provided.kind:
            return AbiDecision(
                MISMATCH,
                "ABI_KIND_MISMATCH",
                "ABI kinds differ: required %s, provided %s" % (required.kind, provided.kind),
                evidence,
            )

        for key in sorted(set(required.tags) | set(provided.tags)):
            if key in required.tags and key in provided.tags and required.tags[key] != provided.tags[key]:
                return AbiDecision(
                    MISMATCH,
                    "ABI_TAG_MISMATCH",
                    "ABI tag %s differs: required=%r provided=%r"
                    % (key, required.tags[key], provided.tags[key]),
                    evidence,
                )
        for key, required_value in required.tags.items():
            if key not in provided.tags:
                return AbiDecision(
                    UNKNOWN,
                    "ABI_TAG_UNVERIFIED",
                    "Required decisive ABI tag %s=%r is absent from the provided evidence"
                    % (key, required_value),
                    evidence,
                )

        if required.abi_id and provided.abi_id and required.abi_id == provided.abi_id:
            return AbiDecision(
                EXACT,
                "ABI_EXACT",
                "Exact ABI identity match for %s" % required.abi_id,
                evidence,
            )

        edge = self._find_edge(required.kind, required.abi_id, provided.abi_id)
        if edge is not None:
            verdict = str(edge.get("verdict", MISMATCH))
            code = str(edge.get("code") or ("ABI_EDGE_%s" % verdict.upper()))
            if verdict == EXACT:
                return AbiDecision(
                    EXACT, code, str(edge.get("message") or "Declared exact ABI edge"), evidence
                )
            if verdict == FALLBACK:
                if not fallback_allowed:
                    return AbiDecision(
                        MISMATCH,
                        "FALLBACK_POLICY_DENIED",
                        "Declared fallback edge is forbidden by the task policy",
                        evidence,
                    )
                return AbiDecision(
                    FALLBACK,
                    code,
                    str(edge.get("message")
                        or "Declared ABI fallback edge: %s -> %s"
                        % (required.abi_id, provided.abi_id)),
                    evidence,
                )
            return AbiDecision(
                MISMATCH,
                code,
                str(edge.get("message") or "Declared incompatible ABI edge"),
                evidence,
            )

        required_known = (
            self.describe(required.kind, required.abi_id) is not None if required.abi_id else False
        )
        provided_known = (
            self.describe(provided.kind, provided.abi_id) is not None if provided.abi_id else False
        )
        if not required_known or not provided_known:
            return AbiDecision(
                UNKNOWN,
                "ABI_UNVERIFIED",
                "ABI identity %s/%s is not registered in the ABI catalog; failing closed"
                % (required.abi_id, provided.abi_id),
                evidence,
            )

        family_id = required.family or provided.family
        family = self.families.get(required.kind, {}).get(family_id) if family_id else None
        if family is not None and required.family and required.family == provided.family:
            if family.get("minor_compatible"):
                if not fallback_allowed:
                    return AbiDecision(
                        MISMATCH,
                        "FALLBACK_POLICY_DENIED",
                        "Same ABI family %s but the task forbids minor fallback" % family_id,
                        evidence,
                    )
                return AbiDecision(
                    FALLBACK,
                    "%s_MINOR_FALLBACK" % required.kind.upper(),
                    "Same ABI family %s with a policy-gated minor-version fallback" % family_id,
                    evidence,
                )
            return AbiDecision(
                MISMATCH,
                "ABI_FAMILY_EXACT_ONLY",
                "ABI family %s requires exact ABI identity; minor drift is not compatible by policy"
                % family_id,
                evidence,
            )
        return AbiDecision(
            MISMATCH,
            "ABI_NOT_COMPATIBLE",
            "No compatibility rule for %s -> %s" % (required.abi_id, provided.abi_id),
            evidence,
        )
