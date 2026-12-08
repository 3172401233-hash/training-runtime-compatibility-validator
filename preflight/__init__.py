"""Training runtime preflight: compatibility graph + persistent auditor.

Two collaborating components:

* :class:`preflight.graph.CompatibilityGraphBuilder` reads image SBOM,
  dynamic libraries, framework versions, CUDA/NCCL ABI policy, driver
  capabilities, operator build summaries and the node inventory and builds
  a compatibility graph with per-node facts and conflict findings.
* :class:`preflight.auditor.PreflightAuditor` evaluates training tasks
  against that graph, persists every preflight run and computes the runnable
  node set together with the non-fallback gates.

The package only reads evidence files and writes local audit state. It never
loads training libraries, launches collectives or runs training workloads.
"""

from .abi import AbiCatalog, AbiDecision
from .auditor import (
    AuditResult,
    GateCondition,
    NodeVerdict,
    PreflightAuditor,
    PreflightStore,
)
from .evidence import (
    EvidenceBundle,
    EvidenceValidationError,
    canonical_json,
    fingerprint,
    load_evidence,
)
from .graph import CompatibilityGraph, CompatibilityGraphBuilder, ResolvedTask
from .models import AbiRef, Finding
from .versions import compare_versions, version_gte, version_parts

__version__ = "1.0.0"

__all__ = [
    "AbiCatalog",
    "AbiDecision",
    "AbiRef",
    "AuditResult",
    "CompatibilityGraph",
    "CompatibilityGraphBuilder",
    "EvidenceBundle",
    "EvidenceValidationError",
    "Finding",
    "GateCondition",
    "NodeVerdict",
    "PreflightAuditor",
    "PreflightStore",
    "ResolvedTask",
    "canonical_json",
    "compare_versions",
    "fingerprint",
    "load_evidence",
    "version_gte",
    "version_parts",
]
