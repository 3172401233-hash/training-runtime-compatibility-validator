"""Shared helpers for the unittest suite."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

from preflight.auditor import PreflightAuditor, PreflightStore
from preflight.evidence import EvidenceBundle, load_evidence
from preflight.graph import CompatibilityGraph, CompatibilityGraphBuilder

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
CLUSTER_DIR = FIXTURES_DIR / "cluster"
RECOVERY_DIR = FIXTURES_DIR / "recovery"
CONFLICT_DIR = FIXTURES_DIR / "conflict"


def build_graph(evidence_path: Union[Path, str] = CLUSTER_DIR) -> Tuple[CompatibilityGraph, EvidenceBundle]:
    bundle = load_evidence(str(evidence_path))
    graph = CompatibilityGraphBuilder().build(bundle)
    return graph, bundle


def make_auditor(state_path: Union[Path, str]) -> Tuple[PreflightAuditor, PreflightStore]:
    store = PreflightStore(str(state_path))
    return PreflightAuditor(store), store
