#!/usr/bin/env python3
"""Run the deterministic compatibility acceptance matrix.

Examples:

    python tools/acceptance_check.py
    python tools/acceptance_check.py --legal-samples 320 --scale-nodes 1024

The command prints a JSON report and exits non-zero when an incompatible case
is allowed, a legal case is rejected, the false-rejection budget is exceeded,
or the scale probe misses the ten-second preflight budget.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preflight.acceptance import (  # noqa: E402
    MAX_FALSE_REJECTION_RATE,
    PERFORMANCE_BUDGET_SECONDS,
    acceptance_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run preflight compatibility acceptance checks")
    parser.add_argument("--legal-samples", type=int, default=160,
                        help="Deterministic legal mixed-combination samples (default: 160)")
    parser.add_argument("--scale-nodes", type=int, default=256,
                        help="Synthetic nodes for the scale probe (default: 256)")
    parser.add_argument("--scale-tasks", type=int, default=4,
                        help="Synthetic tasks for the scale probe (default: 4)")
    parser.add_argument("--max-false-rejection-rate", type=float,
                        default=MAX_FALSE_REJECTION_RATE,
                        help="Maximum allowed legal-task rejection rate")
    parser.add_argument("--budget-seconds", type=float,
                        default=PERFORMANCE_BUDGET_SECONDS,
                        help="Maximum scale-probe elapsed seconds")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.legal_samples < 0 or args.scale_nodes < 1 or args.scale_tasks < 1:
        print("error: sample and scale counts must be positive", file=sys.stderr)
        return 1

    report = acceptance_report(
        legal_samples=args.legal_samples,
        scale_nodes=args.scale_nodes,
        scale_tasks=args.scale_tasks,
    )
    report["thresholds"]["max_false_rejection_rate"] = args.max_false_rejection_rate
    report["thresholds"]["preflight_seconds"] = args.budget_seconds
    report["passed"] = (
        report["passed"]
        and report["matrix"]["false_rejection_rate"] < args.max_false_rejection_rate
        and report["scale"]["total_seconds"] <= args.budget_seconds
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
