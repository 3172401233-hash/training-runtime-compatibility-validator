"""Command line entry point for the pre-run auditor.

Example:

    python -m preflight.cli --evidence tests/fixtures/cluster \
        --state /tmp/preflight-state.json --json

The command only reads evidence JSON and writes the audit state file; it
never imports or executes training code.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .auditor import AuditResult, PreflightAuditor, PreflightStore
from .evidence import load_evidence
from .graph import CompatibilityGraphBuilder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m preflight.cli",
        description="Pre-run compatibility audit over SBOM/ABI/driver/operator evidence.",
    )
    parser.add_argument("--evidence", required=True,
                        help="Evidence directory (sbom.json, nodes.json, ...) or a bundled JSON file")
    parser.add_argument("--state", default=".preflight/state.json",
                        help="Persistent preflight result JSON path (default: .preflight/state.json)")
    parser.add_argument("--task", default=None, help="Audit only the task with this task_id")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON results")
    return parser


def render_text(results: List[AuditResult], state_path: str) -> str:
    lines = ["Preflight audit (no training executed)", "State: %s" % state_path, ""]
    for result in results:
        lines.append(
            "[%s] decision=%s required=%d runnable=%s shortfall=%d"
            % (
                result.task_id,
                result.decision,
                result.required_nodes,
                ",".join(result.runnable_nodes) if result.runnable_nodes else "<none>",
                result.shortfall,
            )
        )
        if result.fallback_events:
            for event in result.fallback_events:
                lines.append("  fallback: %s on %s (%s)" % (event["code"], event["node_id"], event["gate"]))
        for condition in result.non_fallback_conditions:
            lines.append(
                "  condition %-24s %s" % (condition.id, condition.status.upper())
            )
        for verdict in result.node_verdicts:
            status = "ELIGIBLE " if verdict.eligible else "BLOCKED  "
            detail = ",".join(verdict.blocking_codes) if verdict.blocking_codes else "all gates passed"
            selected = " [selected]" if verdict.selected else ""
            lines.append("  %s %s%s -> %s" % (status, verdict.node_id, selected, detail))
        lines.append("")
    runnable = all(result.decision == "runnable" for result in results)
    lines.append("SUMMARY: %s" % ("all tasks runnable" if runnable else "one or more tasks blocked"))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bundle = load_evidence(args.evidence)
        graph = CompatibilityGraphBuilder().build(bundle)
        store = PreflightStore(args.state)
        auditor = PreflightAuditor(store)
        tasks = list(bundle.tasks)
        if args.task:
            tasks = [task for task in tasks if str(task.get("task_id", "")) == args.task]
            if not tasks:
                print("error: task not found: %s" % args.task, file=sys.stderr)
                return 1
        results = auditor.audit_all(tasks, graph)
    except FileNotFoundError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    except (ValueError, KeyError) as exc:
        print("error: invalid evidence: %s" % exc, file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps([result.to_dict() for result in results], ensure_ascii=False, indent=2))
    else:
        print(render_text(results, args.state))
    return 0 if all(result.decision == "runnable" for result in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
