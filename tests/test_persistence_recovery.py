import json
import shutil
import tempfile
import unittest
from pathlib import Path

from preflight.auditor import PreflightAuditor, PreflightStore
from tests.support import RECOVERY_DIR, build_graph

D_FA = "sha256:" + "a" * 64


class PartialNodeRecoveryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.work_dir = Path(self._tmp.name) / "recovery-cluster"
        shutil.copytree(str(RECOVERY_DIR), str(self.work_dir))
        self.state_path = Path(self._tmp.name) / "preflight-state.json"

    def tearDown(self):
        self._tmp.cleanup()

    def _audit_once(self):
        # A brand-new auditor/store instance per round points at the same
        # state file, proving persistence survives process/object restarts.
        graph, bundle = build_graph(self.work_dir)
        store = PreflightStore(str(self.state_path))
        auditor = PreflightAuditor(store)
        result = auditor.audit(bundle.tasks[0], graph)
        return result, store

    def _rewrite_nodes(self, mutate):
        nodes_path = self.work_dir / "nodes.json"
        data = json.loads(nodes_path.read_text(encoding="utf-8"))
        mutate(data)
        nodes_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def test_incremental_partial_recovery_is_persisted(self):
        # Round 1: only recov-1 has the operator and sm_80 capability.
        first, store = self._audit_once()
        self.assertEqual(first.task_id, "train-recov-3")
        self.assertEqual(first.decision, "blocked")
        self.assertEqual(first.candidate_nodes, ["recov-1"])
        self.assertEqual(first.runnable_nodes, [])
        self.assertEqual(first.shortfall, 2)
        self.assertEqual(store.latest("train-recov-3")["sequence"], 1)
        operator_condition = next(
            condition for condition in first.non_fallback_conditions
            if condition.id == "operator_build_summary"
        )
        self.assertEqual(operator_condition.status, "violated")
        first_fingerprint = first.evidence_fingerprint

        # Round 2: recov-2 recovers by installing the exact operator build.
        def recover_node_two(data):
            for node in data["nodes"]:
                if node["node_id"] == "recov-2":
                    node["operators"].append({
                        "name": "fused_attention",
                        "package": "custom_ops_attn",
                        "version": "1.2.0",
                        "build_summary": D_FA,
                        "path": "/opt/ops/attn/libcustom_attn.so",
                    })

        self._rewrite_nodes(recover_node_two)
        second, _ = self._audit_once()
        self.assertEqual(second.decision, "blocked")
        self.assertEqual(second.candidate_nodes, ["recov-1", "recov-2"])
        self.assertEqual(second.shortfall, 1)
        self.assertNotEqual(second.evidence_fingerprint, first_fingerprint)
        capability_condition = next(
            condition for condition in second.non_fallback_conditions
            if condition.id == "driver_capability"
        )
        self.assertEqual(capability_condition.status, "violated")

        # Round 3: recov-3 inventory refreshes to an sm_80-capable node.
        def recover_node_three(data):
            for node in data["nodes"]:
                if node["node_id"] == "recov-3":
                    node["driver"]["capabilities"] = ["sm_80", "nvlink", "nccl_p2p"]
                    node["gpus"] = [{
                        "index": 0,
                        "name": "NVIDIA A100-SXM4-80GB",
                        "compute_capability": "8.0",
                        "memory_mb": 81920,
                    }]

        self._rewrite_nodes(recover_node_three)
        third, _ = self._audit_once()
        self.assertEqual(third.decision, "runnable")
        self.assertEqual(
            third.runnable_nodes, ["recov-1", "recov-2", "recov-3"]
        )
        self.assertEqual(third.shortfall, 0)
        for condition in third.non_fallback_conditions:
            self.assertEqual(condition.status, "satisfied", condition.id)

        # The persistent store contains the full recovery trajectory and a
        # freshly constructed store reads the same history.
        fresh_store = PreflightStore(str(self.state_path))
        records = fresh_store.records("train-recov-3")
        self.assertEqual([record["sequence"] for record in records], [1, 2, 3])
        self.assertEqual(
            [record["result"]["decision"] for record in records],
            ["blocked", "blocked", "runnable"],
        )
        latest = fresh_store.latest("train-recov-3")
        self.assertEqual(latest["sequence"], 3)
        self.assertEqual(
            latest["result"]["runnable_nodes"],
            ["recov-1", "recov-2", "recov-3"],
        )
        self.assertTrue(self.state_path.exists())


if __name__ == "__main__":
    unittest.main()
