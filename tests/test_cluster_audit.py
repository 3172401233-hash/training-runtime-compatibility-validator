import json
import tempfile
import unittest
from pathlib import Path

from preflight.auditor import PreflightAuditor, PreflightStore
from tests.support import CLUSTER_DIR, CONFLICT_DIR, build_graph

D_FA = "sha256:" + "a" * 64
D_STALE = "sha256:" + "b" * 64


class ClusterAuditTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.state_path = Path(self._tmp.name) / "preflight-state.json"
        self.graph, self.bundle = build_graph(CLUSTER_DIR)
        self.store = PreflightStore(str(self.state_path))
        self.auditor = PreflightAuditor(self.store)
        self.task = next(
            task for task in self.bundle.tasks if task["task_id"] == "train-llm-h100"
        )
        self.result = self.auditor.audit(self.task, self.graph)
        self.verdicts = {verdict.node_id: verdict for verdict in self.result.node_verdicts}

    def tearDown(self):
        self._tmp.cleanup()

    def test_decision_selects_exactly_two_runnable_nodes(self):
        self.assertEqual(self.result.decision, "runnable")
        self.assertEqual(self.result.required_nodes, 2)
        self.assertEqual(self.result.runnable_nodes, ["node-h100-1", "node-h100-2"])
        self.assertEqual(self.result.candidate_nodes, ["node-h100-1", "node-h100-2"])
        self.assertEqual(self.result.shortfall, 0)
        selected = {node_id for node_id, verdict in self.verdicts.items() if verdict.selected}
        self.assertEqual(selected, {"node-h100-1", "node-h100-2"})
        self.assertEqual(self.result.sequence, 1)
        self.assertTrue(self.state_path.exists())

    def test_mixed_nodes_capability_trap(self):
        good_one = self.verdicts["node-h100-1"]
        self.assertTrue(good_one.eligible)
        codes = {check.code for check in good_one.checks}
        self.assertIn("CUDA_ABI_EXACT", codes)
        self.assertIn("NCCL_ABI_EXACT", codes)
        self.assertIn("NCCL_PLUGIN_INTERFACE_OK", codes)
        self.assertIn("OPERATOR_BUILD_MATCH", codes)

        a100 = self.verdicts["node-a100-1"]
        self.assertFalse(a100.eligible)
        self.assertIn("DRIVER_CAPABILITY_MISSING", a100.blocking_codes)
        # The numeric driver floor passes: version alone is not the gate.
        version_check = next(check for check in a100.checks if check.gate == "driver_version")
        self.assertEqual(version_check.status, "passed")
        self.assertEqual(version_check.code, "DRIVER_VERSION_OK")
        cap_check = next(check for check in a100.checks if check.code == "DRIVER_CAPABILITY_MISSING")
        self.assertEqual(cap_check.evidence["capability"], "sm_90")
        self.assertIn("sm_80", cap_check.evidence["driver_capabilities"])
        self.assertEqual(cap_check.evidence["gpus"][0]["compute_capability"], "8.0")

    def test_cuda_minor_fallback_recorded_as_evidence(self):
        fallback_node = self.verdicts["node-h100-2"]
        self.assertTrue(fallback_node.eligible)
        cuda_check = next(check for check in fallback_node.checks if check.gate == "cuda_abi")
        self.assertEqual(cuda_check.status, "fallback")
        self.assertEqual(cuda_check.code, "CUDA_MINOR_FALLBACK")
        self.assertEqual(
            cuda_check.evidence["provided"]["abi_id"], "cuda-12.1"
        )
        self.assertEqual(len(self.result.fallback_events), 1)
        self.assertEqual(self.result.fallback_events[0]["node_id"], "node-h100-2")
        self.assertEqual(self.result.fallback_events[0]["code"], "CUDA_MINOR_FALLBACK")
        # The exact-CUDA node must not produce fallback events.
        self.assertEqual(
            [event for event in self.result.fallback_events if event["node_id"] == "node-h100-1"],
            [],
        )

    def test_nccl_plugin_conflict_rejects_node(self):
        bad = self.verdicts["node-bad-plugin"]
        self.assertFalse(bad.eligible)
        codes = set(bad.blocking_codes)
        self.assertIn("NCCL_PLUGIN_INTERFACE_MISMATCH", codes)
        self.assertIn("NCCL_PLUGIN_ABI_MISMATCH", codes)
        self.assertIn("NCCL_PLUGIN_DUPLICATE_TRANSPORT", codes)
        self.assertIn("NCCL_PLUGIN_CONFLICT", codes)
        # The stale plugin carries the same version string as host NCCL but
        # its ABI/interface do not match.
        abi_check = next(check for check in bad.checks if check.code == "NCCL_PLUGIN_ABI_MISMATCH")
        self.assertEqual(abi_check.evidence["plugin_version"], "2.21.5")
        self.assertEqual(abi_check.evidence["host_nccl_abi"], "nccl-2.21")

    def test_operator_package_missing(self):
        missing = self.verdicts["node-missing-op"]
        self.assertFalse(missing.eligible)
        self.assertIn("OPERATOR_PACKAGE_MISSING", missing.blocking_codes)
        check = next(check for check in missing.checks if check.code == "OPERATOR_PACKAGE_MISSING")
        self.assertEqual(check.evidence["required_name"], "fused_attention")
        self.assertEqual(check.evidence["required_build_summary"], D_FA)
        self.assertEqual(check.evidence["installed_operators"], [])

    def test_operator_build_summary_mismatch_ignores_package_name(self):
        stale = self.verdicts["node-stale-op"]
        self.assertFalse(stale.eligible)
        self.assertIn("OPERATOR_BUILD_MISMATCH", stale.blocking_codes)
        check = next(check for check in stale.checks if check.code == "OPERATOR_BUILD_MISMATCH")
        self.assertEqual(check.evidence["required_build_summary"], D_FA)
        installed = check.evidence["installed"]
        self.assertEqual(len(installed), 1)
        # Same package name and even same package version, different build.
        self.assertEqual(installed[0]["package"], "custom_ops_attn")
        self.assertEqual(installed[0]["version"], "1.2.0")
        self.assertEqual(installed[0]["build_summary"], D_STALE)

    def test_non_fallback_conditions_are_satisfied_for_selected_fleet(self):
        conditions = self.result.non_fallback_conditions
        self.assertEqual(
            [condition.id for condition in conditions],
            [
                "driver_capability",
                "operator_build_summary",
                "nccl_abi_exact",
                "nccl_plugin_abi",
                "cxx11_abi",
            ],
        )
        for condition in conditions:
            self.assertFalse(condition.fallback_allowed)
            self.assertEqual(condition.status, "satisfied", condition.id)
            self.assertTrue(condition.evidence)
            for item in condition.evidence:
                self.assertIn(item["node_id"], self.result.runnable_nodes)
        # CUDA minor fallback is allowed by policy and is not a hard condition.
        self.assertNotIn("cuda_abi", [condition.id for condition in conditions])

    def test_persistent_record_matches_result(self):
        latest = self.store.latest("train-llm-h100")
        self.assertIsNotNone(latest)
        self.assertEqual(latest["sequence"], 1)
        self.assertEqual(latest["task_id"], "train-llm-h100")
        self.assertEqual(latest["input_fingerprint"], self.graph.evidence_fingerprint)
        self.assertEqual(latest["result"]["decision"], "runnable")
        on_disk = json.loads(self.state_path.read_text(encoding="utf-8"))
        records = on_disk["tasks"]["train-llm-h100"]["records"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["result"]["runnable_nodes"], self.result.runnable_nodes)

    def test_second_task_tier_selection_and_forward_capability(self):
        task = next(task for task in self.bundle.tasks if task["task_id"] == "train-llm-a100")
        result = self.auditor.audit(task, self.graph)
        self.assertEqual(result.decision, "runnable")
        self.assertEqual(result.runnable_nodes, ["node-a100-1"])
        # H100 nodes satisfy sm_80 via higher compute capability and remain
        # candidates even though the deterministic one-node pick is a100-1.
        self.assertIn("node-h100-1", result.candidate_nodes)
        self.assertIn("node-h100-2", result.candidate_nodes)
        conditions = {condition.id: condition for condition in result.non_fallback_conditions}
        self.assertEqual(conditions["driver_capability"].status, "satisfied")

    def test_audit_all_persists_each_task(self):
        results = self.auditor.audit_all(self.bundle.tasks, self.graph)
        self.assertEqual({result.task_id for result in results},
                         {"train-llm-h100", "train-llm-a100"})
        # setUp audited the h100 task once; audit_all appends one more run
        # for every task in the bundle.
        self.assertEqual(len(self.store.records("train-llm-h100")), 2)
        self.assertEqual(len(self.store.records("train-llm-a100")), 1)
        self.assertEqual(
            [record["result"]["decision"] for record in self.store.records("train-llm-a100")],
            ["runnable"],
        )


class ConflictFleetTest(unittest.TestCase):
    def test_all_nodes_with_plugin_conflict_block_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            graph, bundle = build_graph(CONFLICT_DIR)
            auditor = PreflightAuditor(PreflightStore(str(state_path)))
            result = auditor.audit(bundle.tasks[0], graph)

            self.assertEqual(result.decision, "blocked")
            self.assertEqual(result.runnable_nodes, [])
            self.assertEqual(result.candidate_nodes, [])
            self.assertEqual(result.shortfall, 2)
            self.assertTrue(any(code.startswith("NCCL_PLUGIN") for code in result.blocking_codes))

            plugin_condition = next(
                condition for condition in result.non_fallback_conditions
                if condition.id == "nccl_plugin_abi"
            )
            self.assertEqual(plugin_condition.status, "violated")
            self.assertTrue(
                any(item["code"] == "NCCL_PLUGIN_DUPLICATE_TRANSPORT"
                    for item in plugin_condition.evidence)
            )
            capability_condition = next(
                condition for condition in result.non_fallback_conditions
                if condition.id == "driver_capability"
            )
            self.assertEqual(capability_condition.status, "satisfied")

            latest = PreflightStore(str(state_path)).latest("train-conflict-fleet")
            self.assertEqual(latest["result"]["decision"], "blocked")


if __name__ == "__main__":
    unittest.main()
