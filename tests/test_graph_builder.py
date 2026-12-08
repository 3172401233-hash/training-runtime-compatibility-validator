import unittest

from tests.support import CLUSTER_DIR, build_graph


class GraphBuilderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph, cls.bundle = build_graph(CLUSTER_DIR)

    def test_all_nodes_profiled_with_entities_and_edges(self):
        self.assertEqual(
            set(self.graph.node_profiles),
            {
                "node-h100-1",
                "node-h100-2",
                "node-a100-1",
                "node-bad-plugin",
                "node-missing-op",
                "node-stale-op",
            },
        )
        entity_kinds = {entity["kind"] for entity in self.graph.entities.values()}
        for expected in ("image", "framework", "abi", "operator_build", "node", "driver", "library"):
            self.assertIn(expected, entity_kinds)
        relations = {edge.relation for edge in self.graph.edges}
        for expected in ("contains", "requires_abi", "provides_library", "declares_abi",
                         "installs_operator", "matches_build_summary", "abi_compatibility"):
            self.assertIn(expected, relations)

    def test_evidence_fingerprint_is_stable_and_present(self):
        self.assertTrue(self.graph.evidence_fingerprint.startswith("sha256:"))
        second_graph, second_bundle = build_graph(CLUSTER_DIR)
        self.assertEqual(second_graph.evidence_fingerprint, self.graph.evidence_fingerprint)
        self.assertEqual(second_bundle.fingerprint, self.bundle.fingerprint)

    def test_framework_to_cuda_fallback_edge_recorded(self):
        fallback_edges = [
            edge for edge in self.graph.edges
            if edge.relation == "abi_compatibility"
            and edge.code == "CUDA_MINOR_FALLBACK"
            and edge.evidence.get("node_id") == "node-h100-2"
        ]
        self.assertEqual(len(fallback_edges), 1)
        self.assertEqual(fallback_edges[0].verdict, "fallback")
        self.assertIn("cuda-12.1", fallback_edges[0].dst)

    def test_nccl_plugin_conflict_findings(self):
        profile = self.graph.node_profiles["node-bad-plugin"]
        codes = {finding.code for finding in profile.findings}
        self.assertIn("NCCL_PLUGIN_INTERFACE_MISMATCH", codes)
        self.assertIn("NCCL_PLUGIN_ABI_MISMATCH", codes)
        self.assertIn("NCCL_PLUGIN_DUPLICATE_TRANSPORT", codes)
        error_gates = {finding.gate for finding in profile.findings if finding.severity == "error"}
        self.assertEqual(error_gates, {"nccl_plugin"})

    def test_sbom_drift_and_missing_operator_cross_source_findings(self):
        h100_2 = self.graph.node_profiles["node-h100-2"]
        drift = [f for f in h100_2.findings if f.code == "SBOM_LIBRARY_DRIFT"]
        self.assertTrue(drift)
        self.assertEqual(drift[0].evidence["observed"]["abi_id"], "cuda-12.1")
        self.assertEqual(drift[0].evidence["sbom"]["abi_id"], "cuda-12.4")

        missing = self.graph.node_profiles["node-missing-op"]
        self.assertIn("SBOM_OPERATOR_NOT_INSTALLED", {f.code for f in missing.findings})

        stale = self.graph.node_profiles["node-stale-op"]
        # The stale digest is a registered older build, so no unregistered warning.
        self.assertNotIn("OPERATOR_BUILD_UNREGISTERED", {f.code for f in stale.findings})
        self.assertIn(
            "sha256:" + "b" * 64,
            stale.operator_builds,
        )

    def test_graph_serializes(self):
        document = self.graph.to_dict()
        self.assertIn("edges", document)
        self.assertIn("nodes", document)
        self.assertTrue(document["edges"])


if __name__ == "__main__":
    unittest.main()
