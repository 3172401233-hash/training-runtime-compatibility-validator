import unittest

from preflight.acceptance import benchmark_scale, build_matrix_cases, run_matrix


class AcceptanceMatrixTest(unittest.TestCase):
    def test_mixed_matrix_has_zero_false_allow_and_low_false_reject(self):
        report = run_matrix(build_matrix_cases(legal_samples=24))

        self.assertGreaterEqual(report.legal_total, 20)
        self.assertGreaterEqual(report.incompatible_total, 20)
        self.assertEqual(report.false_allowances, [])
        self.assertEqual(report.false_rejections, [])
        self.assertLess(report.false_rejection_rate, 0.01)
        self.assertTrue(report.passed)

    def test_every_explicit_incompatible_family_is_represented(self):
        cases = build_matrix_cases(legal_samples=0)
        blocked_names = {case.name for case in cases if case.expected == "blocked"}
        for required in (
            "blocked-driver-too-old",
            "blocked-sm90-capability-on-a100",
            "blocked-cuda-major-family",
            "blocked-cuda-fallback-denied",
            "blocked-nccl-abi-minor-drift",
            "blocked-plugin-interface-and-build-abi",
            "blocked-duplicate-plugin-transport",
            "blocked-operator-build-summary-mismatch",
            "blocked-cxx11-tag-mismatch",
            "blocked-operator-arch-unsupported",
        ):
            self.assertIn(required, blocked_names)

    def test_scale_probe_stays_under_ten_seconds(self):
        scale = benchmark_scale(node_count=128, task_count=2)
        self.assertTrue(scale["within_budget"], scale)
        self.assertLess(scale["total_seconds"], 10.0)
        self.assertEqual(scale["node_count"], 128)
        self.assertEqual(scale["task_count"], 2)
        self.assertTrue(all(item["decision"] == "runnable" for item in scale["decisions"]))


if __name__ == "__main__":
    unittest.main()
