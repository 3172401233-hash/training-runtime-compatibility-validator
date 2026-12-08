import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from preflight.cli import main
from tests.support import CLUSTER_DIR, CONFLICT_DIR, RECOVERY_DIR


class CliTest(unittest.TestCase):
    def test_cluster_json_reports_runnable_and_writes_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main([
                    "--evidence", str(CLUSTER_DIR),
                    "--state", str(state_path),
                    "--json",
                ])
            self.assertEqual(exit_code, 0, output.getvalue())
            payload = json.loads(output.getvalue())
            self.assertEqual(
                {result["task_id"] for result in payload},
                {"train-llm-h100", "train-llm-a100"},
            )
            self.assertTrue(state_path.exists())
            on_disk = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertIn("train-llm-h100", on_disk["tasks"])

    def test_text_output_with_task_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main([
                    "--evidence", str(CLUSTER_DIR),
                    "--state", str(state_path),
                    "--task", "train-llm-h100",
                ])
            self.assertEqual(exit_code, 0)
            text = output.getvalue()
            self.assertIn("decision=runnable", text)
            self.assertIn("node-h100-2", text)
            self.assertIn("CUDA_MINOR_FALLBACK", text)

    def test_conflict_fleet_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main([
                    "--evidence", str(CONFLICT_DIR),
                    "--state", str(state_path),
                ])
            self.assertEqual(exit_code, 2)
            self.assertIn("decision=blocked", output.getvalue())
            self.assertIn("NCCL_PLUGIN_DUPLICATE_TRANSPORT", output.getvalue())

    def test_missing_task_returns_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                exit_code = main([
                    "--evidence", str(RECOVERY_DIR),
                    "--state", str(state_path),
                    "--task", "does-not-exist",
                ])
            self.assertEqual(exit_code, 1)
            self.assertIn("task not found", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
