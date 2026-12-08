import tempfile
import unittest
from pathlib import Path

from preflight.evidence import EvidenceBundle, EvidenceValidationError, load_evidence, validate_bundle


def minimal_bundle() -> EvidenceBundle:
    return EvidenceBundle.from_dict({
        "abi_catalog": {"schema_version": 1},
        "sbom": {},
        "frameworks": [],
        "operators": [],
        "libraries": [],
        "nodes": [
            {
                "node_id": "node-1",
                "driver": {"version": "550.54.14", "max_cuda_version": "12.4", "capabilities": []},
                "gpus": [],
                "operators": [],
            }
        ],
        "tasks": [{"task_id": "task-1", "required_nodes": 1}],
    })


class EvidenceValidationTest(unittest.TestCase):
    def test_minimal_complete_bundle_passes(self):
        validate_bundle(minimal_bundle())

    def test_duplicate_task_ids_and_invalid_node_count_rejected(self):
        bundle = minimal_bundle()
        bundle.tasks = [
            {"task_id": "same", "required_nodes": 1},
            {"task_id": "same", "required_nodes": 0},
        ]
        with self.assertRaises(EvidenceValidationError) as context:
            validate_bundle(bundle)
        message = str(context.exception)
        self.assertIn("duplicate task_id: same", message)
        self.assertIn("invalid required_nodes", message)

    def test_unresolved_framework_reference_rejected(self):
        bundle = minimal_bundle()
        bundle.tasks = [{
            "task_id": "task-framework",
            "required_nodes": 1,
            "framework": {"name": "pytorch", "version": "2.4.1+cu124"},
        }]
        with self.assertRaises(EvidenceValidationError) as context:
            validate_bundle(bundle)
        self.assertIn("unresolved framework pytorch@2.4.1+cu124", str(context.exception))

    def test_directory_without_core_files_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(EvidenceValidationError) as context:
                load_evidence(str(Path(tmp)))
            self.assertIn("abi_catalog.json", str(context.exception))
            self.assertIn("nodes.json", str(context.exception))
            self.assertIn("tasks.json", str(context.exception))


if __name__ == "__main__":
    unittest.main()
