import unittest

from preflight.abi import FALLBACK, MISMATCH, EXACT, UNKNOWN, AbiCatalog
from preflight.evidence import load_evidence
from preflight.models import AbiRef
from tests.support import CLUSTER_DIR


class AbiRuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = AbiCatalog.from_dict(load_evidence(str(CLUSTER_DIR)).abi_catalog)

    def test_exact_abi_id_match(self):
        required = AbiRef("cuda", "cuda-12.4", version="12.4", family="cuda12")
        provided = AbiRef("cuda", "cuda-12.4", version="12.4.1", family="cuda12")
        decision = self.catalog.decide(required, provided)
        self.assertEqual(decision.status, EXACT)
        self.assertEqual(decision.code, "ABI_EXACT")

    def test_cuda_minor_fallback_is_policy_gated(self):
        required = AbiRef("cuda", "cuda-12.4", version="12.4", family="cuda12")
        provided = AbiRef("cuda", "cuda-12.1", version="12.1.4", family="cuda12")
        allowed = self.catalog.decide(required, provided, fallback_allowed=True)
        self.assertEqual(allowed.status, FALLBACK)
        self.assertEqual(allowed.code, "CUDA_MINOR_FALLBACK")
        denied = self.catalog.decide(required, provided, fallback_allowed=False)
        self.assertEqual(denied.status, MISMATCH)
        self.assertEqual(denied.code, "FALLBACK_POLICY_DENIED")

    def test_same_version_string_is_not_abi_match(self):
        # Two artifacts may both carry version "2.21.5" while their ABI
        # identities differ (e.g. a relabeled plugin built against 2.18).
        required = AbiRef("nccl", "nccl-2.21", version="2.21.5", family="nccl2")
        provided = AbiRef("nccl", "nccl-2.18", version="2.21.5", family="nccl2")
        decision = self.catalog.decide(required, provided, fallback_allowed=True)
        self.assertFalse(decision.compatible)
        self.assertEqual(decision.status, MISMATCH)
        self.assertEqual(decision.code, "ABI_FAMILY_EXACT_ONLY")

    def test_same_raw_version_different_abi_identity_fails_closed(self):
        required = AbiRef("cuda", "cuda-12.4", version="12.4", family="cuda12")
        provided = AbiRef("cuda", "cuda-12.4-legacy", version="12.4", family="cuda12-legacy")
        decision = self.catalog.decide(required, provided)
        self.assertEqual(decision.status, UNKNOWN)
        self.assertEqual(decision.code, "ABI_UNVERIFIED")
        self.assertFalse(decision.compatible)

    def test_major_cuda_family_mismatch(self):
        required = AbiRef("cuda", "cuda-12.4", version="12.4", family="cuda12")
        provided = AbiRef("cuda", "cuda-11.8", version="11.8.0", family="cuda11")
        decision = self.catalog.decide(required, provided, fallback_allowed=True)
        self.assertEqual(decision.status, MISMATCH)
        self.assertEqual(decision.code, "CUDA_MAJOR_ABI_MISMATCH")

    def test_cxx11_tag_is_decisive(self):
        required = AbiRef(
            "cxx11", "cxx11abi-1", version="1", family="cxx11",
            tags={"GLIBCXX_USE_CXX11_ABI": "1"},
        )
        provided = AbiRef(
            "cxx11", "cxx11abi-0", version="0", family="cxx11",
            tags={"GLIBCXX_USE_CXX11_ABI": "0"},
        )
        decision = self.catalog.decide(required, provided, fallback_allowed=False)
        self.assertEqual(decision.code, "ABI_TAG_MISMATCH")
        self.assertFalse(decision.compatible)

    def test_plugin_interface_support_map(self):
        self.assertIn("ncclNet_v12", self.catalog.supported_plugin_interfaces("nccl-2.21"))
        self.assertNotIn("ncclNet_v10", self.catalog.supported_plugin_interfaces("nccl-2.21"))
        self.assertIn("ncclNet_v10", self.catalog.supported_plugin_interfaces("nccl-2.18"))


if __name__ == "__main__":
    unittest.main()
