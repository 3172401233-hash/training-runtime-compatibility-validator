import unittest

from preflight.versions import compare_versions, version_gte, version_parts


class VersionParsingTest(unittest.TestCase):
    def test_numeric_components_ignore_suffixes(self):
        self.assertEqual(version_parts("2.4.1+cu124"), (2, 4, 1))
        self.assertEqual(version_parts("550.54.14"), (550, 54, 14))
        self.assertEqual(version_parts("v12.4.1"), (12, 4, 1))
        self.assertEqual(version_parts("2.21.5-rc1"), (2, 21, 5))
        self.assertEqual(version_parts(None), ())

    def test_compare_pads_segments(self):
        self.assertEqual(compare_versions("12.4", "12.4.0"), 0)
        self.assertEqual(compare_versions("550.54.14", "525.60.13"), 1)
        self.assertEqual(compare_versions("525.60.13", "550.54.14"), -1)

    def test_driver_floor_gate(self):
        self.assertTrue(version_gte("550.54.14", "525.60.13"))
        self.assertTrue(version_gte("525.60.13", "525.60.13"))
        self.assertFalse(version_gte("520.60.13", "525.60.13"))
        self.assertTrue(version_gte("anything", ""))
        self.assertFalse(version_gte(None, "525.60.13"))


if __name__ == "__main__":
    unittest.main()
