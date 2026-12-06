"""The re-issue guard: a report from another head is evidence, not a file to overwrite (V-362).

The EXP-135 re-issue wrote the same report path as its pre-refactor run and destroyed that run's
report, leaving only its receipt and log. These tests pin the refusal so the next re-issue cannot do
it silently.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    sys.path.insert(0, str(ROOT / "scripts"))
    import exp135_head_at_frame as harness


@unittest.skipUnless(HAS_TORCH, "optional train dependency required")
class ReportGuardTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "report.json"

    def tearDown(self):
        self.directory.cleanup()

    def report(self, head):
        return {"experiment": "EXP-135", "git": {"head": head, "dirty": False}}

    def test_a_report_from_another_head_is_refused(self):
        harness.write_report(self.path, self.report("a"*40))
        with self.assertRaises(SystemExit):
            harness.write_report(self.path, self.report("b"*40))
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["git"]["head"], "a"*40)

    def test_the_same_head_rewrites_and_an_explicit_re_issue_replaces(self):
        harness.write_report(self.path, self.report("a"*40))
        harness.write_report(self.path, self.report("a"*40))
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["git"]["head"], "a"*40)
        harness.write_report(self.path, self.report("b"*40), overwrite=True)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["git"]["head"], "b"*40)

    def test_a_report_without_a_recorded_head_is_replaced(self):
        self.path.write_text(json.dumps({"experiment": "EXP-135"}), encoding="utf-8")
        harness.write_report(self.path, self.report("c"*40))
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["git"]["head"], "c"*40)


if __name__ == "__main__":
    unittest.main()
