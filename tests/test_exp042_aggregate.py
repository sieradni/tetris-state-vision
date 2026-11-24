"""EXP-042's aggregate quotes its read: no number in it is recomputed or remembered."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "docs" / "evidence" / "exp042-v4native" / "result.json"
READ = ROOT / "runs" / "exp042-read.json"


class Exp042AggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = json.loads(RESULT.read_text(encoding="utf-8"))
        cls.read = json.loads(READ.read_text(encoding="utf-8"))

    def test_the_aggregate_is_the_read(self):
        self.assertEqual(self.body["trial"], "EXP-042")
        self.assertEqual(self.body["decision"], self.read["decision"])
        self.assertEqual(self.body["arms"], self.read["arms"])
        self.assertEqual(self.body["gates"], self.read["gates"])

    def test_the_verdict_and_its_distance_are_the_measured_ones(self):
        decision = self.body["decision"]
        self.assertEqual(decision["verdict"], "refused")
        self.assertAlmostEqual(decision["identity_f1"], 0.663170, places=6)
        self.assertAlmostEqual(decision["vs_replacement"], -0.199467, places=6)
        self.assertAlmostEqual(decision["vs_claim"], -0.204533, places=6)
        self.assertAlmostEqual(decision["bound"], 0.808950, places=6)

    def test_the_prediction_is_compared_not_restated(self):
        outcome = self.body["card_outcome"]
        self.assertTrue(outcome["prediction_held"])
        self.assertIsNone(outcome["contradiction"])
        self.assertEqual(outcome["predicted_verdict"], "refused")
        self.assertLessEqual(outcome["predicted_range"][0], outcome["measured_f1"])
        self.assertLessEqual(outcome["measured_f1"], outcome["predicted_range"][1])

    def test_every_gate_passed_and_the_native_gate_is_among_them(self):
        self.assertEqual(sorted(self.body["gates"]),
                         ["bound", "capacity", "native", "population", "reference"])
        for name, gate in self.body["gates"].items():
            self.assertTrue(gate["passed"], name)
        self.assertIn("262144", self.body["gates"]["native"]["detail"])

    def test_the_next_object_is_the_width_lever_the_evidence_names(self):
        self.assertIn("trunk-width", self.body["next_object"]["object"])
        self.assertIn("0.862637", self.body["next_object"]["requires"])


if __name__ == "__main__":
    unittest.main()
