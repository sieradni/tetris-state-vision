"""EXP-043's aggregate is its two reads, paired: no number in it is recomputed."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "docs" / "evidence" / "exp043-trunkwidth" / "result.json"
READS = {192: ROOT/"runs"/"exp043-read-base.json", 240: ROOT/"runs"/"exp043-read-d240.json"}


class Exp043AggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = json.loads(RESULT.read_text(encoding="utf-8"))
        cls.reads = {arm: json.loads(path.read_text(encoding="utf-8")) for arm, path in READS.items()}

    def test_the_aggregate_is_the_two_reads(self):
        self.assertEqual(self.body["trial"], "EXP-043")
        for arm in ("192", "240"):
            read = self.reads[int(arm)]
            self.assertEqual(self.body["arms"][arm]["identity"], read["arms"]["identity"])
            self.assertEqual(self.body["arms"][arm]["bound"], read["arms"]["bound"])
            self.assertEqual(self.body["gates"][arm], read["gates"])

    def test_the_control_reproduces_exp042_to_the_digit(self):
        exp042 = json.loads((ROOT/"runs"/"exp042-read.json").read_text(encoding="utf-8"))
        self.assertEqual(self.body["arms"]["192"]["identity"], exp042["arms"]["identity"])

    def test_the_paired_delta_and_the_bars_are_the_measured_ones(self):
        paired = self.body["paired"]
        self.assertAlmostEqual(paired["control_f1"], 0.663170, places=6)
        self.assertAlmostEqual(paired["lever_f1"], 0.683138, places=6)
        self.assertAlmostEqual(paired["delta_f1"], 0.019968, places=6)
        self.assertEqual(paired["boards"], 15)
        self.assertLess(paired["delta_f1"], 0.020)
        self.assertAlmostEqual(self.body["decision"]["vs_replacement"], -0.179499, places=6)

    def test_the_rule_rejects_the_lever_and_says_so(self):
        decision = self.body["decision"]
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["verdict"], "refused")
        self.assertEqual(self.body["arms"]["240"]["identity"]["f1"], 0.683138)

    def test_the_declared_prediction_is_compared_not_restated(self):
        outcome = self.body["card_outcome"]
        self.assertTrue(outcome["prediction_held"])
        self.assertIsNone(outcome["contradiction"])
        self.assertEqual(outcome["predicted_verdict"], "refused")
        self.assertLessEqual(outcome["predicted_range"][0], outcome["measured_f1"])
        self.assertLessEqual(outcome["measured_f1"], outcome["predicted_range"][1])
        self.assertLessEqual(outcome["measured_delta"], outcome["predicted_delta"][1])

    def test_every_gate_of_both_arms_passed_including_width_and_native(self):
        for arm in ("192", "240"):
            self.assertTrue(all(gate["passed"] for gate in self.body["gates"][arm].values()), arm)
            self.assertIn("width", self.body["gates"][arm])
            self.assertIn("native", self.body["gates"][arm])

    def test_the_next_object_follows_the_declared_branch(self):
        self.assertIn("longer v4-native schedule", self.body["next_object"]["object"])

    def test_the_tool_closed_the_block_with_a_gate_that_closes_the_head(self):
        # V-252/V-253: a re-issued block moves with the code head, so the invariants are the joins
        # and the groups, not a receipt number from the block this aggregate carried before.
        verification = self.body["verification"]
        self.assertRegex(verification["head"], r"^[0-9a-f]{7}$")
        self.assertFalse(verification["git_dirty"])
        if "suite" in verification:
            self.assertRegex(verification["suite"]["path"], r"^runs/exp0\d\d-suite-r\d+-job\.json$")
            self.assertGreater(verification["suite"]["tests"], 3000)
        # V-267: the corpus closes in its own group, never beside the suite.
        self.assertNotIn("corpus_gate", verification)
        self.assertRegex(self.body["receipts"]["corpus"], r"^runs/exp042-corpus-r\d+-job\.json$")


if __name__ == "__main__":
    unittest.main()
