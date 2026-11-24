"""EXP-044's aggregate is its two reads, paired, plus the cross-budget join to EXP-043."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/"docs"/"evidence"/"exp044-trunkwidth-longer"/"result.json"
READS = {"192": ROOT/"runs"/"exp044-read-base.json", "240": ROOT/"runs"/"exp044-read-d240.json"}


class Exp044AggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = json.loads(RESULT.read_text(encoding="utf-8"))
        cls.reads = {arm: json.loads(path.read_text(encoding="utf-8"))
                     for arm, path in READS.items()}
        cls.card = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")

    def test_the_aggregate_is_the_two_reads(self):
        self.assertEqual(self.body["trial"], "EXP-044")
        self.assertEqual(self.body["steps"], 1024)
        for arm in ("192", "240"):
            read = self.reads[arm]
            self.assertEqual(self.body["arms"][arm]["identity"], read["arms"]["identity"])
            self.assertEqual(self.body["gates"][arm], read["gates"])

    def test_the_paired_delta_is_measured_and_the_lever_still_misses_the_bar(self):
        paired = self.body["paired"]
        self.assertAlmostEqual(paired["control_f1"], 0.631462, places=6)
        self.assertAlmostEqual(paired["lever_f1"], 0.756720, places=6)
        self.assertAlmostEqual(paired["delta_f1"], 0.125258, places=6)
        self.assertEqual(paired["boards"], 15)
        self.assertEqual(paired["boards_with_positive_delta"], 13)
        self.assertGreaterEqual(paired["delta_f1"], 0.020)
        self.assertEqual(paired["width_signal"], "above_floor")
        self.assertAlmostEqual(paired["delta_vs_replacement"], -0.105917, places=6)
        self.assertAlmostEqual(paired["delta_vs_claim"], -0.110983, places=6)

    def test_the_rule_rejects_the_lever_though_the_width_signal_is_above_the_floor(self):
        decision = self.body["decision"]
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["verdict"], "refused")
        self.assertIn("refused", self.body["answer"])
        self.assertIn("above the 0.02 claim floor", self.body["answer"])

    def test_the_cross_budget_join_is_derived_from_exp043_s_reads(self):
        paired = self.body["paired"]
        self.assertAlmostEqual(paired["at_256_steps"]["control_f1"], 0.663170, places=6)
        self.assertAlmostEqual(paired["at_256_steps"]["delta_f1"], 0.019968, places=6)
        self.assertAlmostEqual(paired["budget_effect"]["control"], -0.031708, places=6)
        self.assertAlmostEqual(paired["budget_effect"]["lever"], 0.073582, places=6)

    def test_the_prediction_is_compared_not_restated(self):
        outcome = self.body["card_outcome"]
        self.assertFalse(outcome["prediction_held"])
        self.assertEqual(outcome["predicted_verdict"], "refused")
        self.assertEqual(outcome["measured_verdict"], "refused")
        self.assertTrue(any("control" in clause for clause in outcome["missed_clauses"]))
        self.assertTrue(any("delta" in clause for clause in outcome["missed_clauses"]))

    def test_every_gate_of_both_arms_passed(self):
        for arm in ("192", "240"):
            self.assertTrue(all(gate["passed"] for gate in self.body["gates"][arm].values()), arm)
            self.assertIn("width", self.body["gates"][arm])
            self.assertIn("native", self.body["gates"][arm])

    def test_the_next_object_follows_the_declared_branch(self):
        self.assertIn("canonicalizer", self.body["next_object"]["object"])

    def test_the_card_records_the_result_the_document_and_the_receipts(self):
        result = self.card.split("### Result (2026-11-24) - `refused`", 1)[0]
        self.assertIn("EXP-044", self.card)
        narrative = (ROOT/"docs"/"EXP044_LONGER.md").read_text(encoding="utf-8")
        for fragment in ("0.756720", "0.631462", "+0.125258", "13", "refused",
                         "runs/exp044-read-base-job.json", "runs/exp044-read-d240-job.json"):
            self.assertIn(fragment, narrative)


if __name__ == "__main__":
    unittest.main()
