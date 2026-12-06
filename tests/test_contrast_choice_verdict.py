"""EXP-149's verdict, pinned so the first both-ends arm cannot be confused with its predecessors.

The selector commits on the threshold-free score correlation between the source map and the client's own
cluster discriminant: every client takes the soft map at the shipped frame and `fourwide` alone takes the
cluster map at the granted placement, in all three seeds, so the specialised clients are held, `fourwide` is
reoriented and the cost stays inside the trade. The statistic EXP-148 offered - the source map's AUROC against
the clusters' implied classes - is recorded as refuted in its deployable form (V-370 pins the record).
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp149-contrast-choice.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
BUGS = ROOT / "docs" / "BUG_LOG.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-149 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_statistic_the_threshold_and_the_expectations_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("the shipped frame", bar["ships_at"])
        self.assertIn("Pearson correlation", bar["rule"])
        self.assertAlmostEqual(bar["selector"]["threshold"], 0.5, 12)
        self.assertIn("probe_separates", bar["selector"]["admission"])
        expected = bar["selector"]["expected"]
        self.assertAlmostEqual(expected["truth"]["realmatch_fourwide"], 0.1861, 12)
        self.assertAlmostEqual(expected["truth"]["realmatch_fourtris"], 0.9956, 12)
        self.assertAlmostEqual(bar["hold_bar"]["pooled"]["0"], 0.5400303927057506 - 0.020, 12)
        self.assertAlmostEqual(bar["reorient_bar"]["fourwide_exact_pooled"], 0.061072 + 0.020, 12)
        self.assertIn("all three seeds", bar["aggregation"])


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_exp143_through_exp148_and_separates(self):
        report = load()
        self.assertFalse(report["void"])
        for block, entry in report["seeds"].items():
            for name, value in entry["gates"].items():
                self.assertTrue(value, (block, name))
            self.assertTrue(entry["gates"]["probe_separates"], block)
            self.assertTrue(entry["gates"]["cosine_choice_reproduces_exp148"], block)


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_all_three_claims_are_met_in_all_three_draws(self):
        self.assertEqual(self.report["verdicts"],
                         {"choice_holds_clients": "met", "choice_reorients_fourwide": "met",
                          "ship_cost_held": "met"})
        self.assertEqual(self.report["attribution"], "choice-holds-both")
        for name in self.report["verdicts"]:
            self.assertEqual(self.report["aggregation"][name]["per_seed"],
                             {"0": True, "1": True, "2": True}, name)

    def test_the_commitments_are_the_same_in_every_seed(self):
        for block in ("0", "1", "2"):
            choices = self.report["seeds"][block]["choices"]
            for name in ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint"):
                self.assertEqual(choices["own"][name]["arm"], "soft", (block, name))
            self.assertEqual(choices["truth"]["realmatch_fourwide"]["arm"], "adapted", block)
            for name in ("realmatch_fourtris", "realmatch_blueprint"):
                self.assertEqual(choices["truth"][name]["arm"], "soft", (block, name))
            self.assertLess(choices["truth"]["realmatch_fourwide"]["score_agreement"], 0.5, block)
            self.assertGreater(choices["own"]["realmatch_fourwide"]["score_agreement"], 0.5, block)

    def test_the_numbers_are_the_record(self):
        own = [round(self.report["seeds"][b]["totals"]["own"]["choice"], 6) for b in ("0", "1", "2")]
        exact = [round(self.report["seeds"][b]["totals"]["truth"]["choice"], 6) for b in ("0", "1", "2")]
        self.assertEqual(own, [0.526658, 0.523095, 0.531066])
        self.assertEqual(exact, [0.718530, 0.720451, 0.717823])
        for block in ("0", "1", "2"):
            reorient = self.report["seeds"][block]["claims"]["choice_reorients_fourwide"]
            self.assertGreater(reorient["fourwide_exact_pooled"], 0.49, block)
            self.assertGreaterEqual(reorient["fourwide_exact_board_median"], 0.519, block)
            self.assertGreater(reorient["fourwide_exact_auroc"], 0.85, block)
            cost = self.report["seeds"][block]["claims"]["ship_cost_held"]
            self.assertLessEqual(cost["shipped_pooled_loss"], 0.020, block)
            self.assertTrue(cost["shipped_arm_still_clears"]["clears"], block)

    def test_the_report_carries_every_statistic_that_drove_a_decision(self):
        for block in ("0", "1", "2"):
            for frame in ("own", "truth"):
                for name, entry in self.report["seeds"][block]["choices"][frame].items():
                    for key in ("score_agreement", "statistic", "cosine", "implied_occupied", "diagnosis",
                                "arm"):
                        self.assertIn(key, entry, (block, frame, name, key))

    def test_the_implied_class_statistic_is_recorded_as_refuted(self):
        for block in ("0", "1", "2"):
            entry = self.report["seeds"][block]["choices"]["truth"]["realmatch_fourwide"]
            self.assertGreater(entry["statistic"], 0.5, block)
            self.assertLess(entry["diagnosis"]["implied_vs_truth"], 0.75, block)
            self.assertLess(entry["diagnosis"]["source_vs_truth"], 0.25, block)

    def test_the_record_names_the_result_and_the_defect(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-149 - result", cards)
        self.assertIn("(1) Holds the specialised clients: met in all three draws.", cards)
        self.assertIn("(2) Reorients `fourwide`: met in all three draws.", cards)
        self.assertIn("(3) Deployment cost: met in all three draws.", cards)
        self.assertIn("Amended by EXP-149, 2026-12-06", cards)
        self.assertIn("V-370", BUGS.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("holds both ends", state)
        self.assertIn("runs/suite-checkpoint-r34-job.json", state)


if __name__ == "__main__":
    unittest.main()
