"""EXP-148's verdict, pinned so the refuted selector cannot be softened into a near miss.

Every client-frame-seed cosine is positive, so the label-free choice committed all three clients to EXP-147's
soft map: the specialised clients are held (claims 1 and 3 met) and `fourwide` is untouched (claim 2 refused).
The negative result is the finding, and V-369 records that the smoke probe already contradicted the card.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp148-rule-choice.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
BUGS = ROOT / "docs" / "BUG_LOG.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-148 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_selector_and_its_threshold_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("the shipped frame", bar["ships_at"])
        self.assertIn("cosine", bar["rule"])
        self.assertIn("`cosine > 0`", bar["rule"])
        self.assertIn("cosine <= 0", bar["rule"])
        self.assertAlmostEqual(bar["hold_bar"]["pooled"]["0"], 0.5400303927057506-0.020, 12)
        self.assertAlmostEqual(bar["hold_bar"]["realmatch_fourtris"]["0"],
                               0.6382868937048504-0.020, 12)
        self.assertAlmostEqual(bar["reorient_bar"]["fourwide_exact_pooled"], 0.061072+0.020, 12)
        self.assertAlmostEqual(bar["reorient_bar"]["fourwide_exact_auroc"], 0.520, 12)


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_exp143_through_exp147(self):
        report = load()
        self.assertFalse(report["void"])
        for block, entry in report["seeds"].items():
            for name, value in entry["gates"].items():
                self.assertTrue(value, (block, name))
            self.assertTrue(entry["gates"]["soft_rule_reproduces_exp147"], block)


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_selector_never_fires_on_any_client_frame_or_seed(self):
        for block in ("0", "1", "2"):
            for frame in ("own", "truth"):
                for name, entry in self.report["seeds"][block]["choices"][frame].items():
                    self.assertGreater(entry["cosine"], 0.0, (block, frame, name))
                    self.assertEqual(entry["arm"], "soft", (block, frame, name))

    def test_the_choice_arm_is_the_soft_arm(self):
        for block in ("0", "1", "2"):
            totals = self.report["seeds"][block]["totals"]
            for frame in ("own", "truth"):
                self.assertEqual(totals[frame]["choice"], totals[frame]["soft"], (block, frame))
        pooled = [round(self.report["seeds"][b]["totals"]["own"]["choice"], 6) for b in ("0", "1", "2")]
        self.assertEqual(pooled, [0.526658, 0.523095, 0.531066])

    def test_the_held_and_refused_claims(self):
        self.assertEqual(self.report["verdicts"],
                         {"choice_holds_clients": "met", "choice_reorients_fourwide": "refused",
                          "ship_cost_held": "met"})
        self.assertEqual(self.report["attribution"], "holds-but-still-inverted")
        for block in ("0", "1", "2"):
            reorient = self.report["seeds"][block]["claims"]["choice_reorients_fourwide"]
            self.assertLess(reorient["fourwide_exact_pooled"], 0.01, block)
            self.assertEqual(reorient["fourwide_exact_board_median"], 0.0, block)
            self.assertLess(reorient["fourwide_exact_auroc"], 0.25, block)
            cost = self.report["seeds"][block]["claims"]["ship_cost_held"]
            self.assertLessEqual(cost["shipped_pooled_loss"], 0.020, block)
            self.assertTrue(cost["shipped_arm_still_clears"]["clears"], block)

    def test_the_magnitude_ordering_flips_between_frames(self):
        # the granted placement separates the inverted client as the smallest cosine, the shipped frame as the
        # largest - so neither the sign nor the ordering is a usable threshold
        for block in ("0", "1", "2"):
            choices = self.report["seeds"][block]["choices"]
            truth = choices["truth"]
            own = choices["own"]
            self.assertLess(truth["realmatch_fourwide"]["cosine"],
                            min(truth["realmatch_fourtris"]["cosine"],
                                truth["realmatch_blueprint"]["cosine"]), block)
            self.assertGreater(own["realmatch_fourwide"]["cosine"],
                               max(own["realmatch_fourtris"]["cosine"],
                                   own["realmatch_blueprint"]["cosine"]), block)

    def test_the_record_names_the_refutation(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-148 - result", cards)
        self.assertIn("(2) Reorients `fourwide`: refused in all three draws.", cards)
        self.assertIn("(1) Holds the specialised clients: met in all three draws**", cards)
        self.assertIn("Amended by EXP-148, 2026-12-06", cards)
        self.assertIn("V-369", cards)
        self.assertIn("V-369", BUGS.read_text(encoding="utf-8"))
        log = (ROOT / "docs" / "CHECKPOINT_LOG.md").read_text(encoding="utf-8")
        self.assertIn("a whole-direction cosine cannot see the inversion", log)
        self.assertIn("runs/suite-checkpoint-r34-job.json",
                      STATE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
