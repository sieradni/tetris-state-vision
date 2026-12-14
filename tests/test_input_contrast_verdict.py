"""EXP-193's verdict, pinned: the contrast that protects a client loses the direction, so the axis closes.

The transform keeps a flat region's own level and reads `0.565487`/`0.561734`/`0.570539` pooled against the banked
`0.540030`, restores `blueprint` (`+0.013` to `+0.031` of its median), and loses `fourwide` (`-0.037` to `-0.095`)
with its granted-frame AUROC `0.458`-`0.489` - below chance - while its row-reversed control reads higher than the
candidate in every seed. `src/` takes nothing and DIRECTION addendum 119 closes the receptive-field axis.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp193-input-contrast.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"

RENAMES = "featurisation"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-193 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_transform_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("blur_K(I)", bar["mechanism"])
        self.assertIn("sd_R(I)", bar["mechanism"])
        self.assertIn("FLIP_TOP_BOTTOM", bar["control"])
        self.assertEqual(bar["shape"]["parameters_added"], 0)
        self.assertEqual(bar["shape"]["training"], "none")
        self.assertEqual(bar["shape"]["gain"], 2.0)
        self.assertAlmostEqual(bar["shape"]["context_weight"], 0.25, 6)
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)

    def test_the_attribution_probe_is_recorded_and_its_terms_separate(self):
        rows = load()["bar"]["diagnostics"]["rows"]
        self.assertAlmostEqual(rows["native"], 0.4758, 4)
        self.assertGreater(rows["declared"], rows["native"])
        self.assertLess(rows["control"], 0.40)
        self.assertAlmostEqual(rows["context_only"], rows["native"], 4)


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_the_record(self):
        for block, entry in load()["seeds"].items():
            self.assertTrue(all(entry["gates"].values()), block)
            self.assertEqual(len(entry["gates"]), 5)

    def test_three_blocks_are_merged(self):
        report = load()
        self.assertEqual(len(report["merged_from"]), 3)
        self.assertFalse(report["void"])


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_mechanism_is_refused_and_the_kill_fires(self):
        self.assertEqual(self.report["attribution"], "input-featurisation-fails")
        for name in ("the_featurisation_beats_the_banked_read", "the_control_does_not_lift",
                     "composition_is_additive"):
            self.assertEqual(self.report["verdicts"][name], "refused", name)

    def test_the_candidate_reads_the_record_three_seed_table(self):
        for block, value in (("0", 0.565487), ("1", 0.561734), ("2", 0.570539)):
            claim = self.report["seeds"][block]["claims"]["the_featurisation_beats_the_banked_read"]
            self.assertAlmostEqual(claim["pooled"], value, 6, block)
            self.assertGreaterEqual(claim["pooled"], 0.560030, block)

    def test_the_protected_client_is_restored_and_the_other_one_pays(self):
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["the_featurisation_beats_the_banked_read"]
            change = claim["client_median_change_vs_banked"]
            self.assertGreater(change["realmatch_blueprint"], 0.010, block)
            self.assertLess(change["realmatch_fourwide"], -0.020, block)
            self.assertFalse(claim["no_client_harmed"], block)
            self.assertFalse(claim["clears"], block)

    def test_the_direction_is_gone_and_the_control_carries_more_of_it(self):
        for block in ("0", "1", "2"):
            signal = self.report["seeds"][block]["signal"]["truth"]
            self.assertLess(signal["featurisation"]["realmatch_fourwide"], 0.520, block)
            self.assertGreater(signal["featurisation_control"]["realmatch_fourwide"],
                               signal["featurisation"]["realmatch_fourwide"], block)

    def test_the_wrong_layout_is_not_behind_the_candidate(self):
        for block in ("0", "1", "2"):
            control = self.report["seeds"][block]["claims"]["the_control_does_not_lift"]
            self.assertLess(control["featurisation_minus_control"], 0.020, block)
            self.assertFalse(control["clears"], block)

    def test_nothing_is_adopted_and_the_axis_is_closed_in_the_pages(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("## Result: EXP-193 - `input-featurisation-fails`", cards)
        self.assertIn("architecture/receptive-field axis is closed as a whole", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("no input featurisation of this family holds both", direction.lower())
        self.assertIn("the receptive-field axis is closed, and the reason is one parameter", direction)
        self.assertIn("**The axis is closed as a whole.**", direction)


if __name__ == "__main__":
    unittest.main()
