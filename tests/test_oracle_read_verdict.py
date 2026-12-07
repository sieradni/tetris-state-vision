"""EXP-151's verdict: the read's capacity is not the term, and the feature is not short at the bound.

A declared three-width nonlinear read of the same frozen `64` features, fitted on `fourwide`'s own held-out labels
and scored out-of-fold, reaches `0.954907`/`0.953799`/`0.954115` against EXP-145's `0.955133` bound: below it by at
most `0.001334`, far above the card's `0.935133` lower edge, and never above the 5-fold linear read's `0.957051`.
The pre-registered rule therefore lands in its declared band (`read-family-short`): extra capacity buys less than the
programme's `0.020` floor and is not the missing term, and since an in-domain linear read already reaches the bound,
the features are not short either. What separates `0.494`-class from `0.955`-class on the same features is where the
map is fitted. This file pins that outcome, the protocol-identity gates, and the card's no-deployability text.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp151-oracle-read.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
BUGS = ROOT / "docs" / "BUG_LOG.md"
BOUND = 0.9551330798479089
LOWER = 0.9351330798479089
FOURWIDE = "realmatch_fourwide"
CONTROLS = ("realmatch_fourtris", "realmatch_blueprint")


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-151 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_card_fixes_the_rule_the_family_and_the_no_shipping_text(self):
        cards = CARDS.read_text(encoding="utf-8")
        card = cards[cards.index("### EXP-151 - card"):]
        card = card[:card.index("\n### EXP-")]
        for token in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:",
                      "`0.9551330798479089`", "`0.9351330798479089`", "read-capacity-is-the-limit",
                      "feature-is-the-limit", "read-family-underpowered", "read-family-short",
                      "out-of-fold", "in-sample", "ships nothing", "{64, 256, 512}", "i % 5"):
            self.assertIn(token, card, token)

    def test_the_declared_read_family_is_the_one_that_ran(self):
        report = load()
        family = report["bar"]["read_family"]
        self.assertEqual(family["widths"], [64, 256, 512])
        self.assertEqual(report["population"]["reads"], ["linear_lobo", "mlp64", "mlp256", "mlp512"])
        self.assertEqual(report["population"]["folds"], 5)
        self.assertEqual(report["bar"]["cross_fitting"].split("`FOLDS = ")[1][0], "5")
        self.assertFalse(report["deployable"])


class GateTests(unittest.TestCase):
    def test_every_gate_is_true_in_every_seed(self):
        report = load()
        self.assertFalse(report["void"])
        for block, entry in report["seeds"].items():
            for name, value in entry["gates"].items():
                self.assertTrue(value, (block, name))
            self.assertIn("mixed_client_median", entry["totals"]["truth"], block)

    def test_the_linear_oracle_reproduces_exp145_at_both_frames(self):
        report = load()
        prior = report["bar"]["prior"]["exp145_linear_lobo"]
        for block in ("0", "1", "2"):
            for frame in ("truth", "own"):
                for name in (FOURWIDE,)+CONTROLS:
                    self.assertAlmostEqual(report["seeds"][block]["reads"][frame][name]["linear_lobo"]["pooled"],
                                           prior[frame][name][block], 6, (block, frame, name))
            self.assertAlmostEqual(report["seeds"][block]["reads"]["truth"][FOURWIDE]["linear_lobo"]["board_median"],
                                   report["bar"]["prior"]["exp145_linear_lobo_median"]["truth"][FOURWIDE], 6)

    def test_the_protocol_gap_is_reported_for_every_client(self):
        report = load()
        self.assertEqual(set(report["protocol_gap"]), {FOURWIDE, *CONTROLS})
        self.assertLessEqual(abs(report["protocol_gap"][FOURWIDE]["gap"]), 0.020)


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_rule_lands_in_its_band_and_nothing_is_claimed(self):
        self.assertEqual(self.report["verdicts"],
                         {"nonlinear_reaches_bound": "refused",
                          "nonlinear_exceeds_linear": "refused",
                          "controls_hold": "met"})
        self.assertEqual(self.report["attribution"], "read-family-short")
        for block in ("0", "1", "2"):
            claims = self.report["seeds"][block]["claims"]
            self.assertFalse(claims["nonlinear_reaches_bound"]["clears"], block)
            self.assertFalse(claims["nonlinear_exceeds_linear"]["clears"], block)
            self.assertTrue(claims["controls_hold"]["clears"], block)

    def test_the_out_of_fold_figure_decides_and_sits_inside_the_declared_band(self):
        for block, expected in (("0", 0.9549071618037135), ("1", 0.953799159984727),
                                ("2", 0.9541145240803943)):
            best = self.report["seeds"][block]["best"][FOURWIDE]
            self.assertEqual(best["read"], "mlp512", block)
            self.assertAlmostEqual(best["out_of_fold"], expected, 12, block)
            self.assertLess(best["out_of_fold"], BOUND, block)
            self.assertGreater(best["out_of_fold"], LOWER, block)
            self.assertGreater(best["in_sample"], best["out_of_fold"], block)

    def test_the_controls_are_not_a_weaker_read(self):
        for block in ("0", "1", "2"):
            for name in CONTROLS:
                entry = self.report["seeds"][block]["best"][name]
                self.assertGreaterEqual(entry["out_of_fold"], entry["linear5"] - 0.020, (block, name))
                self.assertGreater(entry["out_of_fold"], 0.97, (block, name))

    def test_no_shipped_read_moved(self):
        report = load()
        self.assertFalse(report["deployable"])
        self.assertIn("cannot appear in any inference path", report["bar"]["no_deployable_read"])
        for block in ("0", "1", "2"):
            totals = report["seeds"][block]["totals"]
            self.assertAlmostEqual(totals["own"]["base"], 0.4556379977009091, 12, block)
            self.assertAlmostEqual(totals["truth"]["base"], 0.5224876680530032, 12, block)

    def test_the_record_names_the_result_the_defect_and_the_successor(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-151 - result", cards)
        self.assertIn("Amended by EXP-151, 2026-12-06", cards)
        self.assertIn("read-family-short", cards)
        self.assertIn("EXP-152", cards)
        bugs = BUGS.read_text(encoding="utf-8")
        self.assertIn("V-374", bugs)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("fourwide`'s gap is the fit population", state)
        self.assertIn("EXP-152", state)
        self.assertIn("runs/suite-checkpoint-r37-job.json", state)
        self.assertIn("runs/suite-checkpoint-r34-job.json", state)


if __name__ == "__main__":
    unittest.main()
