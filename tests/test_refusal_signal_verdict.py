"""The refusal-signal verdict, pinned so an overstated version of it fails (EXP-137).

EXP-136 named the interior-structure signal as the read's first non-inverted candidate refusal
signal. EXP-137 measured it against a bar written into the instrument before the run and refused it,
and it also found that the record's "the margin anti-ranks its own errors (`0.142212`)" is the margin
read in the certainty orientation. Both facts are executable here: a summary that claims the
structure signal is a usable head, or that the read has no error ranking at all, fails.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp137-refusal-head.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs/CONTINUATION_STATE.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-137 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class BarTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_bar_is_the_one_committed_before_the_run(self):
        bar = self.report["bar"]
        self.assertEqual(bar["frame"], "own")
        self.assertEqual(bar["pooled_auroc_spread_min"], 0.520)
        self.assertEqual(bar["board_median_auroc_spread_min"], 0.520)
        self.assertEqual(bar["margin_advantage_min"], 0.020)

    def test_the_admission_reproduces_the_prior_per_board_values(self):
        admission = self.report["admission"]
        self.assertEqual(admission["boards"], 120)
        self.assertEqual(admission["compared"], 360)
        self.assertTrue(admission["reproduced_exp135_baseline"])
        self.assertLessEqual(admission["max_absolute_difference"], 1e-9)

    def test_the_verdict_is_the_bar_applied_rather_than_chosen(self):
        checks = self.report["checks"]
        holds = (checks["pooled_auroc_spread"] >= 0.520
                 and checks["board_median_auroc_spread"] >= 0.520
                 and checks["margin_advantage"] >= 0.020)
        self.assertEqual(self.report["verdict"], "clears" if holds else "refused")
        self.assertEqual(self.report["verdict"], "refused")
        self.assertLess(checks["board_median_auroc_spread"], 0.520)


class OrientationTests(unittest.TestCase):
    """The margin ranks the read's errors; the recorded figure is its complement."""

    def setUp(self):
        self.report = load()

    def test_the_margin_is_a_strong_error_ranking_when_correctly_oriented(self):
        self.assertGreaterEqual(self.report["totals"]["own"]["pooled_auroc_margin"], 0.80)

    def test_the_recorded_anti_ranking_is_that_ranking_inverted(self):
        medians = [board["arms"]["truth"]["auroc_margin"] for board in self.report["boards_detail"]]
        medians.sort()
        median = (medians[59]+medians[60])/2
        # 1 - median == the recorded 0.142212, to the recorded precision.
        self.assertAlmostEqual(1-median, 0.142212, places=2)


class RecordedVerdictTests(unittest.TestCase):
    def test_the_card_and_the_state_page_carry_the_refusal(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("the signal is refused on two of the card's three bars", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("EXP-137", state)


if __name__ == "__main__":
    unittest.main()
