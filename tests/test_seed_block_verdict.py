"""EXP-143's verdict, pinned so the block cannot be re-read as something it did not show.

Three paired fit draws, the worst seed deciding, both frames. One claim survived and two were refused in
all three draws. These tests hold the seed definition (the fit draw alone, with the held-out boards fixed),
the aggregation rule, the per-seed numbers behind every verdict, and the spreads that let a reader see the
effect is wider than its noise.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp143-seed-block.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
sys.path.insert(0, str(ROOT / "scripts"))


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-143 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_seed_varies_the_fit_draw_alone_and_the_boards_are_fixed(self):
        bar = load()["bar"]
        self.assertEqual(tuple(bar["seeds"]), (0, 1, 2))
        self.assertIn("600000+20000*s", bar["seed_definition"])
        self.assertIn("700000+client_index*1000+index", bar["seed_definition"])
        self.assertIn("identical in every seed", bar["seed_definition"])
        self.assertIn("all three seeds", bar["aggregation"])
        self.assertIn("worst seed", bar["aggregation"])

    def test_every_threshold_is_prior_record_plus_the_floor(self):
        bar = load()["bar"]
        self.assertEqual(bar["margin"], 0.020)
        self.assertAlmostEqual(bar["own"]["base_pooled"], 0.4556379977009091, 12)
        self.assertAlmostEqual(bar["own"]["projection_pooled"], 0.5043896321070235, 12)
        self.assertAlmostEqual(bar["truth"]["base_pooled"], 0.5224876680530032, 12)
        self.assertAlmostEqual(bar["truth"]["projection_pooled"], 0.5562048133108844, 12)
        self.assertAlmostEqual(bar["own"]["base_board_median"], 0.39801980198019804, 9)
        self.assertAlmostEqual(bar["truth"]["base_board_median"], 0.577352, 6)


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_the_untouched_path(self):
        seeds = load()["seeds"]
        for block in ("0", "1", "2"):
            gates = seeds[block]["gates"]
            for name in ("base_reproduced", "base_truth_reproduced", "projection_reproduced",
                         "projection_truth_reproduced"):
                self.assertTrue(gates[name], (block, name))

    def test_seed_zero_reproduces_exp142(self):
        gates = load()["seeds"]["0"]["gates"]
        self.assertTrue(gates["seed0_truth_matches_exp142"])
        self.assertTrue(gates["seed0_structural_matches_exp142"])


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_shipped_frame_claim_is_met_in_all_three_draws(self):
        self.assertEqual(self.report["verdicts"]["shipped_frame_beats_baseline"], "met")
        aggregation = self.report["aggregation"]["shipped_frame_beats_baseline"]
        self.assertEqual(aggregation["per_seed"], {"0": True, "1": True, "2": True})
        pooled = [self.report["seeds"][block]["totals"]["own"]["truth"] for block in ("0", "1", "2")]
        self.assertEqual([round(value, 6) for value in pooled], [0.540030, 0.534399, 0.532207])

    def test_the_exact_frame_claim_is_refused_in_all_three_draws(self):
        self.assertEqual(self.report["verdicts"]["exact_frame_beats_baseline"], "refused")
        self.assertEqual(self.report["aggregation"]["exact_frame_beats_baseline"]["per_seed"],
                         {"0": False, "1": False, "2": False})
        pooled = [self.report["seeds"][block]["totals"]["truth"]["truth"] for block in ("0", "1", "2")]
        self.assertEqual([round(value, 6) for value in pooled], [0.470291, 0.455766, 0.455776])
        base = self.report["bar"]["truth"]["base_pooled"]
        for value in pooled:
            self.assertLess(value, base)

    def test_the_projection_margin_is_refused_in_all_three_draws_on_fourwide(self):
        self.assertEqual(self.report["verdicts"]["both_frames_beat_projection"], "refused")
        self.assertEqual(self.report["aggregation"]["both_frames_beat_projection"]["per_seed"],
                         {"0": False, "1": False, "2": False})
        bar = self.report["bar"]["own"]["projection_client_median"]["realmatch_fourwide"]+0.020
        for block in ("0", "1", "2"):
            median = self.report["seeds"][block]["totals"]["own"]["truth_client_median"][
                "realmatch_fourwide"]
            self.assertLess(median, bar, block)

    def test_the_effect_is_wider_than_the_seed_spread(self):
        spread = self.report["spread"]
        self.assertAlmostEqual(spread["own_truth_pooled"]["spread"], 0.007824, 5)
        effect = self.report["bar"]["own"]["base_pooled"]
        smallest = min(spread["own_truth_pooled"]["values"])
        self.assertGreater(smallest-effect, 0.070)
        self.assertLess(spread["own_truth_pooled"]["spread"], 0.010)

    def test_the_record_states_what_is_banked_and_what_is_not(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-143 - result", cards)
        self.assertIn("(a) The shipped-frame gain survives: met on all three draws.", cards)
        self.assertIn("(b) The exact-frame gain does not survive: refused in all three draws.", cards)
        self.assertIn("Amended by EXP-143, 2026-12-06 - confirmed, not overturned.", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("the truth refit banks at the shipped frame", state)
        self.assertIn("runs/suite-checkpoint-r33-job.json", state)


if __name__ == "__main__":
    unittest.main()
