"""EXP-146's verdict, pinned so the labels-free recovery and its price cannot be confused.

The orientation is recoverable from unlabelled boards alone (AUROC `0.186050`-class to `0.850461`-class,
`fourwide`'s granted-placement read `0.0` to `0.49`), and the adapted map clears the shipped-head bars while
standing `0.037`-`0.045` below the truth refit - so the recovery is banked and the cost claim is refused.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp146-unlabelled-adaptation.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-146 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_rule_and_the_bars_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("the shipped frame", bar["ships_at"])
        self.assertIn("no target label", bar["rule"])
        self.assertIn("two-means", bar["rule"])
        self.assertAlmostEqual(bar["recovery_bar"]["realmatch_fourwide"], 0.081072, 12)
        self.assertAlmostEqual(bar["auc"]["oriented_above"], 0.520, 12)
        self.assertIn("all three seeds", bar["aggregation"])
        self.assertAlmostEqual(bar["prior"]["exp145_fourwide_own_row_bound"], 0.955133, 6)


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_exp143_144_and_145(self):
        for block, entry in load()["seeds"].items():
            for name, value in entry["gates"].items():
                self.assertTrue(value, (block, name))


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_orientation_is_recoverable_without_labels(self):
        self.assertFalse(self.report["void"])
        self.assertEqual(self.report["attribution"], "recoverable-without-labels")
        self.assertEqual(self.report["verdicts"]["adaptation_recovers"], "met")
        self.assertEqual(self.report["verdicts"]["orientation_recovered"], "met")
        for name in ("adaptation_recovers", "orientation_recovered"):
            self.assertEqual(self.report["aggregation"][name]["per_seed"],
                             {"0": True, "1": True, "2": True}, name)

    def test_the_recovery_numbers_are_the_record(self):
        pooled = [self.report["seeds"][b]["claims"]["adaptation_recovers"]["fourwide_exact_pooled"]
                  for b in ("0", "1", "2")]
        self.assertEqual([round(value, 6) for value in pooled], [0.493983, 0.494081, 0.493983])
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["adaptation_recovers"]
            self.assertGreater(claim["fourwide_exact_pooled"], 0.081072, block)
            self.assertGreater(claim["fourwide_exact_board_median"], 0.081072, block)
            self.assertEqual(claim["unadapted"], 0.0, block)

    def test_the_direction_moves_from_inverted_to_ordered(self):
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["orientation_recovered"]
            self.assertLess(claim["unadapted_auroc"], 0.2, block)
            self.assertGreater(claim["fourwide_exact_adapted_auroc"], 0.8, block)
            self.assertGreater(claim["fourwide_exact_adapted_auroc"], 0.520, block)
        values = [round(self.report["seeds"][b]["claims"]["orientation_recovered"][
            "fourwide_exact_adapted_auroc"], 6) for b in ("0", "1", "2")]
        self.assertEqual(values, [0.850461, 0.850061, 0.851143])

    def test_the_cost_is_refused_on_the_trade_not_the_bars(self):
        self.assertEqual(self.report["verdicts"]["ship_cost_held"], "refused")
        self.assertEqual(self.report["aggregation"]["ship_cost_held"]["per_seed"],
                         {"0": False, "1": False, "2": False})
        for block in ("0", "1", "2"):
            claim = self.report["seeds"][block]["claims"]["ship_cost_held"]
            self.assertTrue(claim["shipped_arm_still_clears"]["clears"], block)
            self.assertGreater(claim["shipped_pooled_loss"], 0.020, block)
        losses = [round(self.report["seeds"][b]["claims"]["ship_cost_held"]["shipped_pooled_loss"], 6)
                  for b in ("0", "1", "2")]
        self.assertEqual(losses, [0.044767, 0.039102, 0.036844])

    def test_the_adapted_arm_is_the_most_seed_stable_in_the_record(self):
        spread = self.report["spread"]
        self.assertLess(spread["own_adapted_pooled"]["spread"], 0.001)
        self.assertLess(spread["truth_adapted_pooled"]["spread"], 0.001)
        self.assertGreater(spread["own_truth_pooled"]["spread"], 0.005)

    def test_the_record_banks_the_recovery_and_corrects_exp145(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-146 - result", cards)
        self.assertIn("(1) Recovery, labels-free: met in all three draws.", cards)
        self.assertIn("(3) Deployment cost: refused in all three draws.", cards)
        self.assertIn("Amended by EXP-146, 2026-12-06 - the \"labels are the only route\"", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("recoverable without labels", state)
        self.assertIn("runs/suite-checkpoint-r33-job.json", state)


if __name__ == "__main__":
    unittest.main()
