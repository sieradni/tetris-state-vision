"""EXP-147's verdict, pinned so the soft rule's two halves cannot be confused.

The KL-anchored rule holds the shipped frame inside the `0.020` trade and keeps the specialised clients that
EXP-146's hard rule flattened, while reading `fourwide` at `0.002099`-class with its AUROC still inverted - so
the direction-repairing and the calibration-preserving properties are measured on separate arms, and the card's
own `soft-flattens-like-hard` label is recorded as descriptively wrong (V-368).
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp147-soft-adaptation.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
BUGS = ROOT / "docs" / "BUG_LOG.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-147 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_rule_and_its_parameters_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("the shipped frame", bar["ships_at"])
        self.assertIn("soft self-training", bar["rule"])
        self.assertIn("0.5", bar["rule"])
        self.assertIn("0.10*||w-w_source||^2", bar["rule"])
        self.assertEqual(bar["soft_parameters"],
                         {"rounds": 5, "temperature": 0.5, "ridge": 1e-3, "anchor": 0.10,
                          "iterations": 25, "tolerance": 1e-9})
        self.assertAlmostEqual(bar["hold_bar"]["pooled"]["0"], 0.5400303927057506 - 0.020, 12)
        self.assertAlmostEqual(bar["climb_bar"]["pooled"]["0"], 0.49398303412901956 + 0.020, 12)
        self.assertAlmostEqual(bar["climb_bar"]["board_median"], 0.5195658914728682 + 0.020, 12)
        self.assertIn("all three seeds", bar["aggregation"])


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_exp143_through_exp146(self):
        report = load()
        self.assertFalse(report["void"])
        for block, entry in report["seeds"].items():
            for name, value in entry["gates"].items():
                self.assertTrue(value, (block, name))
            self.assertTrue(entry["gates"]["hard_rule_reproduces_exp146"], block)


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_both_mechanism_claims_are_refused_in_all_three_draws(self):
        self.assertEqual(self.report["verdicts"]["soft_holds_clients"], "refused")
        self.assertEqual(self.report["verdicts"]["soft_recovers_and_climbs"], "refused")
        for name in ("soft_holds_clients", "soft_recovers_and_climbs"):
            self.assertEqual(self.report["aggregation"][name]["per_seed"],
                             {"0": False, "1": False, "2": False}, name)
        self.assertEqual(self.report["attribution"], "soft-flattens-like-hard")

    def test_the_cost_claim_is_met_inside_the_trade(self):
        self.assertEqual(self.report["verdicts"]["ship_cost_held"], "met")
        self.assertEqual(self.report["aggregation"]["ship_cost_held"]["per_seed"],
                         {"0": True, "1": True, "2": True})
        losses = [round(self.report["seeds"][b]["claims"]["ship_cost_held"]["shipped_pooled_loss"], 6)
                  for b in ("0", "1", "2")]
        self.assertEqual(losses, [0.013372, 0.011304, 0.001141])
        for value in losses:
            self.assertLessEqual(value, 0.020)

    def test_the_specialised_clients_are_held_above_the_hard_rule(self):
        pooled = [round(self.report["seeds"][b]["totals"]["own"]["soft"], 6) for b in ("0", "1", "2")]
        self.assertEqual(pooled, [0.526658, 0.523095, 0.531066])
        for block in ("0", "1", "2"):
            entry = self.report["seeds"][block]["claims"]["soft_holds_clients"]
            self.assertTrue(entry["pooled_clears"], block)
            self.assertGreater(entry["client_medians"]["realmatch_fourtris"], 0.62, block)
            self.assertGreater(entry["client_medians"]["realmatch_blueprint"], 0.64, block)
            # the client components are what the claim is refused on
            self.assertFalse(entry["clients_clear"], block)

    def test_fourwide_is_not_reoriented(self):
        for block in ("0", "1", "2"):
            climb = self.report["seeds"][block]["claims"]["soft_recovers_and_climbs"]
            self.assertLess(climb["fourwide_exact_pooled"], 0.01, block)
            self.assertEqual(climb["fourwide_exact_board_median"], 0.0, block)
            auroc = self.report["seeds"][block]["signal"]["truth"]["soft"]["auroc"]["realmatch_fourwide"]
            self.assertLess(auroc, 0.25, block)
        values = [round(self.report["seeds"][b]["claims"]["soft_recovers_and_climbs"]["fourwide_exact_pooled"], 6)
                  for b in ("0", "1", "2")]
        self.assertEqual(values, [0.002099, 0.001105, 0.001088])

    def test_the_exact_frame_pooled_figure_is_the_best_in_the_line(self):
        values = [round(self.report["seeds"][b]["totals"]["truth"]["soft"], 6) for b in ("0", "1", "2")]
        self.assertEqual(values, [0.561123, 0.573448, 0.567714])
        for block in ("0", "1", "2"):
            entry = self.report["seeds"][block]["totals"]["truth"]
            self.assertGreater(entry["soft"], entry["mixed"], block)
            self.assertGreater(entry["soft"], entry["truth"], block)

    def test_the_rule_moves_little_from_its_source(self):
        for frame in ("own", "truth"):
            for name, entry in self.report["soft"][frame].items():
                self.assertLess(entry["shift"], 0.5, (frame, name))
                self.assertLess(abs(entry["bias_shift"]), 0.1, (frame, name))

    def test_the_record_names_the_split_and_the_mislabelled_case(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-147 - result", cards)
        self.assertIn("(1) Holds the specialised clients: refused in all three draws.", cards)
        self.assertIn("(2) Recovers and climbs: refused in all three draws.", cards)
        self.assertIn("(3) Deployment cost: met in all three draws.", cards)
        self.assertIn("Amended by EXP-147, 2026-12-06", cards)
        self.assertIn("V-368", cards)
        self.assertIn("V-368", BUGS.read_text(encoding="utf-8"))
        log = (ROOT / "docs" / "CHECKPOINT_LOG.md").read_text(encoding="utf-8")
        self.assertIn("the two properties sit on opposite arms", log)
        self.assertIn("runs/suite-checkpoint-r34-job.json",
                      STATE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
