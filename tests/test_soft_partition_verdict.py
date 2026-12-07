"""EXP-150's verdict: the remaining `fourwide` gap is not the partition.

The soft-EM partition weights every cell by its posterior instead of assigning it to one component, and its
discriminant is the responsibility-weighted form of EXP-146's two-centroid rule - so at hard responsibilities it
is exactly that arm. Measured on the standing held-out boards it rotates `fourwide`'s direction by `39%` of its
norm and moves its exact read from `0.493983`-class to `0.499601` pooled and `0.527906` at the board median: real
but `0.005618` where the card's bar is `0.020`, so the lift claim is refused. The specialised clients and the
selector's commitments are unchanged, so the cost claim and the selector claim are met. This file pins the
refusal so a later arm cannot claim the partition explained the gap.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp150-soft-partition.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
BUGS = ROOT / "docs" / "BUG_LOG.md"


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-150 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_every_soft_em_hyperparameter_is_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertEqual(bar["em"]["components"], 2)
        self.assertEqual(bar["em"]["iterations"], 25)
        self.assertAlmostEqual(bar["em"]["tolerance"], 1e-9, 15)
        self.assertAlmostEqual(bar["em"]["variance_floor"], 1e-3, 15)
        self.assertIn("responsibility-weighted centroids", bar["em"]["discriminant"])
        self.assertIn("fit class means", bar["em"]["initialisation"])
        self.assertIn("the shipped frame", bar["ships_at"])
        self.assertAlmostEqual(bar["climb_bar"]["pooled"]["0"], 0.49398303412901956 + 0.020, 12)
        self.assertAlmostEqual(bar["climb_bar"]["board_median"], 0.5195658914728682 + 0.020, 12)
        self.assertIn("all three seeds", bar["aggregation"])

    def test_the_card_states_the_hypothesis_pair_and_the_probes(self):
        cards = CARDS.read_text(encoding="utf-8")
        card = cards[cards.index("### EXP-150 - card"):]
        for token in ("H1:", "H2:", "soft_agreement", "direction shift", "occupied mass",
                      "**Shipping frame.**", "**Population:**", "**Admission:**", "**Kill: 1**",
                      "**Cost:**", "**Disk:**"):
            self.assertIn(token, card, token)


class GateTests(unittest.TestCase):
    def test_every_seed_reproduces_exp143_through_exp149(self):
        report = load()
        self.assertFalse(report["void"])
        for block, entry in report["seeds"].items():
            for name, value in entry["gates"].items():
                self.assertTrue(value, (block, name))
            self.assertTrue(entry["gates"]["incumbent_reproduces_exp149"], block)
            self.assertTrue(entry["gates"]["soft_probe_separates"], block)

    def test_the_incumbent_gate_reads_the_frame_the_record_holds(self):
        report = load()
        expected = {"realmatch_fourtris": [0.761781, 0.747346, 0.759276],
                    "realmatch_fourwide": [0.166067, 0.130017, 0.149630],
                    "realmatch_blueprint": [0.764353, 0.746769, 0.761068]}
        for index, block in enumerate(("0", "1", "2")):
            choices = report["seeds"][block]["choices"]["truth"]
            for name, values in expected.items():
                self.assertAlmostEqual(choices[name]["score_agreement"], values[index], 5, (block, name))


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_lift_is_refused_and_the_rest_is_met(self):
        self.assertEqual(self.report["verdicts"],
                         {"soft_lifts_fourwide": "refused", "soft_holds_clients": "met",
                          "soft_keeps_selector": "met"})
        self.assertEqual(self.report["attribution"], "partition-is-not-the-limit")
        for block in ("0", "1", "2"):
            claims = self.report["seeds"][block]["claims"]
            self.assertFalse(claims["soft_lifts_fourwide"]["clears"], block)
            self.assertTrue(claims["soft_holds_clients"]["clears"], block)
            self.assertTrue(claims["soft_keeps_selector"]["clears"], block)

    def test_the_soft_partition_moves_fourwide_by_a_fifth_of_the_bar(self):
        for block in ("0", "1", "2"):
            climb = self.report["seeds"][block]["claims"]["soft_lifts_fourwide"]
            self.assertAlmostEqual(climb["fourwide_exact_pooled"], 0.499601, 6, block)
            self.assertAlmostEqual(climb["fourwide_exact_board_median"], 0.527906, 6, block)
            lift = climb["fourwide_exact_pooled"] - climb["hard_pooled"]
            self.assertGreater(lift, 0.005, block)
            self.assertLess(lift, 0.020, block)
            self.assertLess(climb["fourwide_exact_pooled"], climb["pooled_bar"], block)
            self.assertLess(climb["fourwide_exact_board_median"], climb["board_median_bar"], block)

    def test_the_specialised_clients_and_the_selector_are_held(self):
        own = [round(self.report["seeds"][b]["totals"]["own"]["choice2"], 6) for b in ("0", "1", "2")]
        granted = [round(self.report["seeds"][b]["totals"]["truth"]["choice2"], 6) for b in ("0", "1", "2")]
        self.assertEqual(own, [0.526658, 0.523095, 0.531066])
        self.assertEqual(granted, [0.722227, 0.724101, 0.721511])
        for block in ("0", "1", "2"):
            hold = self.report["seeds"][block]["claims"]["soft_holds_clients"]
            self.assertLessEqual(hold["shipped_pooled_loss"], 0.020, block)
            self.assertTrue(hold["pooled_clears"], block)
            self.assertTrue(hold["clients_clear"], block)
            self.assertTrue(hold["cost_clears"], block)

    def test_the_commitments_are_the_incumbent_commitments_in_every_seed(self):
        for block in ("0", "1", "2"):
            selector = self.report["seeds"][block]["claims"]["soft_keeps_selector"]
            for ledger in (selector["commitments"], selector["incumbent_commitments"]):
                for frame, entry in ledger.items():
                    for name, value in entry.items():
                        self.assertIn(value, ("soft", "cluster"), (block, frame, name, value))
            for frame in ("own", "truth"):
                for name in ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint"):
                    self.assertEqual(selector["incumbent_commitments"][frame][name],
                                     selector["commitments"][frame][name], (block, frame, name))
            self.assertTrue(selector["commitments_unchanged"], block)
            self.assertEqual(selector["commitments"]["truth"]["realmatch_fourwide"], "cluster", block)
            for name in ("realmatch_fourtris", "realmatch_blueprint"):
                self.assertEqual(selector["commitments"]["truth"][name], "soft", (block, name))
            self.assertEqual(selector["commitments"]["own"]["realmatch_fourwide"], "soft", block)

    def test_the_em_converges_and_does_not_collapse(self):
        for block in ("0", "1", "2"):
            em = self.report["seeds"][block]["em"]["truth"]
            for name, entry in em.items():
                self.assertLessEqual(entry["iterations"], 25, (block, name))
                self.assertGreater(entry["occupied_mass"], 0.05, (block, name))
                self.assertLess(entry["occupied_mass"], 0.95, (block, name))
                self.assertLess(entry["soft_agreement"], 0.5 if name == "realmatch_fourwide" else 1.0,
                                (block, name))

    def test_the_record_names_the_result_and_the_defect(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("### EXP-150 - result", cards)
        self.assertIn("(1) Lift `fourwide`: refused in all three draws.", cards)
        self.assertIn("(2) Holds the specialised clients and the cost: met in all three draws.", cards)
        self.assertIn("(3) Keeps the selector: met in all three draws.", cards)
        self.assertIn("Amended by EXP-150, 2026-12-06", cards)
        bugs = BUGS.read_text(encoding="utf-8")
        self.assertIn("V-372", bugs)
        self.assertIn("V-373", bugs)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("is not the partition", state)
        self.assertIn("runs/suite-checkpoint-r35-job.json", state)


if __name__ == "__main__":
    unittest.main()
