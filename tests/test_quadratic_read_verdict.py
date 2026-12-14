"""EXP-197's verdict, pinned: a declared quadratic read buys one client and charges two, and the kill does not fire.

The card keeps the `64` frozen features and appends the `120` pairwise products of the `16` highest-variance features, so the
read's design is `184`-dimensional. It reads `0.529275`/`0.540923`/`0.542948` against the banked
`0.540030`/`0.534399`/`0.532207` - at most `+0.010741`, `0.017082` short of the `0.560030` bar - while `fourtris` loses
`0.024693`-`0.031194` and `blueprint` `0.020626`-`0.028487` of their own medians, both beyond the `0.020` bound. The
size-matched scrambled-pair control (`0.514076`/`0.504226`/`0.546127`) is not reliably behind it, so the gain is not the
structure. `fourwide`'s granted-frame AUROC holds `0.5304`-`0.5441`, so the kill does not fire and the capacity ground stays
open. `src/` takes nothing and DIRECTION addendum one hundred and twenty-three records it.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp197-quadratic-read.json"
PRIOR_193 = ROOT / "docs" / "exp193-input-contrast.json"
PRIOR_194 = ROOT / "docs" / "exp194-appearance-fit.json"
PRIOR_196 = ROOT / "docs" / "exp196-board-population.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"

BANKED = {"0": 0.540030, "1": 0.534399, "2": 0.532207}
CANDIDATE = {"0": 0.529275, "1": 0.540923, "2": 0.542948}
CONTROL = {"0": 0.514076, "1": 0.504226, "2": 0.546127}
FOURWIDE_AUROC = {"0": 0.5426, "1": 0.5441, "2": 0.5304}
BAR = 0.560030


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-197 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_mechanism_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("`120` pairwise products", bar["mechanism"])
        self.assertIn("`184`-dimensional", bar["mechanism"])
        self.assertIn("randomly paired", bar["control"])
        self.assertEqual(bar["shape"]["feature_width"], 64)
        self.assertEqual(bar["shape"]["design_width"], 184)
        self.assertEqual(bar["shape"]["interaction_terms"], 120)
        self.assertEqual(bar["shape"]["top_features"], 16)
        self.assertEqual(bar["shape"]["parameters_added"], 0)
        self.assertEqual(bar["shape"]["training"], "none")
        self.assertEqual(bar["shape"]["checkpoint"], "unchanged")
        self.assertEqual(bar["shape"]["inference_image"], "unchanged")
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)

    def test_the_solver_constants_are_the_published_ones(self):
        shape = load()["bar"]["shape"]
        self.assertAlmostEqual(shape["lambda"], 1e-3, 9)
        self.assertEqual(shape["iterations"], 25)
        self.assertAlmostEqual(shape["tolerance"], 1e-9, 12)

    def test_the_script_imports_the_solver_instead_of_typing_it(self):
        source = (ROOT / "scripts" / "exp197_quadratic_read.py").read_text(encoding="utf-8")
        self.assertIn("from exp139_surface_distillation import ITERATIONS, LAMBDA, TOLERANCE, fit_logistic", source)
        self.assertNotIn("LAMBDA = ", source)
        self.assertNotIn("ITERATIONS = ", source)

    def test_the_admission_rule_is_per_client(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("no held-out client's own median is more than `0.020` below its banked median", card)
        for block in ("0", "1", "2"):
            claim = load()["seeds"][block]["claims"]["the_quadratic_read_beats_the_banked_read"]
            self.assertIn("no_client_harmed", claim)
            self.assertEqual(sorted(claim["client_median_change_vs_banked"]),
                             ["realmatch_blueprint", "realmatch_fourtris", "realmatch_fourwide"])


class MeasurementTests(unittest.TestCase):
    def test_the_three_seed_table_matches_the_report(self):
        report = load()
        self.assertFalse(report["void"])
        self.assertEqual(sorted(report["seeds"]), ["0", "1", "2"])
        self.assertEqual(len(report["merged_from"]), 3)
        for block in ("0", "1", "2"):
            seed = report["seeds"][block]
            self.assertTrue(all(seed["gates"].values()), seed["gates"])
            own = seed["totals"]["own"]
            self.assertAlmostEqual(own["base"], 0.455638, 6)
            self.assertAlmostEqual(own["truth"], BANKED[block], 6)
            self.assertAlmostEqual(own["quadratic"], CANDIDATE[block], 6)
            self.assertAlmostEqual(own["quadratic_control"], CONTROL[block], 6)
            self.assertAlmostEqual(own["base_board_median"], 0.398020, 6)

    def test_the_candidate_misses_the_bar_and_the_control_is_not_behind_it(self):
        report = load()
        for block in ("0", "1", "2"):
            own = report["seeds"][block]["totals"]["own"]
            self.assertLess(own["quadratic"], BAR)
            gap = own["quadratic"]-own["quadratic_control"]
            self.assertAlmostEqual(gap, report["seeds"][block]["claims"]["the_control_does_not_lift"]
                                   ["quadratic_minus_control"], 9)
        self.assertLess(report["seeds"]["0"]["totals"]["own"]["quadratic"], BANKED["0"])
        self.assertGreater(report["seeds"]["2"]["totals"]["own"]["quadratic_control"],
                           report["seeds"]["2"]["totals"]["own"]["quadratic"])

    def test_both_solved_clients_pay_beyond_the_bound(self):
        report = load()
        for block in ("0", "1", "2"):
            change = report["seeds"][block]["claims"]["the_quadratic_read_beats_the_banked_read"][
                "client_median_change_vs_banked"]
            self.assertLess(change["realmatch_fourtris"], -0.020)
            self.assertLess(change["realmatch_blueprint"], -0.020)
            self.assertFalse(report["seeds"][block]["claims"]["the_quadratic_read_beats_the_banked_read"]["clears"])

    def test_the_direction_holds_above_chance_so_the_kill_does_not_fire(self):
        report = load()
        for block in ("0", "1", "2"):
            signal = report["seeds"][block]["signal"]["truth"]
            self.assertAlmostEqual(signal["quadratic"]["realmatch_fourwide"], FOURWIDE_AUROC[block], 4)
            self.assertGreater(signal["quadratic"]["realmatch_fourwide"], 0.520)
            self.assertLess(signal["quadratic"]["realmatch_fourwide"],
                            signal["base"]["realmatch_fourwide"])
        self.assertIn("the kill does not fire", CARDS.read_text(encoding="utf-8"))


class VerdictTests(unittest.TestCase):
    def test_the_verdict_is_the_one_the_numbers_support(self):
        report = load()
        self.assertEqual(report["attribution"], "capacity-fails")
        self.assertEqual(report["verdicts"]["the_quadratic_read_beats_the_banked_read"], "refused")
        self.assertEqual(report["verdicts"]["the_control_does_not_lift"], "refused")
        self.assertFalse(report["aggregation"]["the_quadratic_read_beats_the_banked_read"]["met"])
        self.assertFalse(report["aggregation"]["the_control_does_not_lift"]["met"])

    def test_the_pages_agree_to_six_decimals(self):
        card = CARDS.read_text(encoding="utf-8")
        direction = DIRECTION.read_text(encoding="utf-8")
        state = STATE.read_text(encoding="utf-8")
        readme = README.read_text(encoding="utf-8")
        goals = GOALS.read_text(encoding="utf-8")
        for text in (card, direction, state, readme, goals):
            for value in ("0.529275", "0.540923", "0.542948"):
                self.assertIn(value, text)
        for text in (card, direction):
            for value in ("0.514076", "0.504226", "0.546127"):
                self.assertIn(value, text)
        self.assertIn("0.5304", direction)
        self.assertIn("0.5441", direction)

    def test_the_ground_stays_open_and_the_addendum_records_it(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and twenty-three", direction)
        self.assertIn("The kill does not fire", direction)
        self.assertIn("seventy-nine", STATE.read_text(encoding="utf-8"))

    def test_the_closed_experiments_are_untouched(self):
        prior = json.loads(PRIOR_193.read_text(encoding="utf-8"))
        self.assertEqual(prior["attribution"], "input-featurisation-fails")
        for block in ("0", "1", "2"):
            own = prior["seeds"][block]["totals"]["own"]
            self.assertAlmostEqual(own["featurisation"], {"0": 0.565487, "1": 0.561734, "2": 0.570539}[block], 6)
        later = json.loads(PRIOR_194.read_text(encoding="utf-8"))
        self.assertEqual(later["attribution"], "appearance-fit-fails")
        for block in ("0", "1", "2"):
            own = later["seeds"][block]["totals"]["own"]
            self.assertAlmostEqual(own["jitter"], {"0": 0.547846, "1": 0.537023, "2": 0.537753}[block], 6)
        closed = json.loads(PRIOR_196.read_text(encoding="utf-8"))
        self.assertEqual(closed["attribution"], "board-population-fails")
        for block in ("0", "1", "2"):
            own = closed["seeds"][block]["totals"]["own"]
            self.assertAlmostEqual(own["holes"], {"0": 0.526283, "1": 0.525620, "2": 0.526734}[block], 6)


if __name__ == "__main__":
    unittest.main()
