"""EXP-199's verdict, pinned: one intercept is not one calibration, and the kill does not fire.

The card fits `256` structure-conditioned slopes (`[1[band=k] * x for k in 0..3]`) under one intercept. The read is
`0.491723`/`0.490300`/`0.493835` against the banked `0.540030`/`0.534399`/`0.532207`, while the same-size permuted control
reads `0.532957`/`0.535732`/`0.520343`. The card declared that no band's call rate would move more than `0.10`; band `0` moves
from `0.017949` to `0.228991`, a drift of `0.211042`, so the account is falsified. `fourwide` pays `0.067362`-`0.064393` and
its granted-frame AUROC reads `0.502332`/`0.532742`/`0.473886`, above `0.520` in seed 1, so the kill does not fire and the
capacity ground stays open. `src/` takes nothing; DIRECTION addendum one hundred and twenty-five records it.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp199-shared-intercepts.json"
PRIOR_193 = ROOT / "docs" / "exp193-input-contrast.json"
PRIOR_194 = ROOT / "docs" / "exp194-appearance-fit.json"
PRIOR_198 = ROOT / "docs" / "exp198-banded-read.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"

BANKED = {"0": 0.540030, "1": 0.534399, "2": 0.532207}
CANDIDATE = {"0": 0.491723, "1": 0.490300, "2": 0.493835}
CONTROL = {"0": 0.532957, "1": 0.535732, "2": 0.520343}
GAP = {"0": -0.041234, "1": -0.045433, "2": -0.026509}
FOURWIDE = {"0": -0.067362, "1": -0.064393, "2": -0.064524}
AUROC = {"0": 0.502332, "1": 0.532742, "2": 0.473886}
DRIFT = {"0": 0.211042, "1": 0.212818, "2": 0.192072}
BAR = 0.560030


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-199 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_mechanism_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("one shared calibration", bar["mechanism"])
        self.assertIn("`[1[band=k] * x for k in 0..3]`", bar["mechanism"])
        self.assertIn("random permutation of the fit rows", bar["control"])
        self.assertIn("cannot win by averaging", bar["control"])
        self.assertEqual(bar["shape"]["feature_width"], 64)
        self.assertEqual(bar["shape"]["design_width"], 256)
        self.assertEqual(bar["shape"]["intercepts"], 1)
        self.assertEqual(bar["shape"]["parameters_added"], 0)
        self.assertEqual(bar["shape"]["training"], "none")
        self.assertEqual(bar["shape"]["checkpoint"], "unchanged")
        self.assertAlmostEqual(bar["drift_tolerance"], 0.10, 9)
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)

    def test_the_account_and_its_tolerance_are_declared_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("call rate", bar["account"])
        self.assertIn("`0.10`", bar["account"])
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("no band's call rate", card)
        self.assertIn("`the_calibration_holds`", card)

    def test_the_solver_constants_are_the_published_ones(self):
        shape = load()["bar"]["shape"]
        self.assertAlmostEqual(shape["lambda"], 1e-3, 9)
        self.assertEqual(shape["iterations"], 25)
        self.assertAlmostEqual(shape["tolerance"], 1e-9, 12)

    def test_the_script_imports_the_solver_instead_of_typing_it(self):
        source = (ROOT / "scripts" / "exp199_shared_intercept.py").read_text(encoding="utf-8")
        self.assertIn("from exp139_surface_distillation import ITERATIONS, LAMBDA, TOLERANCE, fit_logistic", source)
        self.assertNotIn("LAMBDA = ", source)
        self.assertNotIn("ITERATIONS = ", source)

    def test_the_admission_rule_is_per_client(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("no held-out client's own median is more than `0.020` below its banked median", card)
        for block in ("0", "1", "2"):
            claim = load()["seeds"][block]["claims"]["the_shared_intercept_read_beats_the_banked_read"]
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
            self.assertAlmostEqual(own["sib"], CANDIDATE[block], 6)
            self.assertAlmostEqual(own["sib_control"], CONTROL[block], 6)

    def test_the_permuted_control_beats_the_structured_arm(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]["the_control_does_not_lift"]
            self.assertAlmostEqual(claim["sib_minus_control"], GAP[block], 6)
            self.assertLess(claim["sib_minus_control"], 0.0)
            self.assertFalse(claim["clears"])
        self.assertIn("refused, and inverted", CARDS.read_text(encoding="utf-8"))

    def test_the_calibration_account_is_falsified(self):
        report = load()
        for block in ("0", "1", "2"):
            calibration = report["seeds"][block]["calibration"]
            self.assertFalse(calibration["every_band_within_tolerance"])
            self.assertFalse(calibration["clears"])
            self.assertAlmostEqual(calibration["largest"], DRIFT[block], 6)
            self.assertGreater(calibration["largest"], 0.10)
            self.assertTrue(calibration["sparse_bands_gain"])
        self.assertAlmostEqual(report["seeds"]["0"]["bands"]["own"]["base"]["call_rate"]["0"], 0.017949, 6)
        self.assertAlmostEqual(report["seeds"]["0"]["bands"]["own"]["sib"]["call_rate"]["0"], 0.228991, 6)
        self.assertEqual(report["verdicts"]["the_calibration_holds"], "refused")

    def test_fourwide_pays_beyond_the_bound_and_the_kill_does_not_fire(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]["the_shared_intercept_read_beats_the_banked_read"]
            self.assertAlmostEqual(claim["client_median_change_vs_banked"]["realmatch_fourwide"], FOURWIDE[block], 6)
            self.assertLess(claim["client_median_change_vs_banked"]["realmatch_fourwide"], -0.020)
            self.assertFalse(claim["clears"])
            self.assertAlmostEqual(report["seeds"][block]["signal"]["truth"]["sib"]["realmatch_fourwide"],
                                   AUROC[block], 6)
        self.assertGreater(report["seeds"]["1"]["signal"]["truth"]["sib"]["realmatch_fourwide"], 0.520)
        self.assertIn("the kill does not fire", CARDS.read_text(encoding="utf-8"))


class VerdictTests(unittest.TestCase):
    def test_the_verdict_is_the_one_the_numbers_support(self):
        report = load()
        self.assertEqual(report["attribution"], "capacity-fails")
        for name in ("the_shared_intercept_read_beats_the_banked_read", "the_control_does_not_lift",
                     "the_calibration_holds"):
            self.assertEqual(report["verdicts"][name], "refused")
        self.assertFalse(report["aggregation"]["the_shared_intercept_read_beats_the_banked_read"]["met"])

    def test_the_pages_agree_to_six_decimals(self):
        card = CARDS.read_text(encoding="utf-8")
        direction = DIRECTION.read_text(encoding="utf-8")
        state = STATE.read_text(encoding="utf-8")
        readme = README.read_text(encoding="utf-8")
        goals = GOALS.read_text(encoding="utf-8")
        for text in (card, direction, state, readme, goals):
            for value in ("0.491723", "0.490300", "0.493835"):
                self.assertIn(value, text)
            for value in ("0.532957", "0.535732", "0.520343"):
                self.assertIn(value, text)
        self.assertIn("0.067362", direction)
        self.assertIn("0.211042", direction)

    def test_the_ground_stays_open_and_the_addendum_records_it(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and twenty-five", direction)
        self.assertIn("The kill does not fire", direction)
        self.assertIn("eighty-one", STATE.read_text(encoding="utf-8"))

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
        banded = json.loads(PRIOR_198.read_text(encoding="utf-8"))
        self.assertEqual(banded["attribution"], "capacity-fails")
        for block in ("0", "1", "2"):
            own = banded["seeds"][block]["totals"]["own"]
            self.assertAlmostEqual(own["banded"], {"0": 0.501685, "1": 0.493460, "2": 0.500684}[block], 6)


if __name__ == "__main__":
    unittest.main()
