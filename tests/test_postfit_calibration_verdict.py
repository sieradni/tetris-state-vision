"""EXP-200's verdict, pinned: a pooled calibration is one boundary, and the per-band shift is relative.

The card fits the capacity first and freezes it (`[1[band=k] * x]`, `256` columns, one fitted intercept, EXP-199's arm at
`0.491723`/`0.490300`/`0.493835`), then fits one pooled four-parameter calibration second
(`alpha*z + up*relu(z+2) + down*relu(z-2) + beta`). The calibrated read is `0.492021`/`0.492853`/`0.494026`, a lift of only
`0.000298`/`0.002554`/`0.000191`, and the identically calibrated permuted control reads `0.531950`/`0.536621`/`0.519921`. The
band gate fails: band `2` moves `0.666583` -> `0.692055` (drift `0.025473`, gate `0.020`) and the map is not monotone (third
slope `-0.272437`). `fourwide` pays `0.055056`-`0.071061` and its AUROC reads `0.499110`/`0.522466`/`0.470256`, above `0.520`
in seed 1, so the kill does not fire. `src/` takes nothing; V-416 records the void first issue and DIRECTION addendum one
hundred and twenty-six records the result.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp200-postfit-calibration.json"
PRIOR_193 = ROOT / "docs" / "exp193-input-contrast.json"
PRIOR_194 = ROOT / "docs" / "exp194-appearance-fit.json"
PRIOR_199 = ROOT / "docs" / "exp199-shared-intercepts.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUGLOG = ROOT / "docs" / "BUG_LOG.md"

BANKED = {"0": 0.540030, "1": 0.534399, "2": 0.532207}
CAPACITY = {"0": 0.491723, "1": 0.490300, "2": 0.493835}
CANDIDATE = {"0": 0.492021, "1": 0.492853, "2": 0.494026}
CONTROL = {"0": 0.531950, "1": 0.536621, "2": 0.519921}
LIFT = {"0": 0.000298, "1": 0.002554, "2": 0.000191}
GAP = {"0": -0.039930, "1": -0.043768, "2": -0.025895}
DRIFT = {"0": 0.025473, "1": 0.016646, "2": 0.013619}
FOURWIDE = {"0": -0.071061, "1": -0.065941, "2": -0.055056}
AUROC = {"0": 0.499110, "1": 0.522466, "2": 0.470256}
THIRD_SLOPE = {"0": -0.272437, "1": -0.243836, "2": -0.089011}
BAR = 0.560030


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-200 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_mechanism_is_postfit_pooled_calibration(self):
        bar = load()["bar"]
        self.assertIn("postfit-pooled-calibration", bar["mechanism"])
        self.assertIn("freezes it", bar["mechanism"])
        self.assertIn("alpha * z + beta", bar["mechanism"])
        self.assertEqual(bar["calibration"]["parameters"], 2)
        self.assertEqual(bar["calibration"]["function"], "alpha * z + beta")
        self.assertEqual(bar["calibration"]["order"], "capacity first and frozen, calibration second")
        self.assertEqual(bar["shape"]["design_width"], 256)
        self.assertEqual(bar["shape"]["capacity_intercepts"], 1)
        self.assertEqual(bar["shape"]["calibration_parameters"], 2)
        self.assertEqual(bar["shape"]["training"], "none")
        self.assertEqual(bar["shape"]["checkpoint"], "unchanged")
        self.assertAlmostEqual(bar["drift_tolerance"], 0.020, 9)
        self.assertEqual(bar["knots"], [-2.0, 2.0])
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)

    def test_the_control_carries_the_identical_calibration(self):
        bar = load()["bar"]
        self.assertIn("identical two-parameter pooled calibration", bar["control"])
        self.assertIn("199000 + block", CARDS.read_text(encoding="utf-8"))
        for block in ("0", "1", "2"):
            seed = load()["seeds"][block]
            self.assertIn("calibrated_control", seed["totals"]["own"])
            self.assertEqual(len(seed["calibration"]["control_parameters"]), 4)

    def test_the_band_gate_is_pre_registered(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("`the_calibration_holds`", card)
        self.assertIn("every band's call rate moves at most `0.020`", card)
        self.assertIn("the map is monotone", card)

    def test_the_solver_constants_are_the_published_ones(self):
        shape = load()["bar"]["shape"]
        self.assertAlmostEqual(shape["lambda"], 1e-3, 9)
        self.assertEqual(shape["iterations"], 25)
        self.assertAlmostEqual(shape["tolerance"], 1e-9, 12)

    def test_the_script_imports_the_solver_instead_of_typing_it(self):
        source = (ROOT / "scripts" / "exp200_postfit_calibration.py").read_text(encoding="utf-8")
        self.assertIn("from exp139_surface_distillation import ITERATIONS, LAMBDA, TOLERANCE, fit_logistic", source)
        self.assertNotIn("LAMBDA = ", source)
        self.assertNotIn("ITERATIONS = ", source)

    def test_the_admission_rule_is_per_client(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("no held-out client's own median is more than `0.020` below its banked median", card)
        for block in ("0", "1", "2"):
            claim = load()["seeds"][block]["claims"]["the_calibrated_read_beats_the_banked_read"]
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
            self.assertAlmostEqual(own["capacity"], CAPACITY[block], 6)
            self.assertAlmostEqual(own["calibrated"], CANDIDATE[block], 6)
            self.assertAlmostEqual(own["calibrated_control"], CONTROL[block], 6)
            self.assertAlmostEqual(own["calibrated"]-own["capacity"], LIFT[block], 6)

    def test_the_capacity_arm_is_exp199_s_and_is_not_retuned(self):
        report = load()
        prior = json.loads(PRIOR_199.read_text(encoding="utf-8"))
        for block in ("0", "1", "2"):
            self.assertTrue(report["seeds"][block]["gates"]["capacity_arm_reproduces_exp199"])
            self.assertAlmostEqual(report["seeds"][block]["totals"]["own"]["capacity"],
                                   prior["seeds"][block]["totals"]["own"]["sib"], 6)
            self.assertAlmostEqual(report["seeds"][block]["totals"]["own"]["capacity_control"],
                                   prior["seeds"][block]["totals"]["own"]["sib_control"], 6)

    def test_the_calibrated_control_still_wins(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]["the_control_does_not_lift"]
            self.assertAlmostEqual(claim["calibrated_minus_control"], GAP[block], 6)
            self.assertLess(claim["calibrated_minus_control"], 0.0)
            self.assertFalse(claim["clears"])

    def test_the_band_gate_fails_and_the_map_is_not_monotone(self):
        report = load()
        for block in ("0", "1", "2"):
            calibration = report["seeds"][block]["calibration"]
            self.assertAlmostEqual(calibration["largest"], DRIFT[block], 6)
            self.assertFalse(calibration["clears"])
            self.assertFalse(calibration["slopes"]["monotone"])
            self.assertAlmostEqual(calibration["slopes"]["intervals"][2], THIRD_SLOPE[block], 6)
            self.assertTrue(calibration["pooled_drift_within_tolerance"])
            self.assertTrue(calibration["sparse_bands_gain"])
        self.assertGreater(report["seeds"]["0"]["calibration"]["largest"], 0.020)
        self.assertEqual(report["verdicts"]["the_calibration_holds"], "refused")
        self.assertIn("answered from the table: no", CARDS.read_text(encoding="utf-8"))

    def test_fourwide_pays_and_the_kill_does_not_fire(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]["the_calibrated_read_beats_the_banked_read"]
            self.assertAlmostEqual(claim["client_median_change_vs_banked"]["realmatch_fourwide"], FOURWIDE[block], 6)
            self.assertLess(claim["client_median_change_vs_banked"]["realmatch_fourwide"], -0.020)
            self.assertFalse(claim["clears"])
            self.assertAlmostEqual(report["seeds"][block]["signal"]["truth"]["calibrated"]["realmatch_fourwide"],
                                   AUROC[block], 6)
        self.assertGreater(report["seeds"]["1"]["signal"]["truth"]["calibrated"]["realmatch_fourwide"], 0.520)
        self.assertIn("the kill does not fire", CARDS.read_text(encoding="utf-8"))


class VerdictTests(unittest.TestCase):
    def test_the_verdict_is_the_one_the_numbers_support(self):
        report = load()
        self.assertEqual(report["attribution"], "calibration-fails")
        for name in ("the_calibrated_read_beats_the_banked_read", "the_control_does_not_lift",
                     "the_calibration_holds"):
            self.assertEqual(report["verdicts"][name], "refused")
        self.assertFalse(report["aggregation"]["the_calibrated_read_beats_the_banked_read"]["met"])

    def test_the_pages_agree_to_six_decimals(self):
        card = CARDS.read_text(encoding="utf-8")
        direction = DIRECTION.read_text(encoding="utf-8")
        state = STATE.read_text(encoding="utf-8")
        readme = README.read_text(encoding="utf-8")
        goals = GOALS.read_text(encoding="utf-8")
        for text in (card, direction, state, readme, goals):
            for value in ("0.492021", "0.492853", "0.494026"):
                self.assertIn(value, text)
            for value in ("0.531950", "0.536621", "0.519921"):
                self.assertIn(value, text)
        self.assertIn("0.071061", direction)
        self.assertIn("0.025473", direction)

    def test_the_ground_stays_open_and_the_void_is_recorded(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and twenty-six", direction)
        self.assertIn("The kill does not fire", direction)
        self.assertIn("eighty-two", STATE.read_text(encoding="utf-8"))
        self.assertIn("V-416", BUGLOG.read_text(encoding="utf-8"))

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
        shared = json.loads(PRIOR_199.read_text(encoding="utf-8"))
        self.assertEqual(shared["attribution"], "capacity-fails")
        for block in ("0", "1", "2"):
            own = shared["seeds"][block]["totals"]["own"]
            self.assertAlmostEqual(own["sib"], CAPACITY[block], 6)


if __name__ == "__main__":
    unittest.main()
