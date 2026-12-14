"""EXP-198's verdict, pinned: conditional capacity loses to its own permutation, and the kill does not fire.

The card gives the read's own predicted neighbourhood structure four declared bands (`s = 0`, `s in {1,2}`, `s in {3,5}`,
`s in {6,8}`) and one `Linear(64,1)` each. The banded read is `0.501685`/`0.493460`/`0.500684` against the banked
`0.540030`/`0.534399`/`0.532207`, while a permuted partition of the same four maps on the same rows reads
`0.537128`/`0.531346`/`0.536816` - level with the banked read and `0.035443`-`0.037886` above the structured arm. The band
maps beat the shipped head in every band, so the loss is calibration, and `fourwide` pays `0.044909`-`0.054426`. Its
granted-frame AUROC holds `0.527892`/`0.551991`/`0.492737`, so the kill does not fire and the capacity ground stays open.
`src/` takes nothing and DIRECTION addendum one hundred and twenty-four records it.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp198-banded-read.json"
PRIOR_193 = ROOT / "docs" / "exp193-input-contrast.json"
PRIOR_194 = ROOT / "docs" / "exp194-appearance-fit.json"
PRIOR_197 = ROOT / "docs" / "exp197-quadratic-read.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"

BANKED = {"0": 0.540030, "1": 0.534399, "2": 0.532207}
CANDIDATE = {"0": 0.501685, "1": 0.493460, "2": 0.500684}
CONTROL = {"0": 0.537128, "1": 0.531346, "2": 0.536816}
GAP = {"0": -0.035443, "1": -0.037886, "2": -0.036132}
FOURWIDE = {"0": -0.051942, "1": -0.044909, "2": -0.054426}
FOURWIDE_AUROC = {"0": 0.527892, "1": 0.551991, "2": 0.492737}
BAR = 0.560030


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-198 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_mechanism_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("four declared bands", bar["mechanism"])
        self.assertIn("`s in {3,5}`", bar["mechanism"])
        self.assertIn("random permutation", bar["control"])
        self.assertEqual(bar["shape"]["feature_width"], 64)
        self.assertEqual(bar["shape"]["maps"], 4)
        self.assertEqual(bar["shape"]["band_edges"], [1, 3, 6])
        self.assertEqual(bar["shape"]["parameters_added"], 0)
        self.assertEqual(bar["shape"]["training"], "none")
        self.assertEqual(bar["shape"]["checkpoint"], "unchanged")
        self.assertEqual(bar["shape"]["inference_image"], "unchanged")
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)

    def test_the_card_states_its_account_before_the_run(self):
        account = load()["bar"]["account"]
        self.assertIn("residual is concentrated", account)
        self.assertIn("per-band F1", account)
        self.assertIn("the account for the two solved clients", CARDS.read_text(encoding="utf-8"))

    def test_the_solver_constants_are_the_published_ones(self):
        shape = load()["bar"]["shape"]
        self.assertAlmostEqual(shape["lambda"], 1e-3, 9)
        self.assertEqual(shape["iterations"], 25)
        self.assertAlmostEqual(shape["tolerance"], 1e-9, 12)

    def test_the_script_imports_the_solver_instead_of_typing_it(self):
        source = (ROOT / "scripts" / "exp198_banded_read.py").read_text(encoding="utf-8")
        self.assertIn("from exp139_surface_distillation import ITERATIONS, LAMBDA, TOLERANCE, fit_logistic", source)
        self.assertNotIn("LAMBDA = ", source)
        self.assertNotIn("ITERATIONS = ", source)

    def test_the_admission_rule_is_per_client(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("no held-out client's own median is more than `0.020` below its banked median", card)
        for block in ("0", "1", "2"):
            claim = load()["seeds"][block]["claims"]["the_banded_read_beats_the_banked_read"]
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
            self.assertAlmostEqual(own["banded"], CANDIDATE[block], 6)
            self.assertAlmostEqual(own["banded_control"], CONTROL[block], 6)

    def test_the_permuted_partition_beats_the_structured_one(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]["the_control_does_not_lift"]
            self.assertAlmostEqual(claim["banded_minus_control"], GAP[block], 6)
            self.assertLess(claim["banded_minus_control"], 0.0)
            self.assertFalse(claim["clears"])
            own = report["seeds"][block]["totals"]["own"]
            self.assertLess(own["banded"], BANKED[block])
            self.assertGreater(own["banded_control"], own["banded"])
        self.assertIn("refused, and inverted", CARDS.read_text(encoding="utf-8"))

    def test_the_sparse_bands_and_band_two_improve_while_band_three_does_not(self):
        report = load()
        for block in ("0", "1", "2"):
            bands = report["seeds"][block]["bands"]["own"]
            for band in ("0", "1", "2"):
                self.assertGreater(bands["banded"][band], bands["base"][band],
                                   f"seed {block} band {band} did not improve")
        self.assertLess(report["seeds"]["0"]["bands"]["own"]["base"]["0"], 0.1)
        self.assertLess(report["seeds"]["1"]["bands"]["own"]["banded"]["3"],
                        report["seeds"]["1"]["bands"]["own"]["base"]["3"])
        self.assertAlmostEqual(report["seeds"]["1"]["bands"]["own"]["banded"]["3"], 0.566160, 6)

    def test_fourwide_pays_beyond_the_bound_and_the_kill_does_not_fire(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]["the_banded_read_beats_the_banked_read"]
            self.assertAlmostEqual(claim["client_median_change_vs_banked"]["realmatch_fourwide"], FOURWIDE[block], 6)
            self.assertLess(claim["client_median_change_vs_banked"]["realmatch_fourwide"], -0.020)
            self.assertFalse(claim["clears"])
            signal = report["seeds"][block]["signal"]["truth"]
            self.assertAlmostEqual(signal["banded"]["realmatch_fourwide"], FOURWIDE_AUROC[block], 6)
        self.assertGreater(report["seeds"]["0"]["signal"]["truth"]["banded"]["realmatch_fourwide"], 0.520)
        self.assertIn("the kill does not fire", CARDS.read_text(encoding="utf-8"))


class VerdictTests(unittest.TestCase):
    def test_the_verdict_is_the_one_the_numbers_support(self):
        report = load()
        self.assertEqual(report["attribution"], "capacity-fails")
        self.assertEqual(report["verdicts"]["the_banded_read_beats_the_banked_read"], "refused")
        self.assertEqual(report["verdicts"]["the_control_does_not_lift"], "refused")
        self.assertFalse(report["aggregation"]["the_banded_read_beats_the_banked_read"]["met"])

    def test_the_pages_agree_to_six_decimals(self):
        card = CARDS.read_text(encoding="utf-8")
        direction = DIRECTION.read_text(encoding="utf-8")
        state = STATE.read_text(encoding="utf-8")
        readme = README.read_text(encoding="utf-8")
        goals = GOALS.read_text(encoding="utf-8")
        for text in (card, direction, state, readme, goals):
            for value in ("0.501685", "0.493460", "0.500684"):
                self.assertIn(value, text)
        for text in (card, direction, state, readme, goals):
            for value in ("0.537128", "0.531346", "0.536816"):
                self.assertIn(value, text)
        self.assertIn("0.044909", direction)
        self.assertIn("0.054426", direction)

    def test_the_ground_stays_open_and_the_addendum_records_it(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and twenty-four", direction)
        self.assertIn("The kill does not fire", direction)
        self.assertIn("eighty", STATE.read_text(encoding="utf-8"))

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
        quadratic = json.loads(PRIOR_197.read_text(encoding="utf-8"))
        self.assertEqual(quadratic["attribution"], "capacity-fails")
        for block in ("0", "1", "2"):
            own = quadratic["seeds"][block]["totals"]["own"]
            self.assertAlmostEqual(own["quadratic"], {"0": 0.529275, "1": 0.540923, "2": 0.542948}[block], 6)
            self.assertAlmostEqual(own["quadratic_control"], {"0": 0.514076, "1": 0.504226, "2": 0.546127}[block], 6)


if __name__ == "__main__":
    unittest.main()
