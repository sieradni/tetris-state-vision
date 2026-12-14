"""EXP-196's verdict, pinned: the fit's board population is not the lever, and the kill fires.

The card selects `180` boards a training client from `360` candidates so each hole-count tercile contributes `60`. It reads
`0.526283`/`0.525620`/`0.526734` against the banked `0.540030`/`0.534399`/`0.532207` - below the banked read in every seed
and `0.034410` short of the `0.560030` bar in the worst - with its scrambled-tercile control level
(`-0.009166`/`-0.010408`/`+0.001718`) and `fourwide`'s granted-frame AUROC down to `0.4063`-`0.4613`, below chance. Both
claims are refused and the kill fires. `src/` takes nothing and DIRECTION addendum one hundred and twenty-two records it.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp196-board-population.json"
PRIOR_193 = ROOT / "docs" / "exp193-input-contrast.json"
PRIOR_194 = ROOT / "docs" / "exp194-appearance-fit.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"

BANKED = {"0": 0.540030, "1": 0.534399, "2": 0.532207}
CANDIDATE = {"0": 0.526283, "1": 0.525620, "2": 0.526734}
CONTROL = {"0": 0.535449, "1": 0.536027, "2": 0.525016}
FOURWIDE_AUROC = {"0": 0.4492, "1": 0.4613, "2": 0.4063}


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-196 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_mechanism_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("hole-count terciles", bar["mechanism"])
        self.assertIn("`60`", bar["mechanism"])
        self.assertIn("permutes each client's hole counts", bar["control"])
        self.assertEqual(bar["shape"]["parameters_added"], 0)
        self.assertEqual(bar["shape"]["training"], "none")
        self.assertEqual(bar["shape"]["inference_image"], "unchanged")
        self.assertEqual(bar["shape"]["fit_boards_per_client"], 180)
        self.assertEqual(bar["shape"]["candidates_per_client"], 360)
        self.assertEqual(bar["shape"]["per_tercile"], 60)
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)

    def test_the_solver_constants_are_the_published_ones(self):
        shape = load()["bar"]["shape"]
        self.assertAlmostEqual(shape["lambda"], 1e-3, 9)
        self.assertEqual(shape["iterations"], 25)
        self.assertAlmostEqual(shape["tolerance"], 1e-9, 12)

    def test_the_hole_probe_names_the_board_population(self):
        rows = load()["bar"]["diagnostics"]["rows"]
        self.assertEqual(rows["realmatch_fourwide"]["mean"], 141.6)
        self.assertEqual(rows["realmatch_blueprint"]["mean"], 125.7)
        self.assertEqual(rows["realmatch_fourwide"]["median"], 154)
        self.assertEqual(rows["realmatch_blueprint"]["median"], 136)

    def test_the_admission_rule_is_per_client(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("no held-out client's own median is more than `0.020` below its banked median", card)
        for block in ("0", "1", "2"):
            claim = load()["seeds"][block]["claims"]["the_hole_stratified_fit_beats_the_banked_read"]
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
            self.assertAlmostEqual(own["holes"], CANDIDATE[block], 6)
            self.assertAlmostEqual(own["holes_control"], CONTROL[block], 6)
            self.assertAlmostEqual(own["base_board_median"], 0.398020, 6)

    def test_the_candidate_is_below_the_banked_read_and_the_control_is_level(self):
        report = load()
        for block in ("0", "1", "2"):
            own = report["seeds"][block]["totals"]["own"]
            self.assertLess(own["holes"], BANKED[block])
            self.assertLess(own["holes"], 0.560030)
            self.assertLess(abs(own["holes"] - own["holes_control"]), 0.020)

    def test_the_direction_falls_below_chance_and_the_kill_fires(self):
        report = load()
        for block in ("0", "1", "2"):
            signal = report["seeds"][block]["signal"]["truth"]
            self.assertAlmostEqual(signal["holes"]["realmatch_fourwide"], FOURWIDE_AUROC[block], 4)
            self.assertLess(signal["holes"]["realmatch_fourwide"], 0.520)
            self.assertLess(signal["holes"]["realmatch_fourwide"], signal["base"]["realmatch_fourwide"])
        self.assertIn("The kill fires", CARDS.read_text(encoding="utf-8"))

    def test_the_selection_keeps_the_population_centre(self):
        report = load()
        for block in ("0", "1", "2"):
            selection = report["seeds"][block]["selection"]
            self.assertLess(abs(selection["holes_chosen_mean"] - selection["holes_natural_mean"]), 5.0)
            self.assertEqual(len(selection["chosen"]), 540)


class VerdictTests(unittest.TestCase):
    def test_the_verdict_is_the_one_the_numbers_support(self):
        report = load()
        self.assertEqual(report["attribution"], "board-population-fails")
        self.assertEqual(report["verdicts"]["the_hole_stratified_fit_beats_the_banked_read"], "refused")
        self.assertEqual(report["verdicts"]["the_control_does_not_lift"], "refused")
        self.assertFalse(report["aggregation"]["the_hole_stratified_fit_beats_the_banked_read"]["met"])

    def test_the_pages_agree_to_six_decimals(self):
        card = CARDS.read_text(encoding="utf-8")
        direction = DIRECTION.read_text(encoding="utf-8")
        state = STATE.read_text(encoding="utf-8")
        readme = README.read_text(encoding="utf-8")
        goals = GOALS.read_text(encoding="utf-8")
        for text in (card, direction, state, readme, goals):
            for value in ("0.526283", "0.525620", "0.526734"):
                self.assertIn(value, text)
        for text in (card, direction):
            for value in ("0.535449", "0.536027", "0.525016"):
                self.assertIn(value, text)
        self.assertIn("0.4063", direction)
        self.assertIn("0.4613", direction)

    def test_the_ground_is_closed_and_the_addendum_records_it(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and twenty-two", direction)
        self.assertIn("The kill fires", direction)
        self.assertIn("seventy-eight", STATE.read_text(encoding="utf-8"))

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


if __name__ == "__main__":
    unittest.main()
