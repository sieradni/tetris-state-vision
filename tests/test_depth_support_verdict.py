"""EXP-195's verdict, pinned: reweighting the same fit cells' depth is not a lever.

The card fits the identical `540` boards' cells with a depth-balanced weight, so the surface band (`0`-`2`), the mid band
(`3`-`6`), the deep band (`>= 7`) and empty columns each hold `1/4` of the fit. It reads
`0.536099`/`0.535341`/`0.543115` against the banked `0.540030`/`0.534399`/`0.532207` - `0.024689` short of the `0.560030`
bar in the worst seed - with its transposed-bucket control within `0.007294` and seed `0` costing `fourtris` `0.025551`.
Both claims are refused. `fourwide`'s granted-frame AUROC holds `0.5657`-`0.5921`, so the card's kill does not fire and the
ground stays open. `src/` takes nothing and DIRECTION addendum one hundred and twenty-one records it.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp195-depth-support.json"
PRIOR_193 = ROOT / "docs" / "exp193-input-contrast.json"
PRIOR_194 = ROOT / "docs" / "exp194-appearance-fit.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"

BANKED = {"0": 0.540030, "1": 0.534399, "2": 0.532207}
CANDIDATE = {"0": 0.536099, "1": 0.535341, "2": 0.543115}
CONTROL = {"0": 0.541402, "1": 0.528047, "2": 0.538619}
FOURWIDE_AUROC = {"0": 0.5921, "1": 0.5657, "2": 0.5713}


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-195 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_mechanism_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("depth-balanced cell weight", bar["mechanism"])
        self.assertIn("highest filled cell", bar["mechanism"])
        self.assertIn("1/4", bar["mechanism"])
        self.assertIn("transposed", bar["control"])
        self.assertEqual(bar["shape"]["parameters_added"], 0)
        self.assertEqual(bar["shape"]["training"], "none")
        self.assertEqual(bar["shape"]["inference_image"], "unchanged")
        self.assertEqual(bar["shape"]["buckets"], 4)
        self.assertAlmostEqual(bar["shape"]["lambda"], 1e-3, 9)
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)

    def test_the_depth_probe_names_the_starved_population(self):
        rows = load()["bar"]["diagnostics"]["rows"]
        self.assertAlmostEqual(rows["realmatch_fourtris"]["band"], 0.4889, 4)
        self.assertAlmostEqual(rows["realmatch_fourwide"]["band"], 0.4876, 4)
        self.assertEqual(rows["realmatch_fourwide"]["interior"], 0.3235)
        self.assertEqual(rows["realmatch_fourtris"]["interior"], 0.4797)

    def test_the_admission_rule_is_per_client(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("no held-out client's own median is more than `0.020` below its banked median", card)
        self.assertIn("The per-client clause is the admission rule", card)
        for block in ("0", "1", "2"):
            claim = load()["seeds"][block]["claims"]["the_depth_balanced_fit_beats_the_banked_read"]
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
            self.assertAlmostEqual(own["depth"], CANDIDATE[block], 6)
            self.assertAlmostEqual(own["depth_control"], CONTROL[block], 6)
            self.assertAlmostEqual(own["base_board_median"], 0.398020, 6)

    def test_the_candidate_misses_the_floor_and_the_control_is_level(self):
        report = load()
        for block in ("0", "1", "2"):
            own = report["seeds"][block]["totals"]["own"]
            self.assertLess(own["depth"], 0.560030)
            self.assertLess(abs(own["depth"] - own["depth_control"]), 0.020)
        self.assertLess(load()["seeds"]["0"]["totals"]["own"]["depth"], BANKED["0"])
        self.assertGreater(load()["seeds"]["0"]["totals"]["own"]["depth_control"],
                           load()["seeds"]["0"]["totals"]["own"]["depth"])

    def test_seed_zero_costs_the_solved_client_more_than_the_bound(self):
        claim = load()["seeds"]["0"]["claims"]["the_depth_balanced_fit_beats_the_banked_read"]
        self.assertFalse(claim["no_client_harmed"])
        self.assertLess(claim["client_median_change_vs_banked"]["realmatch_fourtris"], -0.020)

    def test_the_direction_survives_and_the_kill_does_not_fire(self):
        report = load()
        for block in ("0", "1", "2"):
            signal = report["seeds"][block]["signal"]["truth"]
            self.assertAlmostEqual(signal["depth"]["realmatch_fourwide"], FOURWIDE_AUROC[block], 4)
            self.assertGreater(signal["depth"]["realmatch_fourwide"], 0.520)
            self.assertLess(signal["depth_control"]["realmatch_fourwide"], 0.520)
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("The kill does not fire", card)


class VerdictTests(unittest.TestCase):
    def test_the_verdict_is_the_one_the_numbers_support(self):
        report = load()
        self.assertEqual(report["attribution"], "depth-support-fails")
        self.assertEqual(report["verdicts"]["the_depth_balanced_fit_beats_the_banked_read"], "refused")
        self.assertEqual(report["verdicts"]["the_control_does_not_lift"], "refused")
        self.assertFalse(report["aggregation"]["the_control_does_not_lift"]["met"])

    def test_the_pages_agree_to_six_decimals(self):
        card = CARDS.read_text(encoding="utf-8")
        direction = DIRECTION.read_text(encoding="utf-8")
        state = STATE.read_text(encoding="utf-8")
        readme = README.read_text(encoding="utf-8")
        goals = GOALS.read_text(encoding="utf-8")
        for text in (card, direction, state, readme, goals):
            for value in ("0.536099", "0.535341", "0.543115"):
                self.assertIn(value, text)
        for text in (card, direction):
            for value in ("0.541402", "0.528047", "0.538619"):
                self.assertIn(value, text)
        self.assertIn("0.5657", direction)
        self.assertIn("0.5921", direction)

    def test_the_ground_stays_open_and_the_addendum_records_it(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and twenty-one", direction)
        self.assertIn("the ground is not closed", direction)
        self.assertIn("the depth-support ground is\n**not** closed as a whole", card)
        self.assertIn("seventy-seven", STATE.read_text(encoding="utf-8"))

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
