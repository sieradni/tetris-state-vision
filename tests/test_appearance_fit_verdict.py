"""EXP-194's verdict, pinned: appearance diversity in the fit population lifts the pooled read and destroys the direction.

The card gives the read's fit population a photometric-jittered copy of every fit board, fit images only. It reads
`0.547846`/`0.537023`/`0.537753` pooled against the banked `0.540030`/`0.534399`/`0.532207` - `+0.0026` to `+0.0078`, below
the `0.020` floor - with no client harmed beyond the trade, while `fourwide`'s granted-frame AUROC falls `0.5797` ->
`0.4229`-`0.4740`. The mis-scoped control collapses to `0.186`-`0.208`, so the rows carry board signal and the refusal has a
named cause. `src/` takes nothing and DIRECTION addendum 120 closes the corpus-appearance ground.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp194-appearance-fit.json"
PRIOR = ROOT / "docs" / "exp193-input-contrast.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"

BANKED = {"0": 0.540030, "1": 0.534399, "2": 0.532207}
CANDIDATE = {"0": 0.547846, "1": 0.537023, "2": 0.537753}
CONTROL = {"0": 0.208191, "1": 0.191685, "2": 0.186040}
FOURWIDE_AUROC = {"0": 0.4740, "1": 0.4382, "2": 0.4229}


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-194 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class DesignTests(unittest.TestCase):
    def test_the_mechanism_and_its_control_are_fixed_before_the_run(self):
        bar = load()["bar"]
        self.assertIn("photometric-jittered copy", bar["mechanism"])
        self.assertIn("flipped", bar["control"])
        self.assertIn("top-to-bottom", bar["control"])
        self.assertEqual(bar["shape"]["parameters_added"], 0)
        self.assertEqual(bar["shape"]["training"], "none")
        self.assertEqual(bar["shape"]["inference_image"], "unchanged")
        self.assertAlmostEqual(bar["shape"]["gain"], 0.85, 6)
        self.assertAlmostEqual(bar["shape"]["offset"], 0.10, 6)
        self.assertEqual(bar["shape"]["jitter_rows_per_client"], 180)
        self.assertAlmostEqual(bar["banked"]["pooled"], 0.540030, 6)

    def test_the_legibility_probe_is_recorded_and_the_jitter_is_a_board(self):
        rows = load()["bar"]["diagnostics"]["rows"]
        self.assertAlmostEqual(rows["native"], 0.4758, 4)
        self.assertAlmostEqual(rows["jittered"], 0.4436, 4)
        self.assertGreater(rows["jittered"], 0.30)

    def test_the_admission_rule_is_per_client(self):
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("no held-out client's own median is more than `0.020` below its banked median", card)
        self.assertIn("The per-client clause is the admission rule, not a diagnostic", card)
        for block in ("0", "1", "2"):
            claim = load()["seeds"][block]["claims"]["the_jittered_fit_beats_the_banked_read"]
            self.assertEqual(sorted(claim["client_median_change_vs_banked"]),
                             ["realmatch_blueprint", "realmatch_fourtris", "realmatch_fourwide"])
            self.assertIn("no_client_harmed", claim)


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
            self.assertAlmostEqual(own["jitter"], CANDIDATE[block], 6)
            self.assertAlmostEqual(own["jitter_control"], CONTROL[block], 6)
            self.assertAlmostEqual(own["base_board_median"], 0.398020, 6)

    def test_the_candidate_gains_less_than_the_floor_and_the_control_collapses(self):
        report = load()
        for block in ("0", "1", "2"):
            own = report["seeds"][block]["totals"]["own"]
            self.assertLess(own["jitter"] - BANKED[block], 0.020)
            self.assertGreater(own["jitter"] - own["jitter_control"], 0.020)
            self.assertGreater(own["jitter"], own["jitter_control"])

    def test_the_unsolved_client_loses_its_direction(self):
        report = load()
        for block in ("0", "1", "2"):
            signal = report["seeds"][block]["signal"]["truth"]
            self.assertAlmostEqual(signal["jitter"]["realmatch_fourwide"], FOURWIDE_AUROC[block], 4)
            self.assertLess(signal["jitter"]["realmatch_fourwide"], 0.520)
            self.assertLess(signal["jitter"]["realmatch_fourwide"], signal["base"]["realmatch_fourwide"])

    def test_no_client_is_harmed_beyond_the_trade(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]["the_jittered_fit_beats_the_banked_read"]
            self.assertTrue(claim["no_client_harmed"])
            for change in claim["client_median_change_vs_banked"].values():
                self.assertGreaterEqual(change, -0.020)


class VerdictTests(unittest.TestCase):
    def test_the_verdict_is_the_one_the_numbers_support(self):
        report = load()
        self.assertEqual(report["attribution"], "appearance-fit-fails")
        self.assertEqual(report["verdicts"]["the_jittered_fit_beats_the_banked_read"], "refused")
        self.assertEqual(report["verdicts"]["the_control_does_not_lift"], "met")
        self.assertFalse(report["aggregation"]["the_jittered_fit_beats_the_banked_read"]["met"])
        self.assertTrue(report["aggregation"]["the_control_does_not_lift"]["met"])

    def test_the_pages_agree_to_six_decimals(self):
        card = CARDS.read_text(encoding="utf-8")
        direction = DIRECTION.read_text(encoding="utf-8")
        readme = README.read_text(encoding="utf-8")
        goals = GOALS.read_text(encoding="utf-8")
        state = STATE.read_text(encoding="utf-8")
        for text in (card, direction, readme, goals, state):
            for value in ("0.547846", "0.537023", "0.537753"):
                self.assertIn(value, text)
            for value in ("0.540030", "0.534399", "0.532207"):
                self.assertIn(value, text)
        self.assertIn("0.208191", card)
        self.assertIn("0.191685", card)
        self.assertIn("0.186040", card)
        self.assertIn("0.4229", direction)
        self.assertIn("0.4740", direction)

    def test_the_ground_is_closed_on_the_pages(self):
        card = CARDS.read_text(encoding="utf-8")
        direction = DIRECTION.read_text(encoding="utf-8")
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("the corpus-appearance ground is closed as a whole", card)
        self.assertIn("The ground is closed as a whole", direction)
        self.assertIn("addendum one hundred and twenty", direction)
        self.assertIn("corpus-appearance ground is closed", state)
        self.assertIn("seventy-six", state)

    def test_the_closed_experiment_is_untouched(self):
        prior = json.loads(PRIOR.read_text(encoding="utf-8"))
        self.assertEqual(prior["attribution"], "input-featurisation-fails")
        self.assertFalse(prior["void"])
        self.assertEqual(len(prior["merged_from"]), 3)
        for block in ("0", "1", "2"):
            own = prior["seeds"][block]["totals"]["own"]
            self.assertAlmostEqual(own["featurisation"], {"0": 0.565487, "1": 0.561734, "2": 0.570539}[block], 6)
            self.assertAlmostEqual(own["truth"], BANKED[block], 6)


if __name__ == "__main__":
    unittest.main()
