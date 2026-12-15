"""EXP-207's verdict, pinned: the fitted pixel read of the column band fits ten layouts and transfers none.

The card's read is a ridge regression (`lambda = 1.0`, dual form) over the prepared frame's `+-48` px band around
EXP-187's predicted column centre, resampled to `24 x 160`, predicting the hold slot's centre row as a fraction of
frame height. Fitted on the ten fitted layouts' `80` boards, it reads near-exact there (`0.006`-`0.010` cells median
absolute row error, IoU share `0.696`-`0.958`) and `0.000` IoU share on `84` of `84` held-out boards in every seed:
median absolute row error `2.383601`/`2.488879`/`2.497192` cells on the held-out real-match group and
`2.772477`/`2.873890`/`2.786342` on the two never-fitted layouts against EXP-187's constant row `4.668`/`3.288` and a
`0.60`-cell tolerance. Naming is `0.167`-`0.250` against `0.50` and the pooled IoU-share margin to the permuted-target
control is `-0.047619`/`-0.023810`/`-0.059524` against `+0.20`, so both claims are refused in every seed and the V-419
kill fires on the pooled held-out median absolute row error (`42`/`42` median split). It closes this fitted linear
pixel-read family on ten fitted layouts; the panel-row obstacle stays open for a caption or box read without a
fitted-layout row label. `src/` takes nothing.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp207-panel-row.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUGLOG = ROOT / "docs" / "BUG_LOG.md"
SCRIPT = ROOT / "scripts" / "exp207_panel_row.py"
SEEDS = ("207101", "207102", "207103")
POOLED_MEDIAN = {"207101": 2.383601, "207102": 2.488879, "207103": 2.497192}
HELD_OUT_REAL_MATCH_MEDIAN = {"207101": 2.383601, "207102": 2.488879, "207103": 2.497192}
HELD_OUT_LAYOUT_MEDIAN = {"207101": 2.772477, "207102": 2.873890, "207103": 2.786342}
HELD_OUT_NAMING = {"207101": 0.250000, "207102": 0.166667, "207103": 0.216667}
DELTA = {"207101": -0.047619, "207102": -0.023810, "207103": -0.059524}
CONTROL_SHARE = {"207101": (0.000000, 0.166667), "207102": (0.000000, 0.083333), "207103": (0.083333, 0.000000)}


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-207 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_features_take_pixels_and_the_determined_column_only(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def read_features(image, column, half=HALF):", source)
        self.assertIn('read_features.__code__.co_varnames[:3] == ("image", "column", "half")', source)
        body = source[source.index("def read_features("):source.index("def fit_read(")]
        code = body.split('"""')[-1]
        for token in ("client", "group", "world", "held_out", "label", "hold"):
            self.assertNotIn(token, code, f"the feature path must not read {token}")
        self.assertIn("def predict_centre(read, feature):", source)
        self.assertIn("HALF = 48", source)
        self.assertIn("RESAMPLE = (24, 160)", source)
        self.assertIn("LAMBDA = 1.0", source)
        self.assertTrue(load()["gates"]["features_are_pixels_and_column_only"])
        self.assertTrue(load()["gates"]["anchor_is_label_free"])

    def test_the_control_is_the_same_read_with_permuted_targets(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("control_read = fit_read(features[draw], targets[draw][permutation[draw]])", source)
        self.assertIn("PERMUTE_SEED = 207207", source)
        report = load()
        self.assertTrue(all(report["seeds"][seed]["gates"]["control_is_matched"] for seed in SEEDS))
        self.assertEqual(sorted(report["seeds"]), list(SEEDS))

    def test_the_kill_is_priced_on_the_median_split(self):
        report = load()
        self.assertEqual(report["kill"]["threshold_dy_cells"], 0.60)
        for seed in SEEDS:
            split = report["seeds"][seed]["signal"]["median_split"]
            self.assertEqual(split["boards"], 84)
            self.assertEqual((split["below"], split["at_or_above"]), (42, 42))
            self.assertGreater(split["below"], 0)
            self.assertGreater(split["at_or_above"], 0)
            self.assertTrue(report["seeds"][seed]["gates"]["median_split_has_two_classes"])
            self.assertTrue(report["seeds"][seed]["gates"]["kill_is_measurable"])
        self.assertIn("Kill pricing rule (V-419", CARDS.read_text(encoding="utf-8"))
        self.assertIn("priced on the per-board error rate at its", BUGLOG.read_text(encoding="utf-8"))

    def test_the_resolution_is_the_power_check_number(self):
        report = load()
        resolution = report["bar"]["resolution"]
        self.assertEqual(resolution["cases"], 52)
        self.assertEqual(resolution["tool"], "tools/power_check.py --sd 0.50 --bar 0.20")
        self.assertAlmostEqual(resolution["per_board"]["pooled_84"], 0.157378, 6)
        self.assertAlmostEqual(resolution["per_board"]["held_out_real_match_60"], 0.186333, 6)
        self.assertAlmostEqual(resolution["per_board"]["held_out_layout_24"], 0.294392, 6)


class MeasurementTests(unittest.TestCase):
    def test_the_three_seed_table_matches_the_report(self):
        report = load()
        self.assertFalse(report["void"])
        self.assertTrue(all(report["gates"].values()), report["gates"])
        self.assertTrue(report["gates"]["reference_row_reproduces_exp187"])
        self.assertTrue(report["gates"]["column_reproduces_exp187"])
        self.assertTrue(report["gates"]["fit_uses_fitted_boards_only"])
        self.assertEqual(report["totals"], {"boards": 164, "fit_boards": 80, "decision_boards": 84, "fit_layouts": 10})
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertTrue(all(block["gates"].values()), block["gates"])
            self.assertTrue(block["read_is_deterministic"])
            real_match = block["per_group"]["held-out real-match"]
            layout = block["per_group"]["held-out layout"]
            self.assertAlmostEqual(real_match["candidate"]["iou_share"], 0.0, 6)
            self.assertAlmostEqual(layout["candidate"]["iou_share"], 0.0, 6)
            self.assertAlmostEqual(real_match["candidate"]["median_abs_dy"], HELD_OUT_REAL_MATCH_MEDIAN[seed], 6)
            self.assertAlmostEqual(layout["candidate"]["median_abs_dy"], HELD_OUT_LAYOUT_MEDIAN[seed], 6)
            self.assertAlmostEqual(real_match["candidate"]["naming"], HELD_OUT_NAMING[seed], 6)
            self.assertAlmostEqual(layout["candidate"]["naming"], 0.208333, 6)
            self.assertAlmostEqual(real_match["control"]["iou_share"], CONTROL_SHARE[seed][0], 6)
            self.assertAlmostEqual(layout["control"]["iou_share"], CONTROL_SHARE[seed][1], 6)
            self.assertAlmostEqual(block["signal"]["pooled_median_abs_dy"], POOLED_MEDIAN[seed], 6)
            localize = block["claims"]["the_pixel_read_localizes_the_hold_panel"]
            self.assertAlmostEqual(localize["pooled_share_delta_to_control"], DELTA[seed], 6)
            self.assertFalse(localize["pooled_margin_met"])
            self.assertAlmostEqual(localize["pooled_share"], 0.0, 6)

    def test_the_two_decision_groups_are_the_two_currencies(self):
        report = load()
        for seed in SEEDS:
            claim = report["seeds"][seed]["claims"]["the_pixel_read_localizes_the_hold_panel"]
            for group in ("held-out real-match", "held-out layout"):
                clause = claim["per_group"][group]
                self.assertFalse(clause["share_bar_met"], f"{seed} {group} share clause")
                self.assertFalse(clause["dy_bar_met"], f"{seed} {group} row clause")
                self.assertLessEqual(clause["iou_share"], 0.0)
                self.assertGreater(clause["median_abs_dy"], 0.60)
            self.assertFalse(claim["clauses_met"])
            self.assertFalse(claim["clears"])
            naming = report["seeds"][seed]["claims"]["the_pixel_read_names_the_held_piece"]
            self.assertFalse(naming["clears"])
            for group in ("held-out real-match", "held-out layout"):
                self.assertFalse(naming["per_group"][group]["bar_met"])

    def test_the_per_client_bounds_are_pinned(self):
        report = load()
        expected = {"realmatch_fourtris": (0.0, 0.0, 0.0), "realmatch_fourwide": (0.0, 0.0, 0.0),
                    "realmatch_blueprint": (0.0, 0.0, 0.0), "minimal_light_v4": (0.0, 0.0, 0.0),
                    "custom_tile_v4": (0.0, 0.0, 0.0), "arcade_tile_v4": (0.0, 0.0, 0.0),
                    "access_mono_v4": (1.0, 1.0, 1.0), "battle_v4": (1.0, 1.0, 1.0),
                    "web_grid_v4": (1.0, 1.0, 1.0), "web_sticker_v4": (0.25, 0.25, 0.25),
                    "minimal_pixel_v4": (0.625, 1.0, 0.875)}
        for name, values in expected.items():
            for seed, value in zip(SEEDS, values):
                self.assertAlmostEqual(report["seeds"][seed]["per_client"][name]["candidate"]["iou_share"],
                                       value, 6, f"{name} {seed}")

    def test_both_claims_are_refused_and_the_kill_fires(self):
        report = load()
        self.assertEqual(report["verdicts"], {"the_pixel_read_localizes_the_hold_panel": "refused",
                                              "the_pixel_read_names_the_held_piece": "refused"})
        self.assertEqual(report["attribution"], "pixel-read-fails")
        self.assertTrue(report["kill_fires"])
        self.assertTrue(report["kill"]["fires"])
        for seed in SEEDS:
            self.assertTrue(report["seeds"][seed]["kill"]["fires"])
            self.assertGreater(report["seeds"][seed]["signal"]["pooled_median_abs_dy"], 0.60)
        self.assertIn("The kill fires on every clause.", CARDS.read_text(encoding="utf-8"))

    def test_the_fitted_layouts_are_near_exact_and_the_held_out_split_is_zero(self):
        report = load()
        for seed in SEEDS:
            fitted = report["seeds"][seed]["per_group"]["fitted layout"]["candidate"]
            self.assertGreater(fitted["iou_share"], 0.60)
            self.assertLess(fitted["median_abs_dy"], 0.02)
            self.assertAlmostEqual(report["seeds"][seed]["per_group"]["held-out real-match"]["reference"]["median_dy"],
                                   4.6684, 3)
        self.assertEqual(report["seeds"]["207101"]["bootstrap"]["share"]["mean"], 0.0)
        self.assertAlmostEqual(report["seeds"]["207101"]["bootstrap"]["share_delta_to_control"]["sd"], 0.021413, 6)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in ("2.383601", "2.488879", "2.497192", "-0.047619", "-0.023810", "-0.059524"):
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and thirty-three", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(eighty-nine)", state)
        self.assertIn("EXP-207", state)
        self.assertIn("EXP-207", README.read_text(encoding="utf-8"))
        self.assertIn("EXP-207", GOALS.read_text(encoding="utf-8"))
        self.assertIn("panel-row obstacle stays open for a mechanism that reads the hold panel's caption", CARDS.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("corpus-appearance ground is closed", state)
        self.assertIn("capacity ground is **closed**", state)
        self.assertIn("No label-free confidence remains", state)
        self.assertIn("the abstention ground is closed", state)


if __name__ == "__main__":
    unittest.main()
