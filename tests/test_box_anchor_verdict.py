"""EXP-209's verdict, pinned: the flat-line box detector finds other rectangles, and the kill fires.

The card's read is a label-free flat-line box detector in EXP-187's determined column band, with the slot placed at
`top + alpha * (bottom - top)` (`alpha` the median over the ten fitted layouts' `80` boards). It returns a box on `152`
of `164` boards and two boxes (so both arms anchored) on `152`, which puts `72` of the `84` decision boards in both arms;
`alpha` scatters across seeds (`-0.181384`/`1.027745`/`0.065803`). Held-out real-match IoU share is
`0.066667`/`0.000000`/`0.000000` with median absolute row error `1.174888`/`2.926774`/`1.293155` cells, held-out layout
share is `0.000000` every seed with median absolute row error `1.220553`/`3.682147`/`1.723787` on the twelve anchored
boards, naming is `0.116667`/`0.216667`/`0.100000` and `0.000000`/`0.125000`/`0.125000` against `0.50`, and the pooled
share margin to the runner-up-box control is `0.000000` against `+0.20`. Both claims are refused in every seed and the
pooled held-out median absolute row error over the anchored boards (`1.193247`/`2.995333`/`1.436897` cells) exceeds
`0.60`, so the V-419 kill fires (`36`/`36` split) and the box-geometry vertical read closes on the ten fitted layouts.
`src/` takes nothing.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp209-box-anchor.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUGLOG = ROOT / "docs" / "BUG_LOG.md"
SCRIPT = ROOT / "scripts" / "exp209_box_anchor.py"
SEEDS = ("209101", "209102", "209103")
ALPHA = {"209101": -0.181384, "209102": 1.027745, "209103": 0.065803}
POOLED_DY = {"209101": 1.193247, "209102": 2.995333, "209103": 1.436897}
REAL_MATCH_DY = {"209101": 1.174888, "209102": 2.926774, "209103": 1.293155}
LAYOUT_DY = {"209101": 1.220553, "209102": 3.682147, "209103": 1.723787}
REAL_MATCH_SHARE = {"209101": 0.066667, "209102": 0.0, "209103": 0.0}


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-209 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_detector_takes_the_band_and_the_cell_only(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def box_candidates(band, cell):", source)
        self.assertIn('box_candidates.__code__.co_varnames[:2] == ("band", "cell")', source)
        body = source[source.index("def flat_edges("):source.index("def main(")]
        code = body.split('"""')[-1]
        for token in ("client", "group", "world", "held_out", "label", "hold"):
            self.assertNotIn(token, code, f"the detector must not read {token}")
        self.assertIn("def anchored_box(column, top, cell, height_cells):", (ROOT / "scripts" / "exp208_caption_anchor.py").read_text(encoding="utf-8"))
        report = load()
        self.assertTrue(report["gates"]["detector_is_pixels_and_column_only"])
        self.assertTrue(report["gates"]["anchor_is_label_free"])

    def test_the_control_is_the_runner_up_box_on_the_same_boards(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("runner = cands[1]", source)
        self.assertIn('if len(cands) >= 2:', source)
        report = load()
        self.assertTrue(report["gates"]["control_is_matched"])
        self.assertEqual(report["totals"]["boards"], 164)
        self.assertEqual(report["totals"]["fit_boards"], 80)
        self.assertEqual(report["totals"]["boxes_found"], 152)
        self.assertEqual(report["totals"]["two_boxes_found"], 152)

    def test_the_kill_is_priced_on_the_median_split(self):
        report = load()
        self.assertEqual(report["kill"]["threshold_dy_cells"], 0.60)
        for seed in SEEDS:
            split = report["seeds"][seed]["signal"]["median_split"]
            self.assertEqual(split["boards"], 72)
            self.assertEqual((split["below"], split["at_or_above"]), (36, 36))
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
        self.assertEqual(report["totals"]["decision_boards"], 84)
        self.assertEqual(report["totals"]["fit_layouts"], 10)
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertTrue(all(block["gates"].values()), block["gates"])
            self.assertTrue(block["read_is_deterministic"])
            self.assertAlmostEqual(block["alpha"], ALPHA[seed], 6)
            self.assertAlmostEqual(block["alpha_repeat"], ALPHA[seed], 6)
            self.assertAlmostEqual(block["signal"]["pooled_median_abs_dy"], POOLED_DY[seed], 6)
            real_match = block["per_group"]["held-out real-match"]["candidate"]
            layout = block["per_group"]["held-out layout"]["candidate"]
            self.assertAlmostEqual(real_match["iou_share"], REAL_MATCH_SHARE[seed], 6)
            self.assertAlmostEqual(layout["iou_share"], 0.0, 6)
            self.assertAlmostEqual(real_match["median_abs_dy"], REAL_MATCH_DY[seed], 6)
            self.assertAlmostEqual(layout["median_abs_dy"], LAYOUT_DY[seed], 6)
            self.assertEqual(real_match["anchored"], 60)
            self.assertEqual(layout["anchored"], 12)
            self.assertEqual(block["signal"]["anchored_decision_boards"], 72)

    def test_the_three_seed_naming_matches_the_report(self):
        report = load()
        expected = {"209101": (0.116667, 0.0), "209102": (0.216667, 0.125), "209103": (0.100000, 0.125)}
        for seed, (real_match, layout) in expected.items():
            block = report["seeds"][seed]
            self.assertAlmostEqual(block["per_group"]["held-out real-match"]["candidate"]["naming"], real_match, 6)
            self.assertAlmostEqual(block["per_group"]["held-out layout"]["candidate"]["naming"], layout, 6)

    def test_the_fitted_layout_share_is_pinned(self):
        report = load()
        expected = {"209101": 0.0, "209102": 0.017857, "209103": 0.0}
        for seed, value in expected.items():
            self.assertAlmostEqual(report["seeds"][seed]["per_group"]["fitted layout"]["candidate"]["iou_share"], value, 6)

    def test_the_two_decision_groups_are_the_two_currencies(self):
        report = load()
        for seed in SEEDS:
            claim = report["seeds"][seed]["claims"]["the_box_anchor_localizes_the_hold_panel"]
            for group in ("held-out real-match", "held-out layout"):
                clause = claim["per_group"][group]
                self.assertFalse(clause["share_bar_met"], f"{seed} {group} share clause")
                self.assertFalse(clause["dy_bar_met"], f"{seed} {group} dy clause")
                self.assertAlmostEqual(clause["share_delta_to_control"], 0.0, 6)
            self.assertFalse(claim["pooled_margin_met"])
            self.assertAlmostEqual(claim["pooled_share_delta_to_control"], 0.0, 6)
            self.assertFalse(claim["clears"])
            naming = report["seeds"][seed]["claims"]["the_box_anchor_names_the_held_piece"]
            self.assertFalse(naming["clears"])
            for group in ("held-out real-match", "held-out layout"):
                self.assertFalse(naming["per_group"][group]["bar_met"])

    def test_the_per_client_bounds_are_pinned(self):
        report = load()
        expected = {"realmatch_tetrio_tetra_league": (0.5, 0.125, 0.0), "realmatch_tetrio_quickplay": (0.125, 0.0, 0.0),
                    "realmatch_blueprint": (0.1, 0.0, 0.0), "realmatch_fourtris": (0.1, 0.0, 0.0),
                    "custom_glass_v4": (0.0, 0.125, 0.0), "custom_tile_v4": (0.0, 0.0, 0.0),
                    "realmatch_fourwide": (0.0, 0.0, 0.0), "minimal_light_v4": (0.0, 0.0, 0.0),
                    "access_mono_v4": (0.0, 0.0, 0.0), "arcade_tile_v4": (0.0, 0.0, 0.0),
                    "battle_v4": (0.0, 0.0, 0.0), "minimal_pixel_v4": (0.0, 0.0, 0.0),
                    "realmatch_tetrio_singleplayer": (0.0, 0.0, 0.0), "web_grid_v4": (0.0, 0.0, 0.0),
                    "web_sticker_v4": (0.0, 0.0, 0.0)}
        self.assertEqual(len(expected), 15)
        for name, values in expected.items():
            for seed, value in zip(SEEDS, values):
                self.assertAlmostEqual(report["seeds"][seed]["per_client"][name]["candidate"]["iou_share"],
                                       value, 6, f"{name} {seed}")

    def test_both_claims_are_refused_and_the_kill_fires(self):
        report = load()
        self.assertEqual(report["verdicts"], {"the_box_anchor_localizes_the_hold_panel": "refused",
                                              "the_box_anchor_names_the_held_piece": "refused"})
        self.assertEqual(report["attribution"], "box-anchor-fails")
        self.assertTrue(report["kill_fires"])
        self.assertTrue(report["kill"]["fires"])
        for seed in SEEDS:
            self.assertTrue(report["seeds"][seed]["kill"]["fires"])
            self.assertGreater(report["seeds"][seed]["signal"]["pooled_median_abs_dy"], 0.60)
        self.assertIn("The kill fires on every clause.", CARDS.read_text(encoding="utf-8"))

    def test_the_scattering_alpha_is_the_measured_cause(self):
        report = load()
        values = [report["seeds"][seed]["alpha"] for seed in SEEDS]
        self.assertLess(values[0], 0.0)
        self.assertGreater(values[1], 1.0)
        self.assertAlmostEqual(report["seeds"]["209101"]["bootstrap"]["share"]["sd"], 0.022277, 6)
        self.assertAlmostEqual(report["seeds"]["209102"]["bootstrap"]["median_abs_dy"]["sd"], 0.153476, 6)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in ("-0.181384", "1.027745", "0.065803", "0.066667", "1.174888", "2.926774", "1.293155",
                           "1.220553", "3.682147", "1.723787", "1.193247", "2.995333", "1.436897", "0.116667",
                           "0.216667"):
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and thirty-five", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(ninety-one)", state)
        self.assertIn("EXP-209", state)
        self.assertIn("EXP-209", README.read_text(encoding="utf-8"))
        self.assertIn("EXP-209", GOALS.read_text(encoding="utf-8"))
        self.assertIn("EXP-209", CARDS.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("corpus-appearance ground is closed", state)
        self.assertIn("capacity ground is **closed**", state)
        self.assertIn("No label-free confidence remains", state)
        self.assertIn("a per-board risk **fitted** on the fit boards", state)
        self.assertIn("the abstention ground is closed", state)


if __name__ == "__main__":
    unittest.main()
