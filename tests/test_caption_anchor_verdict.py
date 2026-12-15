"""EXP-208's verdict, pinned: the caption detector finds the slot content, not the caption, and the kill fires.

The card's read is a label-free text-run detector in EXP-187's determined column band, with the slot placed at
`caption_top + k * caption_height` (`k` the median over the ten fitted layouts' `80` boards). `k` comes back negative
(`-0.755473`/`-0.679926`/`-0.679926`), so the run it calls the caption is the slot content below the caption; a text run
is found on `60` of `164` boards and an anchor on `20` of the `84` decision boards. Held-out IoU share is `0.000000` on
both decision groups, the median absolute row error is `0.104029`/`0.075798`/`0.075798` cells on the six anchored
held-out real-match boards and `6.409275`/`6.424763`/`6.424763` on the fourteen anchored never-fitted-layout boards,
naming is `0.100000`/`0.125000` against `0.50`, and the pooled share margin to the next-run control is `0.000000`
against `+0.20`. Both claims are refused in every seed and the pooled held-out median absolute row error over the
anchored boards (`3.012393`/`2.978586`/`2.978586` cells) exceeds `0.60`, so the V-419 kill fires (`10`/`10` split) and
the caption-anchored vertical read closes on the ten fitted layouts. `src/` takes nothing.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp208-caption-anchor.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUGLOG = ROOT / "docs" / "BUG_LOG.md"
SCRIPT = ROOT / "scripts" / "exp208_caption_anchor.py"
SEEDS = ("208101", "208102", "208103")
K = {"208101": -0.755473, "208102": -0.679926, "208103": -0.679926}
POOLED_DY = {"208101": 3.012393, "208102": 2.978586, "208103": 2.978586}
REAL_MATCH_DY = {"208101": 0.104029, "208102": 0.075798, "208103": 0.075798}
LAYOUT_DY = {"208101": 6.409275, "208102": 6.424763, "208103": 6.424763}


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-208 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_detector_takes_the_band_and_the_cell_only(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def caption_run(band, cell):", source)
        self.assertIn('caption_run.__code__.co_varnames[:2] == ("band", "cell")', source)
        body = source[source.index("def text_runs("):source.index("def caption_run(")]
        code = body.split('"""')[-1]
        for token in ("client", "group", "world", "held_out", "label", "hold"):
            self.assertNotIn(token, code, f"the detector must not read {token}")
        self.assertIn("def anchored_box(column, top, cell, height_cells):", source)
        report = load()
        self.assertTrue(report["gates"]["detector_is_pixels_and_column_only"])
        self.assertTrue(report["gates"]["anchor_is_label_free"])

    def test_the_control_is_the_next_text_run_on_the_same_boards(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def next_run(runs, caption):", source)
        self.assertIn("control_run = next_run(runs, caption)", source)
        report = load()
        self.assertTrue(report["gates"]["control_is_matched"])
        self.assertEqual(report["totals"]["boards"], 164)
        self.assertEqual(report["totals"]["fit_boards"], 80)
        self.assertEqual(report["totals"]["captions_found"], 60)
        self.assertEqual(report["totals"]["controls_found"], 32)

    def test_the_kill_is_priced_on_the_median_split(self):
        report = load()
        self.assertEqual(report["kill"]["threshold_dy_cells"], 0.60)
        for seed in SEEDS:
            split = report["seeds"][seed]["signal"]["median_split"]
            self.assertEqual(split["boards"], 20)
            self.assertEqual((split["below"], split["at_or_above"]), (10, 10))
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
            self.assertAlmostEqual(block["k"], K[seed], 6)
            self.assertAlmostEqual(block["signal"]["pooled_median_abs_dy"], POOLED_DY[seed], 6)
            real_match = block["per_group"]["held-out real-match"]["candidate"]
            layout = block["per_group"]["held-out layout"]["candidate"]
            self.assertAlmostEqual(real_match["iou_share"], 0.0, 6)
            self.assertAlmostEqual(layout["iou_share"], 0.0, 6)
            self.assertAlmostEqual(real_match["median_abs_dy"], REAL_MATCH_DY[seed], 6)
            self.assertAlmostEqual(layout["median_abs_dy"], LAYOUT_DY[seed], 6)
            self.assertAlmostEqual(real_match["naming"], 0.100000, 6)
            self.assertAlmostEqual(layout["naming"], 0.125000, 6)
            self.assertEqual(real_match["anchored"], 6)
            self.assertEqual(layout["anchored"], 14)

    def test_the_two_decision_groups_are_the_two_currencies(self):
        report = load()
        for seed in SEEDS:
            claim = report["seeds"][seed]["claims"]["the_caption_anchor_localizes_the_hold_panel"]
            for group in ("held-out real-match", "held-out layout"):
                clause = claim["per_group"][group]
                self.assertFalse(clause["share_bar_met"], f"{seed} {group} share clause")
                self.assertLessEqual(clause["iou_share"], 0.0)
            self.assertFalse(claim["per_group"]["held-out layout"]["dy_bar_met"])
            self.assertFalse(claim["pooled_margin_met"])
            self.assertAlmostEqual(claim["pooled_share_delta_to_control"], 0.0, 6)
            self.assertFalse(claim["clears"])
            naming = report["seeds"][seed]["claims"]["the_caption_anchor_names_the_held_piece"]
            self.assertFalse(naming["clears"])
            for group in ("held-out real-match", "held-out layout"):
                self.assertFalse(naming["per_group"][group]["bar_met"])

    def test_the_per_client_bounds_are_pinned(self):
        report = load()
        expected = {"realmatch_fourtris": (0.0, 0.0, 0.0), "realmatch_fourwide": (0.0, 0.0, 0.0),
                    "realmatch_blueprint": (0.0, 0.0, 0.0), "minimal_light_v4": (0.0, 0.0, 0.0),
                    "custom_tile_v4": (0.0, 0.0, 0.0), "custom_glass_v4": (0.625, 0.625, 0.625),
                    "minimal_pixel_v4": (0.0, 0.125, 0.125), "web_grid_v4": (0.0, 0.125, 0.125),
                    "realmatch_tetrio_quickplay": (0.125, 0.125, 0.125)}
        for name, values in expected.items():
            for seed, value in zip(SEEDS, values):
                self.assertAlmostEqual(report["seeds"][seed]["per_client"][name]["candidate"]["iou_share"],
                                       value, 6, f"{name} {seed}")

    def test_both_claims_are_refused_and_the_kill_fires(self):
        report = load()
        self.assertEqual(report["verdicts"], {"the_caption_anchor_localizes_the_hold_panel": "refused",
                                              "the_caption_anchor_names_the_held_piece": "refused"})
        self.assertEqual(report["attribution"], "caption-anchor-fails")
        self.assertTrue(report["kill_fires"])
        self.assertTrue(report["kill"]["fires"])
        for seed in SEEDS:
            self.assertTrue(report["seeds"][seed]["kill"]["fires"])
            self.assertGreater(report["seeds"][seed]["signal"]["pooled_median_abs_dy"], 0.60)
        self.assertIn("The kill fires on every clause.", CARDS.read_text(encoding="utf-8"))

    def test_the_negative_k_is_the_measured_cause(self):
        report = load()
        for seed in SEEDS:
            self.assertLess(report["seeds"][seed]["k"], 0.0)
            self.assertAlmostEqual(report["seeds"][seed]["k_repeat"], K[seed], 6)
        self.assertEqual(report["seeds"]["208101"]["bootstrap"]["share_delta_to_control"]["sd"], 0.0)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in ("-0.755473", "-0.679926", "3.012393", "2.978586", "6.409275", "6.424763"):
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and thirty-four", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(ninety)", state)
        self.assertIn("EXP-208", state)
        self.assertIn("EXP-208", README.read_text(encoding="utf-8"))
        self.assertIn("EXP-208", GOALS.read_text(encoding="utf-8"))
        self.assertIn("box-derived", CARDS.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("corpus-appearance ground is closed", state)
        self.assertIn("capacity ground is **closed**", state)
        self.assertIn("No label-free confidence remains", state)
        self.assertIn("a per-board risk **fitted** on the fit boards", state)


if __name__ == "__main__":
    unittest.main()
