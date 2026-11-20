"""The admitted v4 population (EXP-015): declaration arithmetic, additivity and label integrity.

The three things this pins:

1. the declaration arithmetic the card's kill criteria read is green and recomputed, not asserted;
2. ``space="v4"`` is the default and is unchanged, so every committed v4 case keeps its pixels;
3. a label never claims a component the saved image does not show - a resolved ink that collides
   is ``unknown``, and a crop that removes the next panel degrades the queue.
"""

import sys
from dataclasses import replace
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m2_stream_v4 import APPEARANCE_RANGES, EVAL_SEED, sample_case_v4  # noqa: E402
from tetris_vision import holdout, holdout_v4  # noqa: E402
from tetris_vision.clients_v4 import (  # noqa: E402
    DEV_CLIENTS_V4B, HELD_OUT_LAYOUTS, TRAIN_CLIENTS_V4, TRAIN_CLIENTS_V4B,
    ink_aliases_v4, known_piece_types, sample_client_v4,
)
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402

PIECES = "IOTSZJL"


class DeclarationTests(unittest.TestCase):
    def test_the_population_is_admitted(self):
        report = holdout_v4.declaration(TRAIN_CLIENTS_V4B, DEV_CLIENTS_V4B)
        self.assertTrue(report["admitted"], report["conditions"])
        self.assertGreaterEqual(report["training_cases"], holdout_v4.TRAIN_CASES_TARGET)
        self.assertEqual(report["training_cases"], 20736)
        self.assertEqual(report["training_configs"], 20)
        self.assertEqual(report["out_of_band_clients"], ["console_tiny_v4"])
        # Every development band lies wholly outside the training band (11.82-23.15 px against
        # 3.2 / 24.44 / 28.0 / 30.0 px), so the axis is held outright rather than partially.
        self.assertEqual(report["resolution"]["status"], "held")
        self.assertEqual(len(report["development_bands"]), 4)
        low, high = report["training_band"]
        self.assertGreaterEqual(low, holdout_v4.TRAIN_CELL_BAND[0])
        self.assertLessEqual(high, holdout_v4.TRAIN_CELL_BAND[1])

    def test_blocks_keep_the_declared_proportions_and_are_disjoint(self):
        spans = sorted(holdout_v4.BOARD_BLOCKS.values())
        for (_, left_stop), (right_start, _) in zip(spans, spans[1:]):
            self.assertGreaterEqual(right_start, left_stop)
        proportions = holdout_v4.proportions()
        self.assertAlmostEqual(proportions["training"], 0.75, places=6)
        self.assertAlmostEqual(proportions["development"], 0.1875, places=6)
        self.assertAlmostEqual(proportions["audit"], 0.0625, places=6)
        self.assertEqual(holdout_v4.population("training"), 20736)
        self.assertEqual(holdout_v4.total_population(), 9216 * 3)

    def test_the_v3_policy_and_pin_sources_are_untouched(self):
        # holdout.py is named in docs/corpus-drift-pin.json, so the admitted space lives elsewhere.
        self.assertEqual(holdout.GROUP_SPACE, 4096)
        self.assertEqual(holdout.board_block("training"), (0, 3072))
        self.assertNotEqual(holdout_v4.GROUP_SPACE, holdout.GROUP_SPACE)

    def test_structural_holdout_is_preserved(self):
        self.assertFalse({client.ui for client in TRAIN_CLIENTS_V4B} & set(HELD_OUT_LAYOUTS))
        self.assertLessEqual({client.ui for client in DEV_CLIENTS_V4B}, set(HELD_OUT_LAYOUTS))
        for client in DEV_CLIENTS_V4B:
            self.assertTrue(client.held_out)
        for client in TRAIN_CLIENTS_V4B:
            self.assertFalse(client.held_out)


class AdditivityTests(unittest.TestCase):
    def test_the_baseline_space_is_the_default_and_carries_no_admitted_fields(self):
        implicit = sample_case_v4(0, 0, "training", EVAL_SEED)
        explicit = sample_case_v4(0, 0, "training", EVAL_SEED, space="v4")
        self.assertEqual(implicit.record["corpus"], "v4")
        self.assertEqual(implicit.record["space"], "v4")
        self.assertIsNone(implicit.record["appearance_draw"])
        self.assertEqual(implicit.record["image_pixels_sha256"],
                         explicit.record["image_pixels_sha256"])
        self.assertEqual(implicit.record["state_sha256"], explicit.record["state_sha256"])
        self.assertEqual(implicit.frame.state.to_json(), explicit.frame.state.to_json())

    def test_the_default_client_pool_is_the_committed_pool(self):
        for group in range(24):
            for view in (0, 1, 2):
                self.assertIn(sample_client_v4(group, view, "training"), TRAIN_CLIENTS_V4)
        self.assertIn(sample_client_v4(0, 0, "training", "v4b"),
                      tuple(TRAIN_CLIENTS_V4B))

    def test_group_bounds_follow_the_space(self):
        sample_case_v4(3071, 2, "training", EVAL_SEED)
        with self.assertRaises(ValueError):
            sample_case_v4(3072, 0, "training", EVAL_SEED)
        with self.assertRaises(ValueError):
            sample_case_v4(4096, 0, "training", EVAL_SEED)
        sample_case_v4(6911, 2, "training", EVAL_SEED, space="v4b")
        with self.assertRaises(ValueError):
            sample_case_v4(6912, 0, "training", EVAL_SEED, space="v4b")
        with self.assertRaises(ValueError):
            sample_case_v4(0, 0, "training", EVAL_SEED, space="v4c")


class AdmittedDrawTests(unittest.TestCase):
    def test_draws_are_deterministic_and_within_the_declared_ranges(self):
        cases = [sample_case_v4(group, view, "training", EVAL_SEED, space="v4b")
                 for group in (0, 1, 2, 5) for view in (0, 1, 2)]
        digests = set()
        for case in cases:
            record = case.record
            draw = record["appearance_draw"]
            self.assertEqual(record["space"], "v4b")
            self.assertEqual(record["corpus"], "v4b")
            for key in ("gamma", "contrast"):
                low, high = APPEARANCE_RANGES[key]
                self.assertGreaterEqual(draw[key], low)
                self.assertLessEqual(draw[key], high)
            self.assertGreaterEqual(draw["blur"], 0.0)
            self.assertLessEqual(draw["blur"], APPEARANCE_RANGES["blur"][1])
            self.assertGreaterEqual(draw["noise"], APPEARANCE_RANGES["noise"][0])
            self.assertLessEqual(draw["noise"], APPEARANCE_RANGES["noise"][1])
            self.assertGreaterEqual(draw["crop_fraction"], 0.0)
            self.assertLessEqual(draw["crop_fraction"], APPEARANCE_RANGES["crop_fraction"][1])
            low, high = APPEARANCE_RANGES["capture"]
            self.assertTrue(low <= draw["capture"] < high)
            self.assertEqual(len(draw["palette_pieces"]), len(PIECES))
            self.assertEqual(max(case.frame.image.size), record["capture_side"])
            repeat = sample_case_v4(record["group_index"], record["view"], "training",
                                    EVAL_SEED, space="v4b")
            self.assertEqual(record["image_pixels_sha256"], repeat.record["image_pixels_sha256"])
            self.assertEqual(record["state_sha256"], repeat.record["state_sha256"])
            digests.add(record["image_pixels_sha256"])
        self.assertEqual(len(digests), len(cases))

    def test_the_continuous_axes_emit_many_distinct_values(self):
        draws = [sample_case_v4(group, 0, "training", EVAL_SEED, space="v4b").record[
            "appearance_draw"] for group in range(24)]
        for key in ("gamma", "contrast", "capture", "noise"):
            self.assertGreaterEqual(len({draw[key] for draw in draws}),
                                    holdout_v4.CONTINUOUS_AXIS_MINIMUM, key)
        self.assertGreaterEqual(len({tuple(draw["palette_pieces"]) for draw in draws}),
                                holdout_v4.CONTINUOUS_AXIS_MINIMUM)


class CoverageDeclarationTests(unittest.TestCase):
    def test_the_admitted_space_exercises_aberration_and_the_edge_crop(self):
        # Both dimensions are carried by declared slot variants, not by a client.  The baseline
        # keys its variants on baseline client names, so without this the admitted space would
        # declare two dimensions it never exercises - a `corpus-v4-refused` defect.
        from corpus_audit_v4 import audit_v4

        report = audit_v4(EVAL_SEED, 4, ("training",), space="v4b")
        statuses = {row["id"]: row["status"]
                    for row in report["render_effects"]["dimensions"]}
        self.assertEqual(statuses["effect.aberration"], "covered")
        self.assertEqual(statuses["transform.crop"], "covered")
        variant_slots = {(row["group"], row["view"]) for row in report["samples"]}
        self.assertIn((3, 0), variant_slots)
        self.assertIn((1, 1), variant_slots)


class LabelIntegrityTests(unittest.TestCase):
    def test_a_colliding_resolved_ink_is_labelled_unknown(self):
        client = replace(TRAIN_CLIENTS_V4[0], palette_pieces=("#3366cc",) * len(PIECES),
                         palette_garbage="#3366cc")
        self.assertEqual(set(ink_aliases_v4(client)), set(PIECES))
        self.assertEqual(known_piece_types(client), ())
        world = simulate(424242, "dense", queue_length=4)
        rendered = render_case_v4(world, client, 7)
        known = [cell.semantic for row in rendered.state.board.rows for cell in row
                 if cell.occupied and cell.semantic not in (None, "G")]
        self.assertEqual(known, [])
        self.assertEqual(rendered.meta["identifiability"]["known_types"], [])
        self.assertGreater(rendered.meta["type_unknown_alias"], 0)
        self.assertEqual(rendered.state.queue.visibility, "cropped"
                         if "next" in rendered.meta["cropped_components"] else "visible")
        for item in rendered.state.queue.items:
            self.assertNotEqual(item.status, "observed")

    def test_a_crop_that_removes_the_next_panel_degrades_the_queue(self):
        client = replace(TRAIN_CLIENTS_V4[0], crop=True)  # web_clean_v4: next on the right
        world = simulate(97531, "dense", queue_length=4)
        rendered = render_case_v4(world, client, 11)
        cropped = rendered.meta["cropped_components"]
        self.assertIn("next", cropped)
        self.assertNotIn("hold", cropped)
        self.assertEqual(rendered.state.queue.visibility, "cropped")
        self.assertFalse(rendered.state.queue.end_observed)
        self.assertTrue(all(item.status == "unknown" for item in rendered.state.queue.items))
        self.assertEqual(rendered.state.decision, "needs_review")

    def test_every_cropped_panel_is_declared_and_never_claimed(self):
        checked = 0
        for group in (0, 3, 5, 9, 14, 21):
            for view in (0, 1, 2):
                case = sample_case_v4(group, view, "training", EVAL_SEED, space="v4b")
                meta = case.record["appearance"]
                if not meta["cropped_components"]:
                    continue
                checked += 1
                if "next" in meta["cropped_components"]:
                    self.assertEqual(case.record["decision"], "needs_review")
                    self.assertEqual(case.frame.state.queue.visibility, "cropped")
                if "hold" in meta["cropped_components"]:
                    self.assertEqual(case.frame.state.hold.status, "unknown")
                if "stats" in meta["cropped_components"]:
                    self.assertIsNotNone(meta["capture_crop"])
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
