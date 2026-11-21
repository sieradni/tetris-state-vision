"""The reader's 10 px label floor must admit the training stream too (V-236, V-237).

EXP-021's third segment died because step `928` drew `handheld_light_v4` at `9.988` prepared pixels,
where `targets_for` marks no known cell and the trainer refuses the case. These tests pin the finding
to the committed scan artifact, pin the corrected step mapping and its bound, and pin that the frozen
source catalogue now covers the samplers that choose the drawing. They render a handful of cases;
they do not train and they make no timing claim.
"""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import m2_curriculum  # noqa: E402
import reader_trial_read as trial  # noqa: E402
import source_snapshot  # noqa: E402
from tetris_vision.losses import READ_CELL_FLOOR_PX  # noqa: E402

SEED = 20261026
EVIDENCE = ROOT/"docs"/"evidence"/"exp022-training-floor"
REFUSED_STEP = 928


def case_at(step):
    return m2_curriculum.training_case(step, SEED, curriculum="stream-v1", component_capacity=0,
                                       profile_square=False, max_side=512, corpus="v4b")


def raw_draw(step):
    return m2_curriculum.sample_for(*m2_curriculum.training_spec(step), "training", SEED,
                                    corpus="v4b")


class FloorTests(unittest.TestCase):
    def test_the_floor_is_one_number(self):
        self.assertEqual(READ_CELL_FLOOR_PX, 10)
        self.assertEqual(trial.READ_CELL_FLOOR_PX, READ_CELL_FLOOR_PX)

    def test_the_committed_scan_finds_exactly_one_refused_drawing(self):
        scan = json.loads((EVIDENCE/"scan.json").read_text(encoding="utf-8"))
        self.assertEqual(scan["status"], "scanned")
        self.assertEqual(scan["steps"], 1024)
        self.assertEqual(scan["sub_floor_count"], 1)
        self.assertEqual(scan["first_sub_floor_step"], REFUSED_STEP)
        refused, = scan["sub_floor"]
        self.assertEqual(refused["client"], "handheld_light_v4")
        self.assertLess(refused["effective_cell"], READ_CELL_FLOOR_PX)
        self.assertEqual(refused["known_cells"], 0)
        self.assertTrue(scan["sub_floor_all_unknown"])
        self.assertTrue(scan["control_all_known"])

    def test_the_sampler_still_draws_that_case_at_its_own_position(self):
        drawing = raw_draw(REFUSED_STEP)
        self.assertLess(drawing.record["appearance"]["effective_cell"], READ_CELL_FLOOR_PX)
        self.assertEqual(drawing.record["client"], "handheld_light_v4")

    def test_the_step_mapping_admits_only_readable_drawings(self):
        for step in (1, 128, 512, 896, 927, 928, 929, 960, 1024):
            with self.subTest(step=step):
                band = case_at(step).record["appearance"]["effective_cell"]
                self.assertGreaterEqual(band, READ_CELL_FLOOR_PX)

    def test_the_refused_step_is_served_by_the_next_position(self):
        refused = raw_draw(REFUSED_STEP)
        next_position = raw_draw(REFUSED_STEP + 1)
        self.assertNotEqual(refused.record["sample_id"], next_position.record["sample_id"])
        self.assertEqual(case_at(REFUSED_STEP).record["sample_id"],
                         next_position.record["sample_id"])
        # The skip is not cumulative: the following step keeps its own drawing, so that drawing is
        # trained twice and every later position is unchanged.
        self.assertEqual(case_at(REFUSED_STEP + 1).record["sample_id"],
                         next_position.record["sample_id"])

    def test_positions_before_the_refusal_are_unchanged(self):
        for step in (1, 127, 512, 927):
            with self.subTest(step=step):
                self.assertEqual(case_at(step).record, raw_draw(step).record)

    def test_the_walk_is_bounded_and_fails_loudly(self):
        fake = mock.Mock()
        fake.record = {"appearance": {"effective_cell": READ_CELL_FLOOR_PX - .001}}
        with mock.patch.object(m2_curriculum, "sample_for", return_value=fake):
            with self.assertRaisesRegex(ValueError, "skipped more than 64"):
                case_at(1)

    def test_the_frozen_catalogue_covers_the_samplers_that_choose_the_drawing(self):
        for name in ("m2_stream_v4.py", "m2_stream_v3.py", "m2_stream_data.py"):
            with self.subTest(name=name):
                self.assertIn(name, source_snapshot.SCRIPTS)


if __name__ == "__main__":
    unittest.main()
