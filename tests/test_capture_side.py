"""Capture-side representation plumbing; no training or accuracy claim."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m2_curriculum import replay_case, sample_for
from m2_stream_data import sample_case
from m2_stream_v3 import sample_case_v3
from m2_stream_v4 import sample_case_v4
from tetris_vision.losses import targets_for
from tetris_vision.preprocess import prepare_image


class FinalCaptureResizeTests(unittest.TestCase):
    """The v3 final-capture path must resize through the module, not the instance (V-262)."""

    def test_a_v3_render_larger_than_the_capture_side_is_resized_with_its_lattice(self):
        case = sample_case_v3(0, 0, "training", 20261026, final_capture=True, max_side=64)
        self.assertLessEqual(max(case.frame.image.size), 64)
        self.assertIsNotNone(case.frame.state.board.lattice)
        self.assertEqual(case.record["capture_max_side"], 64)



class NativeCaptureTests(unittest.TestCase):
    """V-261's repair: a v4 client is drawn at the model side, so the capacity lever can train on v4."""

    SLOTS = ((0, 0), (0, 1), (1, 0), (3, 2), (8, 1), (15, 2))

    def case(self, group, view, side=512):
        return sample_for(group, view, "training", 20261026, component_capacity=64,
                          corpus="v4m", max_side=side, native_capture=True)

    def test_every_slot_is_drawn_inside_the_declared_side(self):
        for group, view in self.SLOTS:
            case = self.case(group, view)
            self.assertLessEqual(max(case.frame.image.size), 512, (group, view))
            native = case.record["native_capture"]
            self.assertEqual(native["mode"], "v4-native-redraw")
            self.assertEqual(native["side"], 512)

    def test_the_prepared_pixels_are_the_drawn_pixels(self):
        for group, view in self.SLOTS:
            prepared = prepare_image(self.case(group, view).frame.image, max_side=512)
            self.assertEqual(prepared.source_size, prepared.resized_size, (group, view))
            self.assertTrue(bool(prepared.valid[:, :prepared.resized_size[1],
                                              :prepared.resized_size[0]].all()), (group, view))

    def test_capacity_targets_admit_the_native_capture(self):
        for group, view in self.SLOTS:
            case = self.case(group, view)
            prepared = prepare_image(case.frame.image, max_side=512)
            target = targets_for(case.frame.state, prepared, component_capacity=64)
            self.assertGreater(int(target["known"].sum()), 0, (group, view))

    def test_the_policy_is_deterministic_and_records_its_redraw(self):
        first, second = self.case(3, 2), self.case(3, 2)
        self.assertEqual(first.record["image_pixels_sha256"], second.record["image_pixels_sha256"])
        native = first.record["native_capture"]
        self.assertGreaterEqual(native["attempts"], 1)
        self.assertLessEqual(native["cell"], native["source_cell"])

    def test_the_policy_is_off_by_default(self):
        case = sample_case_v4(3, 2, "training", 20261026, space="v4b")
        self.assertIsNone(case.record["native_capture"])
        self.assertGreater(max(case.frame.image.size), 512)


class CaptureSideTests(unittest.TestCase):
    def test_capture_side_is_recorded_and_changes_only_the_model_frame(self):
        coarse = sample_case(0, 0, "training", 20261026, final_capture=True)
        finer = sample_case(0, 0, "training", 20261026, final_capture=True, max_side=640)
        self.assertEqual(coarse.record["capture_max_side"], 512)
        self.assertEqual(finer.record["capture_max_side"], 640)
        self.assertEqual(max(coarse.frame.image.size), 512)
        self.assertEqual(max(finer.frame.image.size), 640)
        self.assertNotEqual(coarse.record["image_pixels_sha256"], finer.record["image_pixels_sha256"])
        self.assertEqual(coarse.record["sample_id"], finer.record["sample_id"])
        self.assertEqual(coarse.record["group_id"], finer.record["group_id"])
        self.assertEqual(coarse.record["layout"], finer.record["layout"])

    def test_recorded_capture_side_replays_byte_identically_and_refuses_another_side(self):
        for side in (512, 640):
            case = sample_case(3, 1, "training", 20261026, final_capture=True, max_side=side)
            record = json.loads(json.dumps(case.record))
            replayed = replay_case(record, split="training", component_capacity=64, max_side=side)
            self.assertEqual(json.loads(json.dumps(replayed.record)), record)
        with self.assertRaises(ValueError):
            replay_case(record, split="training", component_capacity=64, max_side=512)

    def test_capture_side_is_bounded(self):
        for side in (0, 32, 63, 1537, 2048):
            with self.assertRaises(ValueError):
                sample_case(0, 0, "training", 20261026, final_capture=True, max_side=side)


if __name__ == "__main__":
    unittest.main()
