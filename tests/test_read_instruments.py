"""The shared pixel planes, the run-based components, the upright shortcut and the two read tools."""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]

import clean_read_zoo as zoo
import read_snapshot as snapshot
from test_image_conditions import clean_scene
from tetris_vision import clean


def flood_boxes(mask):
    """Reference components: a plain flood fill, slow and obvious."""
    seen, boxes = np.zeros_like(mask), []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack, cells = [(y, x)], []
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            cells.append((cy, cx))
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if (0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1]
                        and mask[ny, nx] and not seen[ny, nx]):
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        ys, xs = zip(*cells)
        boxes.append([min(xs), min(ys), max(xs) + 1, max(ys) + 1])
    return boxes


class ComponentTests(unittest.TestCase):
    def test_run_components_match_a_flood_fill(self):
        rng = np.random.default_rng(242)
        for density in (0.1, 0.4, 0.6, 0.9):
            for shape in ((1, 9), (9, 1), (17, 23), (40, 31)):
                mask = rng.random(shape) < density
                with self.subTest(density=density, shape=shape):
                    self.assertEqual(sorted(clean._run_components(mask)), sorted(flood_boxes(mask)))

    def test_a_spiral_is_one_component_and_an_empty_mask_has_none(self):
        spiral = np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 1], [1, 1, 1, 0, 1],
                           [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]], dtype=bool)
        self.assertEqual(clean._run_components(spiral), [[0, 0, 5, 5]])
        self.assertEqual(clean._run_components(np.zeros((4, 4), dtype=bool)), [])


class PlaneTests(unittest.TestCase):
    def test_planes_equal_the_direct_formulas(self):
        array = np.random.default_rng(7).integers(0, 256, (31, 27, 3)).astype(np.float32)
        planes = clean._Planes(array)
        np.testing.assert_array_equal(planes.lum, array.mean(2))
        np.testing.assert_array_equal(planes.mx, array.max(2))
        np.testing.assert_array_equal(planes.mn, array.min(2))
        np.testing.assert_array_equal(planes.dx[:, :-1], np.abs(np.diff(array.mean(2), axis=1)))
        np.testing.assert_array_equal(planes.dy[:-1], np.abs(np.diff(array.mean(2), axis=0)))
        self.assertFalse(planes.dx[:, -1].any() or planes.dy[-1].any())

    def test_a_read_leaves_no_planes_behind(self):
        clean.read_clean(clean_scene())
        self.assertIsNone(getattr(clean._READ, "planes", None))

    def test_reads_do_not_depend_on_what_was_read_before(self):
        first = clean.read_clean(clean_scene())[0]
        clean.read_clean(Image.new("RGB", (300, 300), (40, 90, 30)))
        self.assertEqual(clean.read_clean(clean_scene())[0], first)


class UprightTests(unittest.TestCase):
    def test_the_shortcut_and_the_full_sweep_agree(self):
        scene = clean_scene()
        fill = scene.getpixel((0, 0))
        kept = clean.SKEW_UPRIGHT
        try:
            for turn in (0.0, 0.4, 2.0, -3.0):
                array = clean._rgb(scene.rotate(turn, resample=Image.BILINEAR, fillcolor=fill))
                clean.SKEW_UPRIGHT = kept
                quick = clean._skew_search(array)["angle"]
                clean.SKEW_UPRIGHT = -1.0
                with self.subTest(turn=turn):
                    self.assertEqual(quick, clean._skew_search(array)["angle"])
        finally:
            clean.SKEW_UPRIGHT = kept


class SnapshotTests(unittest.TestCase):
    @staticmethod
    def report(*rows):
        return {"clean_py_sha256": "x", "records": [
            {"key": key, "transform": "identity", "split": "dev", "exact": exact, "missed": [],
             "read": {"queue": queue, "confidence": confidence}} for key, exact, queue, confidence in rows]}

    def test_every_changed_field_is_listed_even_when_the_score_is_equal(self):
        before = self.report(("a/1", True, "T", 0.9), ("a/2", True, "L", 0.9), ("b/3", False, "S", 0.1))
        after = self.report(("a/1", True, "T", 0.8), ("a/2", False, "J", 0.9), ("b/3", True, "Z", 0.1))
        result = snapshot.difference(before, after)
        self.assertEqual([(c["key"], c["fields"]) for c in result["changes"]],
                         [("a/1", ["confidence"]), ("a/2", ["queue"]), ("b/3", ["queue"])])
        self.assertEqual((result["gained"], result["lost"]), (["b/3"], ["a/2"]))
        self.assertEqual(snapshot.difference(before, before)["changed"], 0)

    def test_different_populations_are_refused(self):
        with self.assertRaises(SystemExit):
            snapshot.difference(self.report(("a", True, "T", 1)), self.report(("b", True, "T", 1)))


    def test_the_summary_leaves_out_opened_frames_diagnostics_and_dev(self):
        def row(frame, transform, exact, admitted=False, split="held"):
            return {"key": f"corpus/{frame}/{transform}", "transform": transform, "split": split,
                    "exact": exact, "read": {"confidence": {"in_envelope": admitted}}}

        report = {"records": [row("a", "identity", True), row("a", "jpeg-85", False, True),
                              row("a", "window-wallpaper", False), row("b", "jpeg-85", True, True),
                              row("c", "jpeg-85", True, split="dev")]}
        whole = snapshot.held_summary(report)
        self.assertEqual((whole["variants"], whole["admitted"], whole["frames"]), ([1, 2], [1, 2], 2))
        part = snapshot.held_summary(report, ["a"])
        self.assertEqual((part["variants"], part["admitted"], part["frames"]), ([1, 1], [0, 1], 1))


class ZooTests(unittest.TestCase):
    def test_a_render_is_upright_reproducible_and_scored_against_its_own_state(self):
        client, world, rendered = zoo.draw("training", "web_clean_v4", 0)
        self.assertEqual((client.rotate, client.perspective, client.blur, client.noise, client.effects),
                         (0.0, 0.0, 0.0, 0.0, ()))
        self.assertEqual(rendered.image.tobytes(),
                         zoo.draw("training", "web_clean_v4", 0)[2].image.tobytes())
        read = clean.read_clean(rendered.image)[0]
        fields, wrong, _ = zoo.score(client, world, rendered.state, read)
        self.assertEqual(set(fields) <= set(zoo.FIELDS), True)
        self.assertEqual(fields["board"], not wrong)

    def test_every_client_of_every_split_can_be_drawn_without_resampling(self):
        for split in ("training", "development", "audit"):
            for name, client in zoo.clients(split).items():
                with self.subTest(client=name):
                    image = zoo.draw(split, name, 0)[2].image
                    self.assertEqual(image.size,
                                     tuple(zoo.render_v4._layout(zoo.undistorted(client)).canvas))

    def test_no_layout_is_enlarged_past_its_own_picture(self):
        for split in ("training", "development", "audit"):
            for name, client in zoo.clients(split).items():
                layout = zoo.render_v4._layout(zoo.undistorted(client))
                with self.subTest(client=name):
                    self.assertLessEqual(layout.board[3], layout.canvas[1])
                    self.assertFalse([name for name, box in layout.touch
                                      if box[0] < layout.board[2] and box[2] > layout.board[0]
                                      and box[1] < layout.board[3] and box[3] > layout.board[1]])

    def test_another_source_tree_reads_with_all_its_own_modules(self):
        # Until EXP-258 only clean.py came from the other tree; its second reader came from here.
        import tempfile
        from tetris_vision import clean
        folder = Path(tempfile.mkdtemp()) / "tetris_vision"
        folder.mkdir()
        (folder / "__init__.py").write_text("")
        (folder / "clean_open.py").write_text("NAME = 'other'\n")
        (folder / "clean.py").write_text(
            "def read_clean(image):\n    from .clean_open import NAME\n    return NAME, {}\n")
        kept, modules = clean.read_clean, set(sys.modules)
        try:
            zoo._use_parser(folder.parent)
            self.assertEqual(clean.read_clean(None)[0], "other")
        finally:
            clean.read_clean = kept
            for name in set(sys.modules) - modules:
                del sys.modules[name]

    def test_the_scored_only_splits_share_no_client_with_training(self):
        seen = set(zoo.clients("training"))
        for split in ("development", "audit"):
            self.assertFalse(seen & set(zoo.clients(split)))



class ScorecardTests(unittest.TestCase):
    def test_the_scorecard_runs_under_both_label_keys(self):
        """V-512: a switch that no test ran stopped the scorecard in a deciding run."""
        import contextlib
        import io
        import json
        import tempfile

        import real_screenshot_scorecard as scorecard
        for switch, applied in (((), True), (("--as-labelled",), False)):
            with self.subTest(applied=applied), tempfile.TemporaryDirectory() as folder:
                report = Path(folder) / "report.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    scorecard.main(["--fixtures", "diagram-r1", "--quiet", "--report", str(report), *switch])
                document = json.loads(report.read_text(encoding="utf-8"))
                self.assertEqual(document["population"]["total_frames"], 1)
                self.assertEqual(document["population"]["label_corrections"]["applied"], applied)


if __name__ == "__main__":
    unittest.main()
