"""Contracts for the EXP-008 blur-continuation instrument and its path reading.

Before any corner number is read, three things must hold: the declared sigma schedule sharpens
monotonically and ends at exactly EXP-007's fixed sigma (so the comparison between the two
experiments is about the continuation and nothing else), the path reading is defined through both of
its ends and reports an undefined barrier rather than a number when the start is not above the truth,
and the continuation search still finds the geometry it was shown while a geometry-blind template
still carries nothing.
"""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tests.test_quad_refine import SIZE, base_frame, capture_from, template  # noqa: E402
from tetris_vision.appearance_match import GAIN_BOUNDS, SOFTEN_SIGMA_CANONICAL_PX  # noqa: E402
from tetris_vision.blur_continuation import (PATH_SAMPLES, PATH_TRUTH_TOLERANCE,  # noqa: E402
                                             SIGMA_SCHEDULE_CELLS, path_reading, search,
                                             sigma_samples, truth_is_path_minimum)
from tetris_vision.family_search import LEVELS  # noqa: E402
from tetris_vision.quad_refine import corner_errors_cells, frame_from_cells, start_cells  # noqa: E402
from tetris_vision.refine import (CANONICAL_PIXELS_PER_CELL, apply_homography,  # noqa: E402
                                  canonical_corners)

FAST = ((4, 40, 0.5), (1, 40, 0.05))
FAST_SIGMAS = (0.25, 0.125)


def start_corners(base=None, size=SIZE):
    base = base_frame() if base is None else base
    frame = frame_from_cells(start_cells(dtype=torch.float32), base)
    width, height = size
    return apply_homography(frame, canonical_corners()) * torch.tensor(
        [float(width), float(height)])


def truth_corners(base=None, size=SIZE):
    base = base_frame() if base is None else base
    width, height = size
    return apply_homography(base, canonical_corners()) * torch.tensor(
        [float(width), float(height)])


class ScheduleTests(unittest.TestCase):
    def test_the_schedule_sharpens_and_ends_at_exp007s_sigma(self):
        self.assertEqual(SIGMA_SCHEDULE_CELLS, (1.0, 0.5, 0.25, 0.125))
        for coarser, finer in zip(SIGMA_SCHEDULE_CELLS, SIGMA_SCHEDULE_CELLS[1:]):
            self.assertGreater(coarser, finer)
        self.assertEqual(len(SIGMA_SCHEDULE_CELLS), len(LEVELS))
        # The terminal objective must be the one EXP-007 optimised: 0.125 cell = 1.0 canonical px.
        self.assertAlmostEqual(SIGMA_SCHEDULE_CELLS[-1] * CANONICAL_PIXELS_PER_CELL,
                               SOFTEN_SIGMA_CANONICAL_PX, places=12)

    def test_sigma_samples_follows_the_declared_conversion(self):
        for decimation, sigma in zip((16, 8, 4, 1), SIGMA_SCHEDULE_CELLS):
            expected = sigma * CANONICAL_PIXELS_PER_CELL / decimation
            self.assertAlmostEqual(sigma_samples(decimation, sigma), expected, places=12)
        self.assertAlmostEqual(sigma_samples(16, 1.0), 0.5, places=12)
        self.assertAlmostEqual(sigma_samples(1, 0.125), 1.0, places=12)


class PathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raster = template()
        cls.base = base_frame()
        cls.capture = capture_from(cls.raster, cls.base, *SIZE)

    def test_the_path_is_defined_through_both_of_its_ends(self):
        reading = path_reading(self.capture, self.raster, start_corners(), truth_corners())
        self.assertEqual(reading["samples"], PATH_SAMPLES)
        self.assertEqual(len(reading["residual"]), PATH_SAMPLES)
        self.assertTrue(reading["gap_positive"])
        self.assertIsNotNone(reading["barrier"])
        self.assertGreater(reading["residual"][0], reading["residual"][-1])
        # The fixture's truth end wins its own path to within a thousandth of the start-to-truth gap,
        # so the declared tolerance counts it as the path minimum even though the strict argmin sits
        # one sample earlier. That condition is asserted directly, not through a fixture index.
        self.assertTrue(reading["truth_is_path_minimum"])
        values = reading["residual"]
        gap = values[0] - values[-1]
        self.assertLess(min(values) - values[-1], PATH_TRUTH_TOLERANCE * gap)
        self.assertLessEqual(reading["minima"], 1)
        self.assertGreaterEqual(reading["barrier"], 1.0 - 1e-9)

    def test_a_reversed_path_has_no_barrier_and_no_minimum_at_its_end(self):
        reading = path_reading(self.capture, self.raster, truth_corners(), start_corners())
        self.assertFalse(reading["gap_positive"])
        self.assertIsNone(reading["barrier"])
        self.assertFalse(reading["truth_is_path_minimum"])

    def test_the_minimum_rule_is_the_declared_tolerance(self):
        # Monotone descent: the truth end is the minimum.
        self.assertTrue(truth_is_path_minimum([1.0, 0.6, 0.3, 0.1]))
        # An interior sample beating the truth by half a percent of the gap is the same basin.
        self.assertTrue(truth_is_path_minimum([1.0, 0.6, 0.0955, 0.1]))
        # Five percent is a different basin: reported as not the truth's minimum.
        self.assertFalse(truth_is_path_minimum([1.0, 0.6, 0.055, 0.1]))
        # A start below the truth has no gap and no minimum at its end.
        self.assertFalse(truth_is_path_minimum([0.1, 0.2, 0.3]))

    def test_a_degenerate_path_is_refused(self):
        with self.assertRaises(ValueError):
            path_reading(self.capture, self.raster, start_corners(), truth_corners(), samples=2)


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raster = template()
        cls.base = base_frame()
        cls.capture = capture_from(cls.raster, cls.base, *SIZE)

    def test_the_continuation_recovers_the_geometry_it_was_shown(self):
        result = search(self.capture, start_corners(), self.raster, levels=FAST,
                        sigmas=FAST_SIGMAS)
        errors = corner_errors_cells(result["frame"], self.base, 13.0, SIZE)
        self.assertLess(max(errors), 0.5, errors)

    def test_a_geometry_blind_template_does_not_carry_the_answer(self):
        blind = self.raster.mean(dim=(2, 3), keepdim=True).expand_as(self.raster).contiguous()
        result = search(self.capture, start_corners(), blind, levels=FAST, sigmas=FAST_SIGMAS)
        errors = corner_errors_cells(result["frame"], self.base, 13.0, SIZE)
        self.assertGreater(max(errors), 0.25)

    def test_the_search_reports_the_schedule_it_actually_ran(self):
        result = search(self.capture, start_corners(), self.raster, levels=FAST,
                        sigmas=FAST_SIGMAS)
        self.assertEqual(result["levels"], [list(level) for level in FAST])
        self.assertEqual(result["sigmas_cells"], list(FAST_SIGMAS))
        # Guard the V-203 class of slip: the shortened test schedule must not be mistaken for the
        # declared one, and the declared one must differ from it.
        self.assertNotEqual(tuple(result["sigmas_cells"]), tuple(SIGMA_SCHEDULE_CELLS))
        for gain in result["gain"]:
            self.assertGreaterEqual(gain, GAIN_BOUNDS[0] - 1e-6)
            self.assertLessEqual(gain, GAIN_BOUNDS[1] + 1e-6)
        self.assertGreater(result["warps"], 0)
        self.assertEqual(len(result["sieve"]), 9)
        self.assertEqual(set(result["box_bindings"]), {"centre", "rotation", "scale"})

    def test_a_schedule_must_match_its_levels(self):
        with self.assertRaises(ValueError):
            search(self.capture, start_corners(), self.raster, levels=FAST, sigmas=(1.0,))


if __name__ == "__main__":
    unittest.main()
