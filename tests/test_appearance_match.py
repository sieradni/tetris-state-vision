"""Contracts for the EXP-007 matched-appearance instrument.

Three claims must hold before any corner number is read: the photometric fit absorbs tone and
contrast rather than geometry (a pure gain/bias mismatch is fitted away, and the gain clamp keeps
the loss from collapsing to a constant), the softening pass attenuates a pixel-scale pattern while
leaving a cell-sized edge standing, and the search on that objective still finds the geometry it was
shown on a capture whose true lattice is known by construction - while a geometry-blind template
still carries nothing.
"""

import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tests.test_quad_refine import SIZE, base_frame, capture_from, template  # noqa: E402
from tetris_vision.appearance_match import (GAIN_BOUNDS, SOFTEN_SIGMA_CANONICAL_PX,  # noqa: E402
                                            matched_error, matched_residual, photometric_fit,
                                            search, soften)
from tetris_vision.family_search import LEVELS  # noqa: E402
from tetris_vision.quad_refine import corner_errors_cells, frame_from_cells, start_cells  # noqa: E402
from tetris_vision.refine import apply_homography, canonical_corners  # noqa: E402

FAST = ((4, 40, 0.5), (1, 40, 0.05))
BOARD = torch.ones(6, 6, dtype=torch.bool)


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


class PhotometricTests(unittest.TestCase):
    def test_a_pure_gain_and_bias_mismatch_is_fitted_away(self):
        torch.manual_seed(7)
        target = torch.rand(1, 3, 6, 6)
        sampled = (target - 0.10) / 0.80
        before = float((sampled - target).abs()[0].mean())
        after, gain, bias = matched_error(sampled, target, BOARD, 1.0)
        self.assertLess(float(after), 1e-4, float(after))
        self.assertGreater(before, 0.05)
        self.assertTrue(torch.allclose(gain, torch.full((3,), 0.80), atol=2e-2), gain)
        self.assertTrue(torch.allclose(bias, torch.full((3,), 0.10), atol=2e-2), bias)

    def test_the_gain_is_clamped_so_the_loss_cannot_collapse(self):
        torch.manual_seed(11)
        target = torch.rand(1, 3, 6, 6) * 0.8 + 0.1
        sampled = target * 0.1
        value, gain, _ = matched_error(sampled, target, BOARD, 1.0)
        self.assertTrue(bool(torch.all(gain <= GAIN_BOUNDS[1])), gain)
        self.assertTrue(bool(torch.all(gain >= GAIN_BOUNDS[0] - 1e-6)), gain)
        self.assertGreater(float(value), 1e-3, "a clamped gain must leave a real residual")

    def test_the_fit_is_least_squares_over_the_masked_board_only(self):
        sampled = torch.zeros(1, 1, 6, 6)
        target = torch.zeros(1, 1, 6, 6)
        sampled[..., 0, 0] = 5.0
        target[..., 0, 0] = 5.0
        mask = torch.zeros(6, 6, dtype=torch.bool)
        mask[1:5, 1:5] = True
        gain, bias = photometric_fit(sampled, target, mask)
        # A masked-in population with no variance cannot support a gain, so the declared clamp
        # holds it at its floor and the bias follows: the fit never sees the excluded corner.
        self.assertAlmostEqual(float(gain[0]), GAIN_BOUNDS[0], places=6)
        self.assertAlmostEqual(float(bias[0]), 0.0, places=6)
        self.assertEqual(tuple(mask.shape), (6, 6))


class SofteningTests(unittest.TestCase):
    def test_the_softening_attenuates_a_pixel_scale_pattern(self):
        checker = torch.zeros(1, 1, 8, 8)
        checker[..., ::2, ::2] = 1.0
        checker[..., 1::2, 1::2] = 1.0
        before = float(checker.std())
        after = float(soften(checker, 1.0).std())
        self.assertLess(after, before * 0.5, (before, after))

    def test_the_softening_keeps_a_cell_sized_edge_standing(self):
        step = torch.zeros(1, 1, 16, 16)
        step[..., :, 8:] = 1.0
        softened = soften(step, 1.0)
        contrast = float(softened[0, 0, 8, 8] - softened[0, 0, 8, 7])
        self.assertGreater(contrast, 0.25, contrast)
        self.assertLess(contrast, 1.0)
        # The declared sigma is a fraction of the eight canonical pixels that make up a cell.
        self.assertLess(SOFTEN_SIGMA_CANONICAL_PX, 8.0 / 2.0)
        self.assertLessEqual(SOFTEN_SIGMA_CANONICAL_PX, 1.0)


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raster = template()
        cls.base = base_frame()
        cls.capture = capture_from(cls.raster, cls.base, *SIZE)

    def test_the_matched_search_recovers_the_geometry_it_was_shown(self):
        result = search(self.capture, start_corners(), self.raster, levels=FAST)
        errors = corner_errors_cells(result["frame"], self.base, 13.0, SIZE)
        self.assertLess(max(errors), 0.5, errors)

    def test_the_matched_floor_at_the_truth_is_below_the_start(self):
        truth, _, _ = matched_residual(self.capture, self.raster, truth_corners())
        onset, _, _ = matched_residual(self.capture, self.raster, start_corners())
        self.assertLess(truth, onset, (truth, onset))

    def test_a_geometry_blind_template_does_not_carry_the_answer(self):
        blind = self.raster.mean(dim=(2, 3), keepdim=True).expand_as(self.raster).contiguous()
        result = search(self.capture, start_corners(), blind, levels=FAST)
        errors = corner_errors_cells(result["frame"], self.base, 13.0, SIZE)
        self.assertGreater(max(errors), 0.25)

    def test_the_search_reports_its_nuisance_and_its_budget(self):
        result = search(self.capture, start_corners(), self.raster, levels=FAST)
        self.assertEqual(result["levels"], [list(level) for level in FAST])
        self.assertNotEqual([list(level) for level in FAST], [list(level) for level in LEVELS])
        for gain in result["gain"]:
            self.assertGreaterEqual(gain, GAIN_BOUNDS[0] - 1e-6)
            self.assertLessEqual(gain, GAIN_BOUNDS[1] + 1e-6)
        self.assertTrue(all(math.isfinite(value) for value in result["bias"]))
        self.assertGreater(result["warps"], 0)
        self.assertGreater(len(result["trace"]), 0)
        self.assertEqual(len(result["sieve"]), 9)
        self.assertEqual(set(result["box_bindings"]), {"centre", "rotation", "scale"})


if __name__ == "__main__":
    unittest.main()
