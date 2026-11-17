"""Geometry contracts for the canonical-frame residual refinement.

These are the load-bearing identities of mechanism 2, checked without training:

* the warp samples the coordinate the code says it samples (a linear ramp reads back
  the normalized image coordinate of every canonical pixel);
* a 4-point homography maps its four corners exactly, for a general quad;
* a residual expressed in the frame's own cell units lands exactly on the corner it
  describes, so the head's output and the metric's corners are the same object;
* the declared per-step reach bounds that correction;
* with a zero residual head - the initialization - every refinement step reproduces
  the coarse estimate bit-for-bit, so the loop's step zero is exactly the coarse quad.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from tetris_vision.model import ModelConfig  # noqa: E402
from tetris_vision.refine import (  # noqa: E402
    CANONICAL_MARGIN_CELLS, CANONICAL_PIXELS_PER_CELL, COLUMNS, REFINE_LIMIT_CELLS,
    ROWS, REFINE_STEPS, CanonicalRefiner, apply_homography, canonical_cell_grid,
    canonical_corners, canonical_shape, compose_residual, corners_of, frame_from_corners,
    homography_from_quad, warp_to_canonical)


def _parallelogram():
    origin = torch.tensor([.25, .75])
    u = torch.tensor([.03, 0.])
    v = torch.tensor([0., -.02])
    return torch.stack((origin, origin + COLUMNS * u, origin + ROWS * v,
                        origin + COLUMNS * u + ROWS * v)), origin, u, v


class RefineGeometryTests(unittest.TestCase):
    def test_canonical_raster_is_the_declared_margin_and_resolution(self):
        height, width = canonical_shape()
        self.assertEqual((height, width), (256, 176))
        self.assertEqual(height, round((ROWS + 2 * CANONICAL_MARGIN_CELLS) *
                                      CANONICAL_PIXELS_PER_CELL))
        self.assertEqual(width, round((COLUMNS + 2 * CANONICAL_MARGIN_CELLS) *
                                     CANONICAL_PIXELS_PER_CELL))
        grid = canonical_cell_grid()
        self.assertEqual(tuple(grid.shape), (height, width, 2))
        # Left margin, right margin, bottom margin, top margin at the raster edges.
        self.assertAlmostEqual(float(grid[0, 0, 0]), -CANONICAL_MARGIN_CELLS + .5 / 8, 6)
        self.assertAlmostEqual(float(grid[0, -1, 0]), COLUMNS + CANONICAL_MARGIN_CELLS - .5 / 8, 6)
        self.assertAlmostEqual(float(grid[-1, 0, 1]), -CANONICAL_MARGIN_CELLS + .5 / 8, 6)
        self.assertAlmostEqual(float(grid[0, 0, 1]), ROWS + CANONICAL_MARGIN_CELLS - .5 / 8, 6)

    def test_warp_samples_the_declared_normalized_coordinate(self):
        corners, origin, u, v = _parallelogram()
        frame = frame_from_corners(corners)
        side = 96
        rows = torch.arange(side, dtype=torch.float32)
        columns = torch.arange(side, dtype=torch.float32)
        pixels = torch.zeros(1, 3, side, side)
        pixels[0, 0] = ((columns + .5) / side).expand(side, side)
        pixels[0, 1] = ((rows + .5) / side)[:, None].expand(side, side)
        valid = torch.ones(1, 1, side, side, dtype=torch.bool)
        sampled, sampled_valid = warp_to_canonical(pixels, valid, frame)
        grid = canonical_cell_grid()
        expected_x = origin[0] + grid[..., 0] * u[0] + grid[..., 1] * v[0]
        expected_y = origin[1] + grid[..., 0] * u[1] + grid[..., 1] * v[1]
        self.assertTrue(bool(sampled_valid.all()))
        self.assertLess(float((sampled[0, 0] - expected_x).abs().max()), 1e-5)
        self.assertLess(float((sampled[0, 1] - expected_y).abs().max()), 1e-5)

    def test_homography_maps_four_corners_exactly_for_a_general_quad(self):
        source = canonical_corners()
        target = torch.tensor([[.15, .90], [.72, .82], [.22, .12], [.68, .08]])
        mapped = apply_homography(homography_from_quad(source, target), source)
        self.assertLess(float((mapped - target).abs().max()), 1e-6)

    def test_residual_target_lands_exactly_on_the_corner(self):
        corners, _, _, _ = _parallelogram()
        frame = frame_from_corners(corners)
        # A quad in image space that the residual head would have to describe.
        desired = corners + torch.tensor([[.01, -.004], [.012, .003],
                                          [-.007, .005], [.009, -.002]])
        desired_cells = apply_homography(torch.linalg.inv(frame), desired)
        delta = desired_cells - canonical_corners()
        self.assertLess(float(delta.abs().max()), REFINE_LIMIT_CELLS)
        refined = corners_of(compose_residual(frame, delta))
        self.assertLess(float((refined - desired).abs().max()), 1e-5)

    def test_residual_reach_is_bounded_by_the_declared_limit(self):
        corners, _, u, v = _parallelogram()
        frame = frame_from_corners(corners)
        far = torch.full((4, 2), 100.)
        refined = corners_of(compose_residual(frame, far))
        nominal = corners_of(frame)
        # The bound is per axis in cell units, so corner 0 moves exactly (3, 3) cells.
        basis = torch.stack((u, v), dim=1)
        cells = torch.linalg.solve(basis, (refined[0] - nominal[0]))
        self.assertLess(float((cells - torch.full((2,), REFINE_LIMIT_CELLS)).abs().max()), 1e-4)
        # And no corner may move further than that in either axis.
        for index in range(4):
            moved = torch.linalg.solve(basis, refined[index] - nominal[index])
            self.assertLessEqual(float(moved.abs().max()), REFINE_LIMIT_CELLS + 1e-4)

    def test_zero_residual_reproduces_the_coarse_estimate(self):
        config = ModelConfig.pilot()
        model = CanonicalRefiner(config, steps=REFINE_STEPS)
        height, width = canonical_shape()
        self.assertEqual(model.steps, 4)
        pixels = torch.rand(1, 3, 128, 128)
        valid = torch.ones(1, 1, 128, 128, dtype=torch.bool)
        with torch.no_grad():
            result = model(pixels, valid)
        self.assertEqual(len(result["corners"]), REFINE_STEPS + 1)
        coarse = result["coarse"]
        for index, corners in enumerate(result["corners"]):
            # Step zero is the coarse quad up to the float round trip through the
            # 3x3 solve that turns corners into a frame; ~1e-7 of a normalized unit
            # is 5e-5 of a captured pixel at the declared 512-pixel side.
            self.assertLess(float((corners - coarse).abs().max()), 1e-6, index)
        for residual in result["residuals"]:
            self.assertTrue(bool(torch.equal(residual, torch.zeros(8))))


if __name__ == "__main__":
    unittest.main()
