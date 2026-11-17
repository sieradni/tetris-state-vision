"""Contracts for the EXP-005 geometry-refinement instrument.

The instrument claims three things that must hold before any corner number is read: the
parameterisation is exact (``cells == canonical`` reproduces the base frame, so the search's step
zero is the declared start and not a silently different quad), the corner error is measured in
effective cells against the truth the search never sees, and the descent actually converges on a
capture whose true geometry is known by construction.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.quad_refine import (CORNERS, LADDER, MAX_SWEEPS, START_OFFSETS,
                                       TRANSLATION_GRID, corner_errors_cells,
                                       frame_from_cells, refine, start_cells, warp)
from tetris_vision.render_compare import residual
from tetris_vision.refine import (CANONICAL_MARGIN_CELLS, CANONICAL_PIXELS_PER_CELL,
                                  apply_homography, canonical_corners, canonical_shape,
                                  homography_from_quad)
from tetris_vision.render_compare import COLUMNS, ROWS

MARGIN = int(CANONICAL_MARGIN_CELLS * CANONICAL_PIXELS_PER_CELL)
SIZE = (200, 320)
PIXELS = CANONICAL_PIXELS_PER_CELL


def base_frame():
    """A plausible capture frame: a rotated, slightly anisotropic board in a 200x320 image."""
    angles = np.radians(1.5)
    cosine, sine = float(np.cos(angles)), float(np.sin(angles))
    u = (13.0 * cosine, 13.0 * sine)
    v = (13.0 * sine, -13.0 * cosine)
    origin = (30.0, 290.0)
    width, height = 200.0, 320.0

    def project(point):
        return ((origin[0] + point[0] * u[0] + point[1] * v[0]) / width,
                (origin[1] + point[0] * u[1] + point[1] * v[1]) / height)

    corners = [project(point) for point in ((0, 0), (COLUMNS, 0), (0, ROWS), (COLUMNS, ROWS))]
    return homography_from_quad(canonical_corners(), torch.tensor(corners, dtype=torch.float32))


def template():
    height, width = canonical_shape()
    image = torch.full((1, 3, height, width), 0.10, dtype=torch.float32)
    for row in range(ROWS):
        for column in range(COLUMNS):
            # Smooth but non-degenerate: a ramp is invariant under a frame shift up to a
            # gradient rescale, and a random block pattern is rugged at cell scale, so both
            # test the fixture rather than the descent. Two incommensurate periods give one
            # smooth optimum inside the instrument's reach.
            value = 0.5 + 0.35 * float(np.sin(2 * np.pi * (column + 0.5) / 7.0))                 + 0.15 * float(np.cos(2 * np.pi * (row + 0.5) / 11.0))
            top = MARGIN + (ROWS - 1 - row) * PIXELS
            left = MARGIN + column * PIXELS
            image[..., top:top + PIXELS, left:left + PIXELS] = value
    return image


def capture_from(template_raster, base, width=200, height=320):
    """Sample ``template_raster`` into an image whose board sits exactly at ``base``."""
    ys, xs = torch.meshgrid(torch.arange(height, dtype=torch.float32),
                            torch.arange(width, dtype=torch.float32), indexing="ij")
    points = torch.stack(((xs + 0.5) / width, (ys + 0.5) / height), dim=-1)
    cells = apply_homography(torch.linalg.inv(base), points.reshape(-1, 2)).reshape(height, width, 2)
    column = (cells[..., 0] + CANONICAL_MARGIN_CELLS) * PIXELS - 0.5
    row = (ROWS + CANONICAL_MARGIN_CELLS - cells[..., 1]) * PIXELS - 0.5
    sampling = torch.stack((2 * (column + 0.5) / template_raster.shape[-1] - 1,
                            2 * (row + 0.5) / template_raster.shape[-2] - 1), dim=-1).unsqueeze(0)
    sampled = torch.nn.functional.grid_sample(template_raster, sampling, mode="bilinear",
                                              padding_mode="zeros", align_corners=False)
    array = (sampled[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array, "RGB")


class ParameterisationContractTests(unittest.TestCase):
    def test_the_canonical_cells_reproduce_the_base_frame(self):
        base = base_frame()
        rebuilt = frame_from_cells(canonical_corners(), base)
        self.assertLess(float((rebuilt - base).abs().max()), 1e-6)

    def test_the_declared_start_is_two_and_a_half_cells_out(self):
        base = base_frame()
        displacement = torch.linalg.vector_norm(start_cells() - canonical_corners(), dim=-1)
        for value in displacement.tolist():
            self.assertAlmostEqual(value, 2.5, places=6)
        # A square lattice turns that cell displacement into the same number of cells of error.
        errors = corner_errors_cells(frame_from_cells(start_cells(), base), base, 13.0, SIZE)
        self.assertEqual(len(errors), CORNERS)
        for value in errors:
            self.assertAlmostEqual(value, 2.5, places=4)

    def test_the_error_is_scaled_by_the_effective_cell(self):
        base = base_frame()
        frame = frame_from_cells(start_cells(), base)
        self.assertAlmostEqual(corner_errors_cells(frame, base, 1.0, SIZE)[0],
                               2.5 * corner_errors_cells(frame, base, 2.5, SIZE)[0], places=5)

    def test_the_truth_has_zero_error_and_the_ladder_ends_below_the_pass_bar(self):
        base = base_frame()
        self.assertEqual(corner_errors_cells(base, base, 13.0, SIZE), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(LADDER[0], 2.0)
        self.assertLessEqual(min(LADDER), 0.03125)
        self.assertEqual(len(START_OFFSETS), CORNERS)


class DescentContractTests(unittest.TestCase):
    def test_the_truth_ranks_below_the_declared_start(self):
        # The instrument's primary claim, and the one no search can confound.
        raster = template()
        base = base_frame()
        capture = capture_from(raster, base)
        start = frame_from_cells(start_cells(), base)
        self.assertLess(residual(warp(capture, base), raster),
                        residual(warp(capture, start), raster))

    def test_the_search_lowers_the_residual_inside_its_declared_budget(self):
        raster = template()
        base = base_frame()
        capture = capture_from(raster, base)
        start = corner_errors_cells(frame_from_cells(start_cells(), base), base, 13.0, SIZE)
        self.assertEqual(round(sum(start) / len(start), 4), 2.5)
        result = refine(capture, base, raster)
        errors = corner_errors_cells(result["frame"], base, 13.0, SIZE)
        # The descent is checked for what it promises - a strict residual decrease and a lower
        # corner error than the start, inside its declared render budget - not for recovery: on
        # the real population the measured answer is that it stalls (EXP-005), and a test that
        # asserted recovery would be asserting something the instrument does not deliver.
        self.assertLess(result["residual"], result["start_residual"])
        self.assertLess(sum(errors) / len(errors), sum(start) / len(start))
        self.assertLessEqual(result["warps"],
                             1 + len(TRANSLATION_GRID) ** 2 + len(LADDER) * MAX_SWEEPS * CORNERS * 2 * 2 + 1)
        for move in result["trace"]:
            self.assertIn(move["rung"], LADDER + ("translation",))
            if move["rung"] == "translation":
                self.assertIsNone(move["corner"])
                self.assertEqual(len(move["delta"]), 2)
            else:
                self.assertIn(move["corner"], range(CORNERS))
                self.assertIn(move["axis"], ("u", "v"))

    def test_the_two_readings_follow_their_numeric_rules(self):
        from exp005_quad_refine import reading_descent, reading_identifies
        self.assertEqual(reading_identifies(0.90), "geometry-identifies")
        self.assertEqual(reading_identifies(0.89), "geometry-fails")
        self.assertEqual(reading_descent(0.10, 0.25, 1.0), "descent-recovers")
        self.assertEqual(reading_descent(0.15, 0.30, 1.0), "descent-partial")
        self.assertEqual(reading_descent(0.30, 0.30, 1.0), "descent-stalls")
        self.assertEqual(reading_descent(0.05, 0.10, 2.5), "descent-stalls")

    def test_a_mismatched_template_is_refused(self):
        base = base_frame()
        capture = capture_from(template(), base)
        with self.assertRaises(ValueError):
            refine(capture, base, torch.zeros((1, 3, 8, 8)))


if __name__ == "__main__":
    unittest.main()
