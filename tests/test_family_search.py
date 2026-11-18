"""Contracts for the EXP-006 low-dimensional family instrument.

The instrument claims three things that must hold before any corner number is read: the family's
parameterisation is exact (a member quad rebuilds from its five numbers), the family is wide enough
to contain the truth and narrow enough to exclude the declared sheared start, and the search finds
the geometry it was shown on a capture whose true lattice is known by construction. The
geometry-blind template is checked too, because a registration claim is worthless if a search also
"recovers" a geometry from an image with no geometry in it.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tests.test_quad_refine import SIZE, base_frame, capture_from, template  # noqa: E402
from tetris_vision.family_search import (CENTRE_BOX_CELLS, LEVELS, ROTATION_SCAN_DEGREES,  # noqa: E402
                                         SCALE_SEEDS, SCALE_BOX_FACTOR,
                                         corners_from_parameters, frame_of, implied_parameters,
                                         in_family, search)
from tetris_vision.quad_refine import corner_errors_cells, frame_from_cells, start_cells  # noqa: E402
from tetris_vision.refine import apply_homography, canonical_corners  # noqa: E402

FAST = ((4, 40, 0.5), (1, 40, 0.05))


ANGLE = math.radians(1.5)
EDGE = 13.0
ORIGIN = (30.0, 290.0)


def family_truth(dtype=torch.float64):
    """The fixture's board written as its five exact family parameters.

    The test fixture's frame is a `1.5`-degree rotation with `13.0` px per cell in both axes, built
    through a float32 homography; that construction is not exact (`~1e-5` px of its own rounding,
    measured), so the family's admission property is measured on the fixture's declared model rather
    than on its raster path. A run's truth is `board_corners(lattice)`, which is exact in float64.
    """
    cosine, sine = math.cos(ANGLE), math.sin(ANGLE)
    u = (EDGE * cosine, EDGE * sine)
    v = (EDGE * sine, -EDGE * cosine)
    centre = torch.tensor([ORIGIN[0] + 5.0 * u[0] + 10.0 * v[0],
                           ORIGIN[1] + 5.0 * u[1] + 10.0 * v[1]], dtype=dtype)
    return corners_from_parameters(centre, torch.tensor(ANGLE, dtype=dtype),
                                   torch.tensor(EDGE, dtype=dtype),
                                   torch.tensor(EDGE, dtype=dtype), dtype=dtype)


def truth_corners(base=None, size=SIZE, dtype=torch.float32):
    """The quad the fixture's frame actually renders, in pixels."""
    base = base_frame() if base is None else base
    base = base.to(dtype)
    width, height = size
    scale = torch.tensor([float(width), float(height)], dtype=dtype)
    return apply_homography(base, canonical_corners(dtype=dtype)) * scale


def start_corners(base=None, size=SIZE):
    base = base_frame() if base is None else base
    frame = frame_from_cells(start_cells(dtype=torch.float32), base)
    width, height = size
    return apply_homography(frame, canonical_corners()) * torch.tensor(
        [float(width), float(height)])


class ParameterisationTests(unittest.TestCase):
    def test_a_member_quad_rebuilds_from_its_five_numbers(self):
        corners = family_truth()
        centre, rotation, su, sv = implied_parameters(corners, dtype=torch.float64)
        rebuilt = corners_from_parameters(centre, rotation, su, sv, dtype=torch.float64)
        # The card's admission tolerance: the five numbers reproduce the quad to 1e-6 px.
        self.assertLess(float((rebuilt - corners).abs().max()), 1e-6)
        self.assertTrue(in_family(corners))

    def test_the_fixture_frame_agrees_with_the_family_quad(self):
        # The raster path and the model agree to the fixture's own float32 construction precision,
        # which is the size of the gap this test must not mistake for a family violation.
        error = float((truth_corners(dtype=torch.float64) - family_truth()).abs().max())
        self.assertLess(error, 1e-4)
        self.assertGreater(error, 0.0)

    def test_the_truth_is_a_member_and_the_sheared_start_is_not(self):
        self.assertTrue(in_family(family_truth()))
        # The declared start is an affine shear: it is not a rotation times two axis scales, so a
        # family that claimed to contain it would not be the family this card declares.
        self.assertFalse(in_family(start_corners().double()))

    def test_the_family_parameters_reproduce_the_frame(self):
        corners = family_truth(dtype=torch.float32)
        rebuilt = corners_from_parameters(*implied_parameters(corners, dtype=torch.float32))
        self.assertTrue(torch.allclose(rebuilt, corners, atol=1e-3))
        frame = frame_of(corners, SIZE)
        self.assertTrue(torch.allclose(apply_homography(frame, canonical_corners()) * torch.tensor(
            [float(SIZE[0]), float(SIZE[1])]), corners, atol=1e-3))

    def test_a_degenerate_quad_is_refused(self):
        with self.assertRaises(ValueError):
            implied_parameters([[0.0, 0.0], [float("nan"), 0.0], [0.0, 1.0], [1.0, 1.0]])


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raster = template()
        cls.base = base_frame()
        cls.capture = capture_from(cls.raster, cls.base, *SIZE)

    def test_the_search_recovers_the_geometry_it_was_shown(self):
        result = search(self.capture, start_corners(), self.raster, levels=FAST)
        errors = corner_errors_cells(result["frame"], self.base, 13.0, SIZE)
        self.assertLess(max(errors), 0.5, errors)

    def test_the_search_records_its_sieve_its_trace_and_its_budget(self):
        result = search(self.capture, start_corners(), self.raster, levels=FAST)
        self.assertEqual(len(result["sieve"]), len(ROTATION_SCAN_DEGREES) * len(SCALE_SEEDS))
        self.assertEqual(result["levels"], [list(level) for level in FAST])
        self.assertGreater(len(result["trace"]), 0)
        self.assertGreater(result["warps"], 0)
        # The receipt's declaration is the module's declared schedule, so the instrument's own
        # constants are what a run reports - a shortened test schedule must not be published.
        self.assertNotEqual([list(level) for level in FAST], [list(level) for level in LEVELS])
        for row in result["sieve"]:
            self.assertIn(row["degrees"], ROTATION_SCAN_DEGREES)
            self.assertIn(row["scale_factor"], SCALE_SEEDS)
        self.assertEqual(result["sieve"], sorted(result["sieve"], key=lambda row: row["residual"]))
        self.assertIn("residual", result["trace"][0])  # pylint: disable=pointless-statement

    def test_the_search_stays_inside_its_declared_box(self):
        far = start_corners()
        # A start twice as large and rotated 30 degrees: the box must hold the answer near it.
        centre = far.mean(dim=0)
        angle = torch.tensor(0.5)
        rotation = torch.stack((torch.stack((angle.cos(), -angle.sin())),
                                torch.stack((angle.sin(), angle.cos()))))
        stretched = (far - centre) @ rotation.transpose(0, 1) * 2.0 + centre
        result = search(self.capture, stretched, self.raster, levels=FAST)
        centre0, _, su0, sv0 = implied_parameters(stretched, dtype=torch.float64)
        answer = torch.tensor(result["parameters"]["centre"], dtype=torch.float64)
        cell0 = float((su0 + sv0) / 2)
        self.assertLess(float(torch.linalg.vector_norm(answer - centre0)),
                        CENTRE_BOX_CELLS * cell0 + 1e-3)
        su = result["parameters"]["pixels_per_cell_u"]
        self.assertGreaterEqual(su, float(su0) / SCALE_BOX_FACTOR - 1e-3)
        self.assertLessEqual(su, float(su0) * SCALE_BOX_FACTOR + 1e-3)

    def test_a_geometry_blind_template_does_not_carry_the_answer(self):
        blind = self.raster.mean(dim=(2, 3), keepdim=True).expand_as(self.raster).contiguous()
        result = search(self.capture, start_corners(), blind, levels=FAST)
        errors = corner_errors_cells(result["frame"], self.base, 13.0, SIZE)
        self.assertGreater(max(errors), 0.25)


if __name__ == "__main__":
    unittest.main()
