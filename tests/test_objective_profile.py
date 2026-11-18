"""Contracts for the EXP-009 terminal-objective profile.

Three properties must hold before any corner number is read: the profile's offsets really move along
the centre's own lattice axes (not the image's), the profile recovers a *known* displacement and
reports a dip for it, and it declares an edge hit rather than pretending an out-of-extent minimum was
measured. The profile is translation-only by construction, so the fourth contract fixes that limit as
a tested statement rather than a sentence in a document.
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
from tetris_vision.family_search import (corners_from_parameters,  # noqa: E402
                                         implied_parameters)
from tetris_vision.objective_profile import (ANSWER_PROFILE, REFINE_STEPS,  # noqa: E402
                                             TRUTH_PROFILE, TerminalObjective, cosine,
                                             offset_cells, offset_px, profile)
from tetris_vision.refine import (CANONICAL_PIXELS_PER_CELL, apply_homography,  # noqa: E402
                                  canonical_corners, canonical_shape, frame_from_corners)
from tetris_vision.render_compare import COLUMNS, ROWS  # noqa: E402

def cell_px():
    """The fixture's own cell length in image pixels (its lattice is not the image's tenth)."""
    return float(implied_parameters(corners(), dtype=torch.float64)[2])


def block_template():
    """A non-periodic raster: each cell gets its own intensity, so exactly one shift matches.

    The shared smooth fixture is deliberately quasi-periodic, which is right for a descent test and
    wrong here - a sub-cell profile of a periodic pattern has many near-equal minima and could not
    distinguish a recovered displacement from an aliased one.
    """
    height, width = canonical_shape()
    cells = torch.rand((ROWS, COLUMNS), generator=torch.Generator().manual_seed(7))
    blocks = cells.repeat_interleave(CANONICAL_PIXELS_PER_CELL, 0).repeat_interleave(
        CANONICAL_PIXELS_PER_CELL, 1)
    return (blocks * 0.8 + 0.1).unsqueeze(0).repeat(1, 3, 1, 1).contiguous()


def corners(base=None):
    base = base_frame() if base is None else base
    return apply_homography(base, canonical_corners()) * torch.tensor(
        [float(SIZE[0]), float(SIZE[1])])


def shifted_capture(du_cells, base=None, raster=None):
    """A capture whose board sits `du_cells` to the right of `base`, on the same lattice."""
    base = base_frame() if base is None else base
    raster = template() if raster is None else raster
    quad = corners(base) + torch.tensor([du_cells * cell_px(), 0.0])
    moved = frame_from_corners(quad / torch.tensor([float(SIZE[0]), float(SIZE[1])]))
    return capture_from(raster, moved, *SIZE)


class OffsetTests(unittest.TestCase):
    def test_offsets_move_along_the_lattices_own_axes(self):
        base = base_frame()
        truth = corners(base)
        centre, rotation, su, sv = implied_parameters(truth, dtype=torch.float32)
        for du, dv in ((0.75, 0.0), (0.0, -0.5), (0.3, 0.4)):
            moved = centre + offset_px(rotation, su, sv, du, dv)
            rebuilt = corners_from_parameters(moved, rotation, su, sv)
            direct = corners_from_parameters(centre, rotation, su, sv)
            delta = rebuilt.mean(dim=0) - direct.mean(dim=0)
            # The displacement is `du` cells along the board's u axis and `dv` along v, whatever the
            # rotation, so its length is the lattice length of the pair.
            self.assertAlmostEqual(float(torch.linalg.vector_norm(delta)),
                                   math.hypot(du * float(su), dv * float(sv)), places=4)

    def test_offset_cells_inverts_the_parameterisation(self):
        base = base_frame()
        truth = corners(base)
        centre, rotation, su, sv = implied_parameters(truth, dtype=torch.float32)
        for du, dv in ((0.75, 0.25), (-0.4, 0.6)):
            moved = centre + offset_px(rotation, su, sv, du, dv)
            found = corners_from_parameters(moved, rotation, su, sv)
            recovered = offset_cells(found, truth)
            self.assertAlmostEqual(recovered[0], du, places=4)
            self.assertAlmostEqual(recovered[1], dv, places=4)

    def test_the_cosine_is_zero_for_a_degenerate_offset(self):
        self.assertEqual(cosine((0.0, 0.0), (1.0, 0.0)), 0.0)
        self.assertAlmostEqual(cosine((1.0, 0.0), (1.0, 0.0)), 1.0, places=9)
        self.assertAlmostEqual(cosine((1.0, 0.0), (-1.0, 0.0)), -1.0, places=9)


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raster = block_template()
        cls.base = base_frame()
        cls.truth = implied_parameters(corners(cls.base), dtype=torch.float32)

    def test_the_profile_recovers_a_known_displacement(self):
        capture = shifted_capture(0.75, self.base, self.raster)
        reader = TerminalObjective(capture, self.raster)
        reading = profile(reader, *self.truth, **TRUTH_PROFILE)
        du, dv = reading["minimiser_cells"]
        self.assertAlmostEqual(du, 0.75, delta=0.12)
        self.assertAlmostEqual(dv, 0.0, delta=0.12)
        self.assertGreater(reading["dip"], 0.0)
        self.assertFalse(reading["edge"])
        self.assertEqual(len(reading["values"]), TRUTH_PROFILE["points"])
        # The declared cost is exactly the grid, the centre, two ternary searches of
        # `REFINE_STEPS` iterations each, and the one evaluation that confirms the winner.
        self.assertEqual(reading["evaluations"],
                         TRUTH_PROFILE["points"] ** 2 + 1 + 2 * 2 * REFINE_STEPS + 1)

    def test_an_aligned_capture_has_its_minimum_at_the_centre(self):
        capture = capture_from(self.raster, self.base, *SIZE)
        reader = TerminalObjective(capture, self.raster)
        reading = profile(reader, *self.truth, **TRUTH_PROFILE)
        du, dv = reading["minimiser_cells"]
        self.assertLess(math.hypot(du, dv), 0.12)
        self.assertLess(reading["dip"], 0.02 * reading["centre_value"] + 1e-9)

    def test_a_minimum_beyond_the_extent_is_reported_as_an_edge(self):
        capture = shifted_capture(2.5, self.base, self.raster)
        reader = TerminalObjective(capture, self.raster)
        reading = profile(reader, *self.truth, **ANSWER_PROFILE)
        self.assertTrue(reading["edge"])
        self.assertAlmostEqual(abs(reading["minimiser_cells"][0]),
                               ANSWER_PROFILE["extent"], places=5)

    def test_the_profile_is_translation_only(self):
        # Scale and rotation are not free: a capture that is 5% too large can be partly aligned by
        # translating one region, but it can never reach the residual of an aligned capture. That
        # gap is the declared limit of this reading, asserted rather than assumed.
        aligned = capture_from(self.raster, self.base, *SIZE)
        aligned_reading = profile(TerminalObjective(aligned, self.raster), *self.truth,
                                  **TRUTH_PROFILE)
        quad = corners(self.base) * 1.05
        enlarged = frame_from_corners(quad / torch.tensor([float(SIZE[0]), float(SIZE[1])]))
        capture = capture_from(self.raster, enlarged, *SIZE)
        reading = profile(TerminalObjective(capture, self.raster), *self.truth, **TRUTH_PROFILE)
        self.assertGreater(aligned_reading["minimum"], 0.0)
        self.assertGreater(reading["minimum"], 5.0 * aligned_reading["minimum"])


if __name__ == "__main__":
    unittest.main()
