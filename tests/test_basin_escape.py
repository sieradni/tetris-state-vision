"""Contracts for the EXP-010 basin-escape instrument.

The reading has to be right about three things before any case number is trusted: the line trace
reports a crest and a barrier ratio in the declared units, the escape actually leaves a basin and
lands in a lower one when one is reachable, and the escape seeds are the declared ring rather than
whatever a loop happened to produce. The arithmetic tests use synthetic readers - a two-well
quadratic with a ridge between its wells and a flat one - so the contracts test the instrument's
logic instead of a fixture's landscape; one image-level test then checks the same reading on a
translated capture.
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

from tests.test_objective_profile import block_template, cell_px, corners  # noqa: E402
from tests.test_quad_refine import SIZE, base_frame, capture_from  # noqa: E402
from tetris_vision.basin_escape import (ESCAPE_BOX_CELLS, ESCAPE_RADII_CELLS,  # noqa: E402
                                        ESCAPE_STEPS_CELLS, ESCAPE_SWEEPS, LINE_SAMPLES,
                                        corners_of, descend, escape_reading, escape_seeds,
                                        line_trace, offset_of)
from tetris_vision.objective_profile import offset_px as _offset_px  # noqa: E402
from tetris_vision.family_search import implied_parameters  # noqa: E402
from tetris_vision.objective_profile import TerminalObjective  # noqa: E402
from tetris_vision.refine import frame_from_corners  # noqa: E402


def two_well(du, dv):
    """Two wells at `(0, 0)` and `(1, 0)` with a ridge at `(0.5, 0)` between them."""
    return ((du - 1.0) ** 2 + dv ** 2) + 2.0 * math.exp(-(((du - 0.5) ** 2 + dv ** 2) / 0.02))


def shallow_dip(du, dv):
    """A quadratic well at the truth with a shallow false minimum near the answer at `(1, 0)`."""
    return (du ** 2 + dv ** 2) + 0.6 * math.exp(-(((du - 1.0) ** 2 + dv ** 2) / 0.3))


def flat(du, dv):
    return 1.0


class SyntheticReader:
    """A reader callable that ignores geometry, so the contracts test the reading's arithmetic."""

    def __init__(self, function):
        self.function = function
        self.evaluations = 0

    def __call__(self, centre, rotation, su, sv, du=0.0, dv=0.0):
        self.evaluations += 1
        return self.function(du, dv)


class LineTraceTests(unittest.TestCase):
    def test_a_ridge_between_two_wells_reads_as_a_barrier(self):
        reading = line_trace(SyntheticReader(two_well), None, None, None, None,
                             answer=(0.0, 0.0), truth=(1.0, 0.0))
        self.assertEqual(reading["samples"], LINE_SAMPLES)
        self.assertGreater(reading["barrier_ratio"], 1.05)
        self.assertAlmostEqual(reading["crest_cells"], 0.5, delta=0.1)
        self.assertAlmostEqual(reading["boundary_separation_cells"],
                               2.0 * reading["crest_cells"], places=6)
        self.assertGreater(reading["interior_minima"], 0)
        self.assertTrue(reading["gap_positive"])

    def test_a_monotone_line_reads_a_barrier_of_one(self):
        reader = SyntheticReader(lambda du, dv: (du - 0.0) ** 2 + dv ** 2)
        reading = line_trace(reader, None, None, None, None, answer=(1.0, 0.0), truth=(0.0, 0.0))
        self.assertAlmostEqual(reading["barrier_ratio"], 1.0, places=6)
        self.assertEqual(reading["interior_minima"], 0)
        self.assertTrue(reading["truth_is_line_minimum"])
        self.assertLess(reading["crest_cells"], 0.1)

    def test_a_flat_line_publishes_an_undefined_barrier(self):
        reading = line_trace(SyntheticReader(flat), None, None, None, None,
                             answer=(1.0, 0.0), truth=(0.0, 0.0))
        self.assertIsNone(reading["barrier_ratio"])
        self.assertFalse(reading["gap_positive"])

    def test_the_trace_starts_at_the_answer_and_ends_at_the_truth(self):
        reader = SyntheticReader(two_well)
        reading = line_trace(reader, None, None, None, None, answer=(1.0, 0.0), truth=(0.0, 0.0))
        self.assertAlmostEqual(reading["answer_value"], two_well(1.0, 0.0), places=9)
        self.assertAlmostEqual(reading["truth_value"], two_well(0.0, 0.0), places=9)
        self.assertEqual(reading["offsets_cells"][0], [1.0, 0.0])
        self.assertEqual(reading["offsets_cells"][-1], [0.0, 0.0])


class EscapeTests(unittest.TestCase):
    def test_the_escape_leaves_the_answer_well_for_the_truth_well(self):
        reader = SyntheticReader(shallow_dip)
        reading = escape_reading(reader, None, None, None, None, (1.0, 0.0), (0.0, 0.0))
        self.assertTrue(reading["improved"])
        self.assertTrue(reading["towards_truth"])
        self.assertLess(reading["escaped_distance_cells"], 0.15)
        self.assertLess(reading["escaped_value"], reading["answer_value"])

    def test_a_flat_objective_cannot_improve(self):
        reader = SyntheticReader(flat)
        reading = escape_reading(reader, None, None, None, None, (1.0, 0.0), (0.0, 0.0))
        self.assertFalse(reading["improved"])
        self.assertEqual(reading["escaped_value"], reading["answer_value"])

    def test_the_ring_is_the_declared_one(self):
        seeds = escape_seeds(None, None, None, None, (0.0, 0.0))
        self.assertEqual(len(seeds), 2 * 8)
        radii = sorted({round(math.hypot(du, dv), 6) for du, dv in seeds})
        self.assertEqual(radii, sorted(float(radius) for radius in ESCAPE_RADII_CELLS))
        self.assertTrue(all(math.hypot(du, dv) <= ESCAPE_BOX_CELLS for du, dv in seeds))

    def test_the_ring_is_clipped_by_the_box(self):
        seeds = escape_seeds(None, None, None, None, (2.0, 0.0))
        self.assertLess(len(seeds), 16)
        self.assertTrue(all(math.hypot(du, dv) <= ESCAPE_BOX_CELLS + 1e-9 for du, dv in seeds))

    def test_the_descent_stops_on_its_declared_budget(self):
        reader = SyntheticReader(two_well)
        reading = descend(reader, None, None, None, None, (1.4, 0.0))
        self.assertLess(reading["value"], two_well(1.4, 0.0))
        self.assertLessEqual(reading["evaluations"],
                             1 + 4 * ESCAPE_SWEEPS * len(ESCAPE_STEPS_CELLS))


class ImageReadingTests(unittest.TestCase):
    """The same reading on a translated capture, where the truth is known by construction."""

    @classmethod
    def setUpClass(cls):
        cls.raster = block_template()
        cls.base = base_frame()
        cls.truth = implied_parameters(corners(cls.base), dtype=torch.float32)

    def test_a_translated_capture_has_a_monotone_line_to_its_truth(self):
        from tetris_vision.objective_profile import offset_cells

        # The "answer" is the unshifted board and the "truth" is the board 0.75 cell to the right,
        # so the line between them runs downhill everywhere and the barrier must read as one.
        answer_px = corners(self.base)
        truth_px = answer_px + torch.tensor([0.75 * cell_px(), 0.0])
        moved = frame_from_corners(truth_px / torch.tensor([float(SIZE[0]), float(SIZE[1])]))
        capture = capture_from(self.raster, moved, *SIZE)
        reader = TerminalObjective(capture, self.raster)
        centre, rotation, su, sv = implied_parameters(answer_px, dtype=torch.float32)
        reading = line_trace(reader, centre, rotation, su, sv, (0.0, 0.0),
                             offset_cells(truth_px, answer_px))
        self.assertTrue(reading["gap_positive"])
        self.assertLessEqual(reading["barrier_ratio"], 1.05)
        self.assertTrue(reading["truth_is_line_minimum"])


class OffsetOfTests(unittest.TestCase):
    """`offset_of` is the point-in-a-lattice helper the harness reads its two offsets with (V-209)."""

    def test_a_points_offset_in_its_own_lattice_is_zero(self):
        quad = corners(base_frame())
        centre = quad.mean(dim=0)
        du, dv = offset_of(centre, quad)
        # The quad comes from a float32 homography, so a residual of ~1e-6 cell is the fixture's own
        # precision, not the helper's.
        self.assertAlmostEqual(du, 0.0, delta=1e-4)
        self.assertAlmostEqual(dv, 0.0, delta=1e-4)

    def test_it_inverts_the_declared_translation(self):
        quad = corners(base_frame())
        centre, rotation, su, sv = implied_parameters(quad, dtype=torch.float32)
        moved = centre + _offset_px(rotation, su, sv, 0.6, -0.4)
        du, dv = offset_of(moved, quad)
        self.assertAlmostEqual(du, 0.6, places=4)
        self.assertAlmostEqual(dv, -0.4, places=4)


class HarnessImportTests(unittest.TestCase):
    """The harness must load without running a case (V-208: a missing name failed 90 s into a run)."""

    def test_the_harness_imports_the_names_it_uses(self):
        import importlib

        module = importlib.import_module("exp010_basin_escape")
        for name in ("corners_of", "escape_reading", "line_trace", "offset_px",
                     "TerminalObjective", "offset_cells", "corner_errors_cells",
                     "frame_from_corners", "in_family", "simulate", "board_corners",
                     "canonical_board", "render_case", "_run_case", "_build", "_summarize",
                     "predictions", "verdict", "reading_registration"):
            self.assertTrue(hasattr(module, name), name)


class ParameterTests(unittest.TestCase):
    def test_corners_of_rebuilds_the_quad_from_parameters(self):
        from tests.test_objective_profile import offset_px
        quad = corners(base_frame())
        centre, rotation, su, sv = implied_parameters(quad, dtype=torch.float32)
        parameters = {"centre": [float(value) for value in centre],
                      "rotation_radians": float(rotation),
                      "pixels_per_cell_u": float(su), "pixels_per_cell_v": float(sv)}
        rebuilt = corners_of(parameters)
        self.assertLess(float(torch.max(torch.abs(rebuilt - quad))), 1e-3)
        moved = centre + offset_px(rotation, su, sv, 0.5, 0.25)
        parameters["centre"] = [float(value) for value in moved]
        shifted = corners_of(parameters)
        moved_length = math.hypot(0.5 * float(su), 0.25 * float(sv))
        self.assertAlmostEqual(
            float(torch.linalg.vector_norm(shifted.mean(dim=0) - rebuilt.mean(dim=0))),
            moved_length, places=2)


if __name__ == "__main__":
    unittest.main()
