"""Contracts for EXP-014's estimator: draw identity, geometry invariance, and equivalence.

The estimator is the experiment, so its properties are asserted directly. The first draw must be
EXP-003's declared re-render seed, so `K = 1` *is* the published instrument; every draw must reproduce
the capture's cell size, which is what makes the extra draws differ only in the renderer's stochastic
detail; the mean must be order-invariant and exactly the draw at `K = 1`; and the standing
paired-raster equivalence rule applies to the estimator: two draw sets with the same mean raster must
produce the same objective value, whatever their hidden order.
"""

import random
import sys
import unittest
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.appearance_ensemble import (DRAW_SCAN, ENSEMBLE_SIZES, draw_seeds,  # noqa: E402
                                               ensemble, nested_ensembles, spread)
from tetris_vision.objective_profile import TerminalObjective  # noqa: E402


class _Client:
    """The only field `draw_seeds` reads."""

    def __init__(self, cells=(10, 12)):
        self.cells = cells


CELL = 11


def _seeds(size=8, scan=DRAW_SCAN, cell=CELL, base=0x1234):
    return draw_seeds(base, _Client(), cell, size=size, scan=scan)


class DrawTests(unittest.TestCase):
    def test_the_first_draw_is_the_declared_single_draw(self):
        """K = 1 must be EXP-003's own seed, not a re-implementation of it."""
        seeds = _seeds()
        first = next(offset for offset in range(DRAW_SCAN)
                     if random.Random(0x1234 + offset).randint(10, 12) == CELL)
        self.assertEqual(seeds[0][0], 0x1234 + first)
        self.assertEqual(seeds[0][1], first)

    def test_every_draw_reproduces_the_capture_cell_size(self):
        for seed, _ in _seeds(size=16):
            self.assertEqual(random.Random(seed).randint(10, 12), CELL)

    def test_the_offsets_are_ascending_and_distinct(self):
        seeds = _seeds(size=8)
        offsets = [offset for _, offset in seeds]
        self.assertEqual(offsets, sorted(offsets))
        self.assertEqual(len(set(offsets)), len(offsets))

    def test_a_short_scan_is_refused_rather_than_truncated(self):
        """A silently shorter ensemble would report a K it did not run."""
        with self.assertRaises(ValueError):
            draw_seeds(0x1234, _Client(), CELL, size=4, scan=3)


class EnsembleTests(unittest.TestCase):
    def test_the_k1_mean_is_the_draw_exactly(self):
        template = torch.rand(1, 3, 24, 12)
        self.assertTrue(torch.equal(nested_ensembles([template], sizes=(1,))[1], template))
        self.assertTrue(torch.equal(ensemble([template]), template))

    def test_the_mean_is_order_invariant(self):
        draws = [torch.rand(1, 3, 8, 6) for _ in range(4)]
        left, right = ensemble(draws), ensemble(list(reversed(draws)))
        self.assertLessEqual(float((left - right).abs().max()), 1e-6)

    def test_nested_sizes_are_prefix_means(self):
        draws = [torch.rand(1, 3, 8, 6) for _ in range(8)]
        found = nested_ensembles(draws, sizes=ENSEMBLE_SIZES)
        for size in ENSEMBLE_SIZES:
            self.assertTrue(torch.equal(found[size], ensemble(draws[:size])))
        self.assertFalse(torch.equal(found[2], found[4]))

    def test_the_mean_reduces_the_draw_deviation(self):
        """The declared mechanism, measured on synthetic draws: variance falls by 1 - 1/K."""
        torch.manual_seed(7)
        base = torch.rand(1, 3, 16, 16)
        noise = [torch.randn_like(base) * 0.05 for _ in range(8)]
        noise = [draw - torch.stack(noise).mean(dim=0) for draw in noise]  # zero-mean draws
        draws = [base + draw for draw in noise]
        mean = ensemble(draws)
        single = float((draws[0] - base).abs().mean())
        averaged = float((mean - base).abs().mean())
        self.assertLess(averaged, single)
        self.assertLess(averaged, float(torch.stack([(draw - base).abs().mean()
                                                     for draw in draws]).mean()))

    def test_a_shape_mismatch_is_refused(self):
        with self.assertRaises(ValueError):
            ensemble([torch.zeros(1, 3, 8, 6), torch.zeros(1, 3, 8, 7)])
        with self.assertRaises(ValueError):
            ensemble([])


class SpreadTests(unittest.TestCase):
    def test_identical_readings_have_no_spread(self):
        found = spread([0.5, 0.5, 0.5])
        self.assertEqual(found["range"], 0.0)
        self.assertEqual(found["stdev"], 0.0)
        self.assertEqual(found["coefficient_of_variation"], 0.0)

    def test_a_zero_mean_has_no_coefficient_of_variation(self):
        self.assertIsNone(spread([0.0, 0.0])["coefficient_of_variation"])

    def test_a_single_reading_has_zero_stdev(self):
        found = spread([2.0])
        self.assertEqual(found["count"], 1)
        self.assertEqual(found["stdev"], 0.0)


class EquivalenceTests(unittest.TestCase):
    """The standing visibility-contract instrument: identical pixels, identical reading."""

    def _objective(self, mean):
        capture = Image.new("RGB", (200, 120), (40, 40, 40))
        return TerminalObjective(capture, mean)

    def test_two_draw_sets_with_one_mean_read_identically(self):
        torch.manual_seed(11)
        draws = [torch.rand(1, 3, 240, 120) for _ in range(4)]
        permuted = [draws[3], draws[0], draws[2], draws[1]]
        centre = torch.tensor([100.0, 60.0])
        rotation = torch.tensor(0.0)
        scale = torch.tensor(10.0)
        left = self._objective(ensemble(draws))(centre, rotation, scale, scale, 0.25, -0.5)
        right = self._objective(ensemble(permuted))(centre, rotation, scale, scale, 0.25, -0.5)
        self.assertLessEqual(abs(left - right), 1e-9)

    def test_a_different_mean_reads_differently(self):
        torch.manual_seed(12)
        draws = [torch.rand(1, 3, 240, 120) for _ in range(4)]
        other = [torch.roll(draw, shifts=7, dims=-1) for draw in draws]
        centre = torch.tensor([100.0, 60.0])
        rotation = torch.tensor(0.0)
        scale = torch.tensor(10.0)
        left = self._objective(ensemble(draws))(centre, rotation, scale, scale)
        right = self._objective(ensemble(other))(centre, rotation, scale, scale)
        self.assertNotEqual(left, right)


if __name__ == "__main__":
    unittest.main()
