"""The EXP-104 instrument's contract: declared population, float32 cache, and the frozen-read control.

These tests run no fit and touch no census board. They pin the three things the card relies on: the population is
checked against the declared expectations rather than a hardcoded constant, the cache is stored as float32 and
cast to float64 for the fit, and a frozen-read control that does not reproduce `34`/`301` of `446` marks the run
as refused rather than passing quietly.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import exp104_enlarged_fit as instrument  # noqa: E402


class DeclaredPopulationTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.directory = tempfile.TemporaryDirectory()
        self.cache = Path(self.directory.name) / "fit.npz"
        cells = 2 * instrument.channel.CELLS
        np.savez(self.cache, fit_rich=np.zeros((cells, 158), dtype=np.float32),
                 fit_labels=np.zeros(cells, dtype=bool))

    def tearDown(self):
        self.directory.cleanup()

    def test_a_population_that_disagrees_with_the_declaration_is_refused(self):
        with self.assertRaises(AssertionError):
            instrument.enlarged_fit(self.cache, [], 3, 3 * instrument.channel.CELLS, strict=True)

    def test_the_declared_population_is_accepted_and_stays_float32(self):
        rich, labels, cache_info = instrument.enlarged_fit(
            self.cache, [], 2, 2 * instrument.channel.CELLS, strict=True)
        self.assertEqual(rich.dtype, np.float32)
        self.assertEqual(labels.dtype, np.bool_)
        self.assertEqual(cache_info["stored_dtype"], "float32")


class Float32FitTests(unittest.TestCase):
    def test_the_fit_standardises_the_float32_cache_in_float64(self):
        rng = np.random.default_rng(20261129)
        rich = rng.random((400, 158)).astype(np.float32)
        labels = (rng.random(400) > 0.5)
        reference = rich.astype(np.float64)
        model = instrument._fit_float32(rich.copy(), labels)
        self.assertTrue(np.allclose(model["mean"], reference.mean(0), atol=1e-6))
        self.assertTrue(np.allclose(model["scale"], reference.std(0), atol=1e-6))
        self.assertGreater(np.count_nonzero(model["scale"]), 0)
        self.assertEqual(model["state"]["0.weight"].shape, (instrument.channel.MLP_HIDDEN,
                                                            rich.shape[1]))


class FitRateTests(unittest.TestCase):
    """V-318: a ceiling has to be checkable against a measured rate while the stage runs."""

    def test_the_fit_prints_its_rate_at_the_fixed_boundary(self):
        import contextlib
        import io
        rng = np.random.default_rng(20261130)
        rich = rng.random((300, 158)).astype(np.float32)
        labels = (rng.random(300) > 0.5)
        original = instrument.channel.MLP_STEPS
        instrument.channel.MLP_STEPS = instrument.FIT_PROGRESS_EVERY
        stream = io.StringIO()
        try:
            with contextlib.redirect_stdout(stream):
                instrument._fit_float32(rich, labels)
        finally:
            instrument.channel.MLP_STEPS = original
        text = stream.getvalue()
        self.assertIn(f"fit step {instrument.FIT_PROGRESS_EVERY}/{instrument.FIT_PROGRESS_EVERY}", text)
        self.assertIn("s/step", text)
        self.assertIn("projected for the fit", text)

    def test_the_boundary_divides_the_declared_schedule(self):
        # The line has to land inside the schedule the card declares, not only at its end.
        self.assertEqual(instrument.FIT_PROGRESS_EVERY, 250)
        self.assertEqual(instrument.channel.MLP_STEPS % instrument.FIT_PROGRESS_EVERY, 0)


class FrozenReadControlTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.original = instrument.channel.fit_mlp
        instrument.channel.fit_mlp = lambda rich, labels: {"mean": 0.0, "scale": 1.0, "state": {},
                                                           "calls": self.calls.append((rich, labels))}

    def tearDown(self):
        instrument.channel.fit_mlp = self.original

    @staticmethod
    def rows(stage, granted, boards=instrument.CONTROL_BOARDS):
        return [{"stage_exact": index < stage, "thresholded_exact": index < granted}
                for index in range(boards)]

    def test_a_control_that_reproduces_34_and_301_passes(self):
        control = instrument.frozen_read_control(
            [], lambda cases, model: self.rows(instrument.CONTROL_STAGE, instrument.CONTROL_GRANTED))
        self.assertTrue(control["passed"])
        self.assertEqual(control["stage_exact"], instrument.CONTROL_STAGE)
        self.assertEqual(control["granted_exact"], instrument.CONTROL_GRANTED)
        self.assertEqual(len(self.calls), 1, "the committed population must be refitted inside the run")

    def test_a_control_that_moves_is_refused_even_when_the_treatment_is_unknown(self):
        control = instrument.frozen_read_control([], lambda cases, model: self.rows(42, 301))
        self.assertFalse(control["passed"])

    def test_a_short_census_is_refused(self):
        control = instrument.frozen_read_control(
            [], lambda cases, model: self.rows(instrument.CONTROL_STAGE, instrument.CONTROL_GRANTED,
                                               boards=instrument.REACHABLE))
        self.assertFalse(control["passed"])


if __name__ == "__main__":
    unittest.main()
