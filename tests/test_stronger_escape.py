"""Contracts for the EXP-011 stronger-escape instrument.

Three things must hold before an escaped corner number is read: the ring really is the declared wide
one (and `basin_escape`'s EXP-010 defaults are untouched, so that receipt keeps describing the code
that produced it), the crossing flag means "nearer the truth than the crest" on the same line, and
the harness's branch logic separates overshoot from ordinary failure. The harness is also loaded as a
module, because V-208's lesson is that a missing name must fail at import time, not mid-run.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import tetris_vision.basin_escape as frozen  # noqa: E402
from tetris_vision.stronger_escape import (ESCAPE_BOX_CELLS, RING_RADII_CELLS,  # noqa: E402
                                           stronger_escape, stronger_seeds)


class RingTests(unittest.TestCase):
    def test_the_ring_is_the_declared_wide_one(self):
        seeds = stronger_seeds((0.0, 0.0))
        self.assertEqual(len(seeds), 16)
        radii = sorted({round((du ** 2 + dv ** 2) ** 0.5, 6) for du, dv in seeds})
        self.assertEqual(radii, sorted(float(radius) for radius in RING_RADII_CELLS))
        self.assertEqual(RING_RADII_CELLS, (2.0, 2.5))
        self.assertTrue(all((du ** 2 + dv ** 2) ** 0.5 <= ESCAPE_BOX_CELLS for du, dv in seeds))

    def test_the_ring_moves_with_the_answer_and_the_box_clips_it(self):
        # The reading is taken about the answer's own centre, so in a run the ring is never clipped;
        # off-centre it is, and the declared box rule is what does the clipping.
        seeds = stronger_seeds((1.0, -1.0))
        self.assertLess(len(seeds), 16)
        self.assertGreater(len(seeds), 8)
        self.assertTrue(all(du ** 2 + dv ** 2 <= ESCAPE_BOX_CELLS ** 2 + 1e-9
                            for du, dv in seeds))

    def test_exp010s_instrument_keeps_its_own_defaults(self):
        # EXP-010's receipt names this module's ring and box; a change here would make that receipt
        # describe code that no longer exists.
        self.assertEqual(frozen.ESCAPE_RADII_CELLS, (0.75, 1.5))
        self.assertEqual(frozen.ESCAPE_BOX_CELLS, 2.5)
        self.assertEqual(frozen.LINE_SAMPLES, 41)


class CrossingTests(unittest.TestCase):
    def test_crossing_is_nearer_to_the_truth_than_the_crest(self):
        # Offsets are taken about the answer's own centre, so the answer is `(0, 0)` and the truth
        # sits at `(1, 0)`. A reader that is the squared distance to the truth drives the escape onto
        # it, so the point is past any positive crest and not past a crest of zero (strict).
        from tests.test_basin_escape import SyntheticReader

        def distance_to_truth(du, dv):
            return (du - 1.0) ** 2 + dv ** 2

        reading = stronger_escape(SyntheticReader(distance_to_truth), None, None, None, None,
                                  (0.0, 0.0), (1.0, 0.0), crest_cells=0.5)
        self.assertLess(reading["escaped_distance_cells"], 0.1)
        self.assertTrue(reading["crossed_crest"])
        boundary = stronger_escape(SyntheticReader(distance_to_truth), None, None, None, None,
                                   (0.0, 0.0), (1.0, 0.0), crest_cells=0.0)
        self.assertFalse(boundary["crossed_crest"])

    def test_an_undefined_crest_publishes_no_crossing(self):
        reading = stronger_escape(lambda *args: 0.0, None, None, None, None, (0.0, 0.0),
                                  (0.5, 0.0), crest_cells=None)
        self.assertIsNone(reading["crest_cells"])
        self.assertIsNone(reading["crossed_crest"])

    def test_the_seed_count_and_evaluations_are_published(self):
        reading = stronger_escape(lambda *args: 0.0, None, None, None, None, (0.0, 0.0),
                                  (1.0, 0.0), crest_cells=0.5)
        self.assertEqual(reading["seed_count"], 16)
        self.assertEqual(len(reading["seed_values"]), 16)
        self.assertGreaterEqual(reading["evaluations"], 17)


def _row(client, escaped, *, crossed=False, improved=True, ratio=1.0):
    """A case row with exactly the fields the summary and the predictors read (V-210)."""
    return {
        "client": client,
        "escaped_errors_cells": [escaped] * 4,
        "answer_errors_cells": [1.0] * 4,
        "control_errors_cells": [2.0] * 4,
        "latency_seconds": 2.0,
        "line_latency_seconds": 0.5,
        "escape_latency_seconds": 0.5,
        "control_latency_seconds": 0.5,
        "evaluations": 100,
        "fidelity_deviation_cells": 0.0,
        "escape": {"improved": improved, "towards_truth": True, "crossed_crest": crossed,
                    "escaped_distance_cells": 0.5, "answer_distance_cells": 1.0},
        "line": {"barrier_ratio": ratio, "boundary_separation_cells": 1.0,
                  "interior_minima": 1, "truth_is_line_minimum": True},
    }


class HarnessTests(unittest.TestCase):
    def test_the_harness_imports_the_names_it_uses(self):
        import importlib

        module = importlib.import_module("exp011_stronger_escape")
        for name in ("stronger_escape", "line_with_crest", "RING_RADII_CELLS", "ESCAPE_BOX_CELLS",
                     "corners_of", "offset_of", "offset_cells", "offset_px", "TerminalObjective",
                     "corner_errors_cells", "frame_from_corners", "_build", "_run_case",
                     "_summarize", "predictions", "verdict", "reading_registration", "overshoot"):
            self.assertTrue(hasattr(module, name), name)

    def _summary(self, aliased_mean, improved, control_under=0):
        return {
            "per_client": {
                "heldout_handheld_1bit": {"escape_mean_cells": aliased_mean,
                                          "baseline_mean_cells": 1.2809536581208334,
                                          "improved": improved, "crossed_cases": 0,
                                          "escape_cases_at_bar": 0},
            },
            "fidelity": {"max_deviation_cells": 0.0},
            "escape_mean_cells": aliased_mean,
            "escape_p95_cells": aliased_mean,
            "escape_cases_under_bar": 0,
            "latency_seconds": {"mean": 2.0},
            "control": {"cases_under_bar": control_under},
        }

    def test_overshoot_needs_both_worse_and_unhelpful(self):
        import exp011_stronger_escape as harness

        worse_unhelpful = self._summary(1.5, 3)
        self.assertTrue(harness.overshoot(worse_unhelpful))
        better = self._summary(0.4, 3)
        self.assertFalse(harness.overshoot(better))
        worse_but_helpful = self._summary(1.5, 9)
        self.assertFalse(harness.overshoot(worse_but_helpful))

    def test_the_reading_follows_the_declared_order(self):
        import exp011_stronger_escape as harness

        self.assertEqual(harness.reading_registration(0.05, 0.10, 32, 2.0, 0, False),
                         "basin-escape2-recovers")
        self.assertEqual(harness.reading_registration(0.20, 0.30, 30, 2.0, 0, False),
                         "basin-escape2-crosses-short")
        self.assertEqual(harness.reading_registration(0.60, 1.20, 12, 2.0, 0, False),
                         "basin-escape2-stalls")
        self.assertEqual(harness.reading_registration(0.05, 0.10, 32, 2.0, 9, False),
                         "control-invalid")
        self.assertEqual(harness.reading_registration(0.05, 0.10, 32, 2.0, 0, True),
                         "basin-escape2-overshoots")

    def test_the_predictors_name_a_missing_client(self):
        import exp011_stronger_escape as harness

        with self.assertRaises(ValueError):
            harness.predictions({"per_client": {}, "fidelity": {"max_deviation_cells": 0.0}})

    def test_the_summary_block_carries_every_key_the_predictors_read(self):
        # V-210: the per-client block published `crossed` while the predictor read `crossed_cases`,
        # so the mismatch only surfaced when the receipt was written. This builds the summary the
        # harness builds and requires the predictor to consume it unchanged.
        import exp011_stronger_escape as harness

        cases = [_row(harness.ALIASED_CLIENT, 0.2, crossed=True) for _ in range(8)]
        cases.append(_row(harness.RESOLVING_CLIENT, 0.02))
        summary = harness._summarize(cases)
        alias = summary["per_client"][harness.ALIASED_CLIENT]
        self.assertEqual(alias["crossed_cases"], 8)
        self.assertEqual(alias["escape_cases_at_bar"], 8)
        predicted = harness.predictions(summary)
        self.assertEqual(predicted["crest_cases"], alias["crossed_cases"])
        self.assertEqual(predicted["explanation"], "ridge-crossing-supported")
        self.assertIn(harness.verdict(summary)["reading"],
                      {"basin-escape2-recovers", "basin-escape2-crosses-short",
                       "basin-escape2-stalls", "basin-escape2-overshoots"})


if __name__ == "__main__":
    unittest.main()
