"""Contracts for EXP-012's instrument: the start grid, the clustering and the selection rule.

The rule is the experiment, so its properties are asserted directly: consensus must prefer the basin
several starts agree on over a lower-residual singleton (that is the whole claim), ties must fall to
the lower residual, and the harness's summary must feed its own predictors and verdict unchanged
(V-210's lesson, applied before the run rather than after it).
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

from tetris_vision.basin_consensus import (CLUSTER_CELLS, POLISH_LEVELS, SWEEP_LEVELS,  # noqa: E402
                                           SWEEP_OFFSETS_CELLS, choose, cluster,
                                           corner_distance_cells, sweep_starts)

CELL = 14.0


def _landing(du, dv, residual, rotation=0.0, cell=CELL):
    return {"centre": torch.tensor([100.0 + du * cell, 200.0 + dv * cell]),
            "rotation": torch.tensor(rotation),
            "log_scale": torch.log(torch.tensor([cell, cell])),
            "residual": residual}


class StartGridTests(unittest.TestCase):
    def test_the_starts_are_the_declared_five(self):
        starts = sweep_starts(torch.tensor([100.0, 200.0]), torch.tensor(0.2),
                              torch.log(torch.tensor([CELL, CELL])), CELL)
        self.assertEqual([tuple(start["offset_cells"]) for start in starts],
                         [(0.0, 0.0), (2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)])
        self.assertEqual(len({tuple(round(float(value), 6) for value in start["centre"])
                              for start in starts}), 5)
        # The committed answer's own centre is a start, so a solved case can keep its basin.
        self.assertEqual(starts[0]["offset_cells"], [0.0, 0.0])

    def test_a_start_sits_two_cells_away_along_the_answers_own_axes(self):
        rotation = torch.tensor(math.radians(30.0))
        starts = sweep_starts(torch.tensor([0.0, 0.0]), rotation,
                              torch.log(torch.tensor([CELL, CELL])), CELL)
        axis = next(start for start in starts if start["offset_cells"] == [2.0, 0.0])
        self.assertAlmostEqual(float(axis["centre"].norm()), 2.0 * CELL, places=4)
        # A rotated start moves along the board's own axis, so both image components are non-zero.
        self.assertAlmostEqual(float(axis["centre"][0]),
                               2.0 * CELL * math.cos(math.radians(30.0)), places=4)
        self.assertAlmostEqual(float(axis["centre"][1]),
                               2.0 * CELL * math.sin(math.radians(30.0)), places=4)

    def test_the_sweep_and_polish_schedules_are_the_declared_ones(self):
        self.assertEqual(SWEEP_LEVELS, ((16, 24, 2.0), (8, 30, 0.6)))
        self.assertEqual(POLISH_LEVELS, ((4, 60, 0.2), (1, 45, 0.05)))
        self.assertEqual(CLUSTER_CELLS, 0.5)
        self.assertEqual(SWEEP_OFFSETS_CELLS,
                         ((0.0, 0.0), (2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)))


class GeometryTests(unittest.TestCase):
    def test_corner_distance_is_measured_in_cells(self):
        first = _landing(0.0, 0.0, 1.0)
        same = _landing(0.0, 0.0, 0.5)
        near = _landing(0.3, 0.0, 1.0)
        far = _landing(3.0, 0.0, 1.0)
        self.assertAlmostEqual(corner_distance_cells(first, same, CELL), 0.0, places=9)
        self.assertAlmostEqual(corner_distance_cells(first, near, CELL), 0.3, places=6)
        self.assertAlmostEqual(corner_distance_cells(first, far, CELL), 3.0, places=6)

    def test_clusters_are_geometric_and_ordered_by_support(self):
        landings = [_landing(0.0, 0.0, 0.2), _landing(0.2, 0.0, 0.3), _landing(0.1, 0.1, 0.25),
                    _landing(3.0, 1.0, 0.1), _landing(-3.0, 0.0, 0.15)]
        groups = cluster(landings, CELL)
        self.assertEqual([entry["support"] for entry in groups], [3, 1, 1])
        self.assertEqual(groups[0]["members"], [0, 1, 2])
        self.assertEqual(groups[0]["best_index"], 0)
        self.assertAlmostEqual(groups[0]["residual"], 0.2, places=12)

    def test_two_clusters_inside_a_half_cell_are_one_basin(self):
        landings = [_landing(0.0, 0.0, 1.0), _landing(0.4, 0.0, 0.9)]
        self.assertEqual(len(cluster(landings, CELL)), 1)
        landings = [_landing(0.0, 0.0, 1.0), _landing(0.6, 0.0, 0.9)]
        self.assertEqual(len(cluster(landings, CELL)), 2)


class SelectionTests(unittest.TestCase):
    def test_consensus_prefers_the_popular_basin_over_a_lower_singleton(self):
        # Four starts land on a basin at residual 0.30; one lands lower (0.20) but alone. That is the
        # EXP-011 shape - an attractive, isolated basin - and the rule must refuse it.
        landings = [_landing(0.0, 0.0, 0.30), _landing(0.1, 0.0, 0.31), _landing(0.0, 0.1, 0.29),
                    _landing(-0.2, 0.0, 0.32), _landing(2.5, 1.5, 0.20)]
        found = choose(landings, CELL)
        self.assertEqual(found["support"], 4)
        self.assertEqual(found["consensus_index"], 2)
        self.assertEqual(found["value_index"], 4)
        self.assertFalse(found["agree"])
        self.assertEqual(found["cluster_count"], 2)
        self.assertEqual(found["value_cluster"], 1)

    def test_consensus_and_value_agree_when_the_best_landing_is_also_popular(self):
        landings = [_landing(0.0, 0.0, 0.10), _landing(0.1, 0.0, 0.12), _landing(2.0, 0.0, 0.4)]
        found = choose(landings, CELL)
        self.assertEqual(found["consensus_index"], 0)
        self.assertEqual(found["value_index"], 0)
        self.assertTrue(found["agree"])

    def test_equal_support_falls_to_the_lower_residual(self):
        landings = [_landing(0.0, 0.0, 0.40), _landing(3.0, 0.0, 0.20)]
        found = choose(landings, CELL)
        self.assertEqual(found["support"], 1)
        self.assertEqual(found["consensus_index"], 1)
        self.assertTrue(found["agree"])


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import exp012_basin_consensus as harness

        cls.harness = harness

    def test_the_harness_imports_its_instrument_at_module_scope(self):
        self.assertEqual(tuple(self.harness.SWEEP_OFFSETS_CELLS), SWEEP_OFFSETS_CELLS)
        self.assertEqual(self.harness.SWEEP_LEVELS, SWEEP_LEVELS)

    def test_the_predictors_name_a_missing_client(self):
        with self.assertRaises(ValueError):
            self.harness.predictions({"per_client": {}, "fidelity": {"max_deviation_cells": 0.0}})

    def _row(self, client, consensus, value, *, agree=True, escape_value=1.0, support=9,
             clusters=1):
        return {
            "client": client,
            "answer_errors_cells": [1.0] * 4,
            "consensus_errors_cells": [consensus] * 4,
            "value_errors_cells": [value] * 4,
            "control_errors_cells": [2.0] * 4,
            "consensus_distance_cells": consensus,
            "value_distance_cells": value,
            "answer_distance_cells": 1.0,
            "paired": {"agree": agree, "consensus_nearer": consensus < value,
                       "consensus_at_bar": consensus <= 0.25, "value_at_bar": value <= 0.25,
                       "consensus_better": consensus < value},
            "sweep": {"support": support, "cluster_count": clusters,
                      "consensus": {"residual": escape_value},
                      "value": {"residual": escape_value - 0.05 if not agree else escape_value}},
            "fidelity_deviation_cells": 0.0,
            "evaluations": 100,
            "sweep_latency_seconds": 0.5, "control_latency_seconds": 0.5, "latency_seconds": 1.0,
        }

    def test_the_summary_feeds_its_own_predictors_and_verdict(self):
        alias = self.harness.ALIASED_CLIENT
        resolving = self.harness.RESOLVING_CLIENT
        cases = [self._row(alias, 0.12, 0.30, agree=False) for _ in range(12)]
        cases += [self._row(resolving, 0.02, 0.02) for _ in range(10)]
        cases += [self._row("heldout_custom_same", 0.03, 0.03) for _ in range(10)]
        summary = self.harness._summarize(cases)
        entry = summary["per_client"][alias]
        self.assertEqual(entry["differing_cases"], 12)
        self.assertEqual(entry["consensus_nearer_cases"], 12)
        self.assertEqual(entry["consensus_cases_at_bar"], 12)
        predicted = self.harness.predictions(summary)
        self.assertTrue(predicted["P1_the_rule_finds_the_truth_side"])
        self.assertEqual(predicted["explanation"], "selection-rule-supported")
        reading = self.harness.verdict(summary)["reading"]
        self.assertIn(reading, {"search-consensus-recovers", "search-consensus-crosses-short",
                                "search-consensus-stalls"})

    def test_the_inverted_rule_overrides_the_accuracy_reading(self):
        alias = self.harness.ALIASED_CLIENT
        cases = [self._row(alias, 0.22, 0.10, agree=False) for _ in range(12)]
        cases += [self._row(self.harness.RESOLVING_CLIENT, 0.02, 0.02) for _ in range(10)]
        summary = self.harness._summarize(cases)
        self.assertTrue(self.harness.predictions(summary)["P1_inverted"])
        self.assertEqual(self.harness.verdict(summary)["reading"], "search-consensus-inverts")

    def test_a_dirty_control_is_declared_invalid_before_anything_else(self):
        alias = self.harness.ALIASED_CLIENT
        cases = [self._row(alias, 0.22, 0.10, agree=False) for _ in range(12)]
        for case in cases:
            case["control_errors_cells"] = [0.05] * 4
        cases += [self._row(self.harness.RESOLVING_CLIENT, 0.02, 0.02) for _ in range(10)]
        summary = self.harness._summarize(cases)
        self.assertEqual(self.harness.verdict(summary)["reading"], "control-invalid")

    def test_a_pass_requires_the_mechanism(self):
        alias = self.harness.ALIASED_CLIENT
        # Every case lands on the value answer and every case is inside the pass band: without a
        # difference between the rules, `recovers` must not be claimed for the rule.
        cases = [self._row(alias, 0.05, 0.05, agree=True) for _ in range(12)]
        cases += [self._row(self.harness.RESOLVING_CLIENT, 0.01, 0.01, agree=True) for _ in range(10)]
        cases += [self._row("heldout_custom_same", 0.01, 0.01, agree=True) for _ in range(10)]
        summary = self.harness._summarize(cases)
        self.assertFalse(self.harness.predictions(summary)["P1_the_rule_finds_the_truth_side"])
        self.assertNotEqual(self.harness.verdict(summary)["reading"], "search-consensus-recovers")


if __name__ == "__main__":
    unittest.main()
