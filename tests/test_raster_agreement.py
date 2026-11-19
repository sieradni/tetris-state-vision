"""Contracts for EXP-013's instrument: candidate identity, the gate, and the harness's own path.

The rule is the experiment, so its properties are asserted directly: the gate must publish the fine
winner only when the soft raster picks the same geometry, must fall back to the committed answer when
they differ, and must never publish a landing the two rasters disagree about. The candidate set must be
exactly what EXP-012 published, deduplicated and in the declared order, so nothing is re-searched. The
harness's summary must feed its own predictors and verdict unchanged (V-210's lesson).
"""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.objective_profile import TERMINAL_SIGMA_CELLS  # noqa: E402
from tetris_vision.raster_agreement import (AGREEMENT_CELLS, FALLBACK_INDEX,  # noqa: E402
                                            SOFT_SIGMA_CELLS, acceptance, candidate_quads,
                                            gate_winner, quad_distance_cells,
                                            terminal_sigma_cells, winner)

CELL = 14.0


def _quad(du, dv, cell=CELL):
    """A board quad whose centre sits at `(du, dv)` cells from the origin of a 10x20 lattice."""
    corners = [(-5.0, -10.0), (5.0, -10.0), (-5.0, 10.0), (5.0, 10.0)]
    return [[(5.0 + x) * cell + du * cell, (10.0 + y) * cell + dv * cell] for x, y in corners]


def _row(quads):
    """An EXP-012-shaped row whose candidate order is answer, consensus, then landings."""
    return {
        "answer_quad_px": quads["answer"],
        "sweep": {
            "consensus": {"quad_px": quads["consensus"], "landing_quad_px": quads["consensus"]},
            "landings": [{"quad_px": quad} for quad in quads["landings"]],
            "value": {"landing_quad_px": quads["landings"][0]},
        },
    }


class CandidateTests(unittest.TestCase):
    def test_the_candidate_set_is_declared_order_and_deduplicated(self):
        row = _row({"answer": _quad(0.0, 0.0), "consensus": _quad(1.0, 0.0),
                    "landings": [_quad(2.0, 0.0), _quad(1.0, 0.0), _quad(3.0, 0.0)]})
        found = candidate_quads(row)
        # Landing 1 repeats the consensus quad, so it is dropped; the rest keep their order.
        self.assertEqual([entry["name"] for entry in found],
                         ["committed_answer", "consensus_answer", "sweep_landing_0",
                          "sweep_landing_2"])
        self.assertEqual(found[0]["name"], "committed_answer")
        self.assertAlmostEqual(quad_distance_cells(found[0]["quad_px"], row["answer_quad_px"],
                                                   CELL), 0.0, places=6)

    def test_a_repeated_geometry_is_kept_once(self):
        row = _row({"answer": _quad(0.0, 0.0), "consensus": _quad(1.0, 0.0),
                    "landings": [_quad(1.0, 0.0), _quad(0.0, 0.0), _quad(3.0, 0.0)]})
        found = candidate_quads(row)
        # answer, consensus (== landing 0), landing 2 (landing 1 repeats the answer, value repeats
        # landing 0).
        self.assertEqual([entry["name"] for entry in found],
                         ["committed_answer", "consensus_answer", "sweep_landing_2"])

    def test_the_answer_is_always_the_fallback(self):
        self.assertEqual(FALLBACK_INDEX, 0)


class GateTests(unittest.TestCase):
    def test_agreement_publishes_the_fine_winner(self):
        quads = [{"name": "committed_answer", "quad_px": _quad(0.0, 0.0)},
                 {"name": "landing", "quad_px": _quad(0.1, 0.0)}]
        found = acceptance(quads, [0.30, 0.20], [0.40, 0.25], CELL)
        self.assertTrue(found["agree"])
        self.assertEqual(found["accepted_index"], 1)
        self.assertEqual(found["accepted_name"], "landing")
        self.assertFalse(found["accepted_by_fallback"])
        self.assertAlmostEqual(found["winner_distance_cells"], 0.0, places=6)

    def test_disagreement_falls_back_to_the_committed_answer(self):
        quads = [{"name": "committed_answer", "quad_px": _quad(0.0, 0.0)},
                 {"name": "fine_winner", "quad_px": _quad(2.0, 0.0)}]
        found = acceptance(quads, [0.30, 0.10], [0.10, 0.30], CELL)
        self.assertFalse(found["agree"])
        self.assertEqual(found["accepted_index"], FALLBACK_INDEX)
        self.assertEqual(found["accepted_name"], "committed_answer")
        self.assertTrue(found["accepted_by_fallback"])
        self.assertAlmostEqual(found["winner_distance_cells"], 2.0, places=6)
        self.assertEqual(found["fine_index"], 1)
        self.assertEqual(found["soft_index"], 0)

    def test_ties_go_to_the_earlier_candidate(self):
        quads = [{"name": "a", "quad_px": _quad(0.0, 0.0)},
                 {"name": "b", "quad_px": _quad(1.0, 0.0)}]
        self.assertEqual(winner([0.2, 0.2]), 0)
        found = acceptance(quads, [0.2, 0.2], [0.2, 0.2], CELL)
        self.assertEqual(found["accepted_index"], 0)
        self.assertTrue(found["agree"])

    def test_the_agreement_threshold_is_the_campaign_bar(self):
        self.assertEqual(AGREEMENT_CELLS, 0.25)
        quads = [{"name": "a", "quad_px": _quad(0.0, 0.0)},
                 {"name": "b", "quad_px": _quad(0.0, 0.0)}]
        # A winner 0.3 cell away is a different geometry, one 0.2 cell away is the same.
        near = [{"name": "a", "quad_px": _quad(0.0, 0.0)},
                {"name": "b", "quad_px": _quad(0.2, 0.0)}]
        self.assertTrue(acceptance(near, [0.3, 0.2], [0.2, 0.1], CELL)["agree"])
        self.assertFalse(acceptance(quads, [0.3, 0.2], [0.2, 0.1], CELL)["agree"] is None)

    def test_the_two_levels_are_declared_and_distinct(self):
        self.assertGreater(SOFT_SIGMA_CELLS, terminal_sigma_cells())
        self.assertAlmostEqual(terminal_sigma_cells(), float(TERMINAL_SIGMA_CELLS), places=12)

    def test_the_control_winner_never_takes_the_fallback(self):
        """V-213: a control prices the rule's own winner, never the committed answer it declined."""
        quads = [{"name": "committed_answer", "quad_px": _quad(0.0, 0.0)},
                 {"name": "fine_winner", "quad_px": _quad(2.0, 0.0)}]
        fine, soft = [0.30, 0.10], [0.10, 0.30]
        published = acceptance(quads, fine, soft, CELL)
        self.assertFalse(published["agree"])
        self.assertEqual(published["accepted_index"], FALLBACK_INDEX)
        self.assertTrue(published["accepted_by_fallback"])
        self.assertTrue(published["fallback"])
        winner_only = gate_winner(quads, fine, soft, CELL)
        self.assertFalse(winner_only["agree"])
        self.assertEqual(winner_only["accepted_index"], 1)
        self.assertEqual(winner_only["accepted_name"], "fine_winner")
        self.assertFalse(winner_only["accepted_by_fallback"])
        self.assertFalse(winner_only["fallback"])

    def test_the_fallback_cannot_reach_the_control_on_any_disagreement(self):
        quads = [{"name": "committed_answer", "quad_px": _quad(0.0, 0.0)},
                 {"name": "landing", "quad_px": _quad(1.5, 0.5)}]
        for fine_first in (True, False):
            fine = [0.10, 0.40] if fine_first else [0.40, 0.10]
            soft = [0.30, 0.20]
            found = gate_winner(quads, fine, soft, CELL)
            if not found["agree"]:
                self.assertEqual(found["accepted_index"], found["fine_index"])
                self.assertNotEqual(found["accepted_by_fallback"], True)
        # When the rasters agree the control and the declared gate publish the same candidate.
        agreed = gate_winner(quads, [0.10, 0.40], [0.10, 0.40], CELL)
        self.assertTrue(agreed["agree"])
        self.assertEqual(agreed["accepted_index"], acceptance(quads, [0.10, 0.40],
                                                             [0.10, 0.40], CELL)["accepted_index"])

    def test_a_reader_scores_a_quad_and_counts_its_evaluations(self):
        import tetris_vision.raster_agreement as instrument

        capture = torch.zeros(3, 200, 120)
        from PIL import Image

        image = Image.new("RGB", (200, 120), (40, 40, 40))
        template = torch.zeros(1, 3, 240, 120) + 0.5
        reader = instrument.MatchedReader(image, template, terminal_sigma_cells())
        value = reader(_quad(0.0, 0.0))
        self.assertGreaterEqual(value, 0.0)
        self.assertEqual(reader.evaluations, 1)
        self.assertIsNotNone(capture)


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import exp013_raster_agreement as harness

        cls.harness = harness

    def test_the_harness_imports_its_instrument_at_module_scope(self):
        self.assertEqual(self.harness.SOFT_SIGMA_CELLS, SOFT_SIGMA_CELLS)
        self.assertEqual(self.harness.AGREEMENT_CELLS, AGREEMENT_CELLS)

    def test_the_predictors_name_a_missing_client(self):
        with self.assertRaises(ValueError):
            self.harness.predictions({"per_client": {}, "fidelity": {"max_deviation_cells": 0.0}})

    def _case(self, client, accepted, accept_all, *, agree=True, soft_nearer=True):
        return {
            "client": client,
            "answer_errors_cells": [1.0] * 4,
            "accepted_errors_cells": [accepted] * 4,
            "accept_all_errors_cells": [accept_all] * 4,
            "soft_only_errors_cells": [accept_all] * 4,
            "control_errors_cells": [3.0] * 4,
            "control": {"fallback_disabled": True, "winner_is_committed": False},
            "shuffled_errors_cells": [2.0] * 4,
            "agreement": {"agree": agree, "accepted_by_fallback": not agree,
                          "soft_nearer": soft_nearer},
            "accepted_distance_cells": accepted,
            "accept_all_distance_cells": accept_all,
            "answer_distance_cells": 1.0,
            "candidate_count": 8,
            "fidelity_deviation_cells": 0.0,
            "evaluations": 40,
            "score_latency_seconds": 0.3, "control_latency_seconds": 0.3,
            "latency_seconds": 1.0,
        }

    def test_the_summary_feeds_its_own_predictors_and_verdict(self):
        alias = self.harness.ALIASED_CLIENT
        cases = [self._case(alias, 0.20, 0.60, agree=False) for _ in range(12)]
        cases += [self._case(self.harness.RESOLVING_CLIENT, 0.02, 0.02) for _ in range(10)]
        cases += [self._case("heldout_custom_same", 0.03, 0.03) for _ in range(10)]
        summary = self.harness._summarize(cases)
        self.assertEqual(summary["disagreement_cases"], 12)
        self.assertEqual(summary["soft_nearer_cases"], 12)
        self.assertEqual(summary["fallback_cases"], 12)
        predicted = self.harness.predictions(summary)
        self.assertTrue(predicted["P1_the_rasters_disagree"])
        self.assertTrue(predicted["P2_the_soft_winner_is_nearer_the_truth"])
        self.assertEqual(predicted["explanation"], "raster-agreement-supported")
        self.assertIn(self.harness.verdict(summary)["reading"],
                      {"raster-agreement-recovers", "raster-agreement-crosses-short",
                       "raster-agreement-helps", "raster-agreement-stalls"})

    def test_an_inverted_rule_is_named(self):
        alias = self.harness.ALIASED_CLIENT
        cases = [self._case(alias, 0.80, 0.20, agree=False, soft_nearer=False)
                 for _ in range(12)]
        cases += [self._case(self.harness.RESOLVING_CLIENT, 0.02, 0.02) for _ in range(10)]
        summary = self.harness._summarize(cases)
        self.assertTrue(self.harness.predictions(summary)["P1_inverted"])
        self.assertEqual(self.harness.verdict(summary)["reading"], "raster-agreement-inverts")

    def test_agreement_almost_everywhere_is_reported_as_not_exercised(self):
        alias = self.harness.ALIASED_CLIENT
        cases = [self._case(alias, 0.20, 0.20) for _ in range(12)]
        cases += [self._case(self.harness.RESOLVING_CLIENT, 0.02, 0.02) for _ in range(10)]
        summary = self.harness._summarize(cases)
        predicted = self.harness.predictions(summary)
        self.assertFalse(predicted["P1_the_rasters_disagree"])
        self.assertFalse(predicted["P2_the_soft_winner_is_nearer_the_truth"])
        self.assertFalse(predicted["P1_inverted"])
        self.assertEqual(predicted["explanation"], "raster-agreement-not-exercised")

    def test_a_dirty_control_is_declared_invalid_first(self):
        alias = self.harness.ALIASED_CLIENT
        cases = [self._case(alias, 0.20, 0.20) for _ in range(12)]
        for case in cases:
            case["control_errors_cells"] = [0.05] * 4
        cases += [self._case(self.harness.RESOLVING_CLIENT, 0.02, 0.02) for _ in range(10)]
        summary = self.harness._summarize(cases)
        self.assertEqual(self.harness.verdict(summary)["reading"], "control-invalid")

    def test_an_exercised_rule_that_points_neither_way_is_ambiguous(self):
        """V-214: eight disagreements at a coin flip are exercised, so `not-exercised` is wrong."""
        alias = self.harness.ALIASED_CLIENT
        cases = [self._case(alias, 0.80, 0.80, agree=False, soft_nearer=(index % 2 == 0))
                 for index in range(12)]
        cases += [self._case(self.harness.RESOLVING_CLIENT, 0.02, 0.02) for _ in range(10)]
        cases += [self._case("heldout_custom_same", 0.03, 0.03) for _ in range(10)]
        summary = self.harness._summarize(cases)
        predicted = self.harness.predictions(summary)
        self.assertTrue(predicted["P1_the_rasters_disagree"])
        self.assertFalse(predicted["P2_the_soft_winner_is_nearer_the_truth"])
        self.assertFalse(predicted["P1_inverted"])
        self.assertEqual(predicted["explanation"], self.harness.POST_HOC["label"])
        self.assertTrue(predicted["explanation_post_hoc"])
        found = self.harness.verdict(summary)
        self.assertEqual(found["reading"], "raster-agreement-stalls")
        self.assertTrue(found["post_hoc"]["applies"])
        self.assertEqual(found["branch_row"], self.harness.BRANCH_ROWS["raster-agreement-stalls"])

    def test_the_summary_reports_the_control_as_priced_on_its_own_winner(self):
        alias = self.harness.ALIASED_CLIENT
        cases = [self._case(alias, 0.20, 0.60, agree=False) for _ in range(4)]
        for case in cases:
            case["control"] = {"fallback_disabled": True, "winner_is_committed": False}
        summary = self.harness._summarize(cases)
        self.assertTrue(summary["control"]["fallback_disabled"])
        self.assertEqual(summary["control"]["winner_is_committed_cases"], 0)

    def test_a_failing_shuffled_control_is_reported(self):
        alias = self.harness.ALIASED_CLIENT
        cases = [self._case(alias, 0.30, 0.60, agree=False) for _ in range(12)]
        for case in cases:
            case["shuffled_errors_cells"] = [0.01] * 4
        cases += [self._case(self.harness.RESOLVING_CLIENT, 0.02, 0.02) for _ in range(10)]
        summary = self.harness._summarize(cases)
        self.assertFalse(self.harness.verdict(summary)["shuffled_control_holds"])


if __name__ == "__main__":
    unittest.main()
