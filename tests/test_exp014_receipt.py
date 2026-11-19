"""Contracts for EXP-014's harness: its summary path, its branch rows and its receipt.

The harness's own summary must feed its predictors and verdict unchanged (V-210's lesson), each
declared branch row must be reachable and named, and - once the run exists - every published number
must be re-derivable from the per-case rows alone.
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

RECEIPT = ROOT / "docs" / "exp014-appearance-ensemble.json"


def _case(client, barriers, *, draw_barriers=None, cv=0.03, line_deviation=0.0,
          fidelity=0.0, identity=0.0):
    """One case row shaped like the harness's own, with the smallest fields the summary reads."""
    draws = draw_barriers or [barriers["1"]] * 8
    return {
        "sample_id": f"{client}-case",
        "client": client,
        "answer_errors_cells": [0.5] * 4,
        "answer_distance_cells": 1.2,
        "fidelity_deviation_cells": fidelity,
        "line_deviation": line_deviation,
        "ensemble_identity_deviation": identity,
        "draws": [{"offset": index, "barrier_ratio": value, "truth_value": 0.01}
                  for index, value in enumerate(draws)],
        "draw_spread": {"truth_value": {"coefficient_of_variation": cv},
                        "barrier_ratio": ({"range": max(draws) - min(draws)}
                                          if len(set(draws)) > 1 else {"range": 0.0})},
        "ensembles": {str(size): {"barrier_ratio": barriers[str(size)],
                                  "truth_value": 0.01,
                                  "interior_minima": 0,
                                  "truth_is_line_minimum": True}
                      for size in (1, 2, 4, 8)},
        "evaluations": 492,
        "case_build_latency_seconds": 0.1,
        "draws_latency_seconds": 0.3,
        "ensembles_latency_seconds": 0.2,
        "latency_seconds": 0.6,
    }


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import exp014_appearance_ensemble as harness

        cls.harness = harness

    def _summary(self, alias_cases, *, solved_barrier=None):
        cases = list(alias_cases)
        for client in self.harness.SOLVED_CLIENTS:
            barrier = (solved_barrier or {}).get(client, 1.0)
            cases.append(self._solved(client, barrier))
        return self.harness._summarize(cases)

    def _solved(self, client, single, full=None):
        full = single if full is None else full
        return _case(client, {"1": single, "2": single, "4": full, "8": full},
                     draw_barriers=[single] * 8)

    def test_the_harness_imports_its_instrument_at_module_scope(self):
        from tetris_vision.appearance_ensemble import ENSEMBLE_SIZES

        self.assertEqual(tuple(self.harness.ENSEMBLE_SIZES), tuple(ENSEMBLE_SIZES))
        self.assertEqual(self.harness.BARRIER_BAR, 1.05)
        self.assertEqual(set(self.harness.BRANCH_ROWS), set(BRANCH_ROWS))

    def test_the_progress_line_survives_a_case_with_no_defined_barrier(self):
        """V-216: `barrier_ratio` and its spread are card-nullable, so reporting must not crash."""
        case = _case(self.harness.ALIASED_CLIENT, {"1": None, "2": None, "4": None, "8": None})
        case["draw_spread"]["barrier_ratio"] = None
        case["draws"] = [{"offset": index, "barrier_ratio": None, "truth_value": 0.01}
                         for index in range(8)]
        line = self.harness.progress_line(case)
        self.assertIn("rng=n/a", line)
        self.assertIn("K8=None", line)

    def test_the_predictors_name_a_missing_client(self):
        with self.assertRaises(ValueError):
            self.harness.predictions({"per_client": {},
                                      "fidelity": {"max_deviation_cells": 0.0},
                                      "line_fidelity": {"max_deviation": 0.0},
                                      "ensemble_identity": {"max_deviation": 0.0}})

    def test_a_flattened_ridge_is_named(self):
        alias = [_case(self.harness.ALIASED_CLIENT,
                       {"1": 2.27, "2": 1.80, "4": 1.20, "8": 1.00},
                       draw_barriers=[2.0, 2.2, 2.4, 2.6, 2.1, 2.3, 2.5, 2.7])
                 for _ in range(12)]
        found = self.harness.verdict(self._summary(alias))
        self.assertTrue(found["P0_the_single_draw_control_is_exact"])
        self.assertTrue(found["P1_the_draws_move_the_landscape"])
        self.assertTrue(found["P2_the_mean_flattens_the_ridge"])
        self.assertEqual(found["reading"], "ensemble-flattens")
        self.assertTrue(found["registration_mechanism"])

    def test_draws_that_do_not_move_the_landscape_retire_the_mechanism(self):
        alias = [_case(self.harness.ALIASED_CLIENT,
                       {"1": 2.27, "2": 2.27, "4": 2.27, "8": 2.27},
                       draw_barriers=[2.27] * 8) for _ in range(12)]
        found = self.harness.verdict(self._summary(alias))
        self.assertFalse(found["P1_the_draws_move_the_landscape"])
        self.assertEqual(found["reading"], "ensemble-inert")
        self.assertEqual(found["explanation"], "draws-do-not-move-the-landscape")
        self.assertEqual(found["branch_row"],
                         self.harness.BRANCH_ROWS["ensemble-inert"])

    def test_a_material_fall_that_misses_the_bar_is_partial(self):
        alias = [_case(self.harness.ALIASED_CLIENT,
                       {"1": 2.27, "2": 2.10, "4": 2.00, "8": 1.95},
                       draw_barriers=[2.0, 2.2, 2.4, 2.6, 2.1, 2.3, 2.5, 2.7])
                 for _ in range(12)]
        found = self.harness.verdict(self._summary(alias))
        self.assertGreaterEqual(found["aliased_barrier_fall"], self.harness.MATERIAL_FALL)
        self.assertFalse(found["P2_the_mean_flattens_the_ridge"])
        self.assertEqual(found["reading"], "ensemble-partial")

    def test_a_ridge_that_does_not_fall_is_second_order(self):
        alias = [_case(self.harness.ALIASED_CLIENT,
                       {"1": 2.27, "2": 2.26, "4": 2.27, "8": 2.25},
                       draw_barriers=[2.0, 2.2, 2.4, 2.6, 2.1, 2.3, 2.5, 2.7])
                 for _ in range(12)]
        found = self.harness.verdict(self._summary(alias))
        self.assertEqual(found["reading"], "ensemble-inert")
        self.assertEqual(found["explanation"], "draw-noise-is-a-second-order-term")

    def test_a_failed_control_publishes_no_claim(self):
        alias = [_case(self.harness.ALIASED_CLIENT,
                       {"1": 2.27, "2": 1.80, "4": 1.20, "8": 1.00},
                       draw_barriers=[2.0, 2.2, 2.4, 2.6, 2.1, 2.3, 2.5, 2.7],
                       line_deviation=1e-3) for _ in range(12)]
        found = self.harness.verdict(self._summary(alias))
        self.assertFalse(found["P0_the_single_draw_control_is_exact"])
        self.assertEqual(found["reading"], "control-diverges")
        self.assertFalse(found["registration_mechanism"])

    def test_the_solved_client_clause_can_block_a_flattening(self):
        alias = [_case(self.harness.ALIASED_CLIENT,
                       {"1": 2.27, "2": 1.80, "4": 1.20, "8": 1.00},
                       draw_barriers=[2.0, 2.2, 2.4, 2.6, 2.1, 2.3, 2.5, 2.7])
                 for _ in range(12)]
        summary = self.harness._summarize(
            alias + [self._solved("heldout_mobile_dark", 1.0),
                     self._solved("heldout_custom_same", 1.0)])
        self.assertTrue(self.harness.predictions(summary)["P2_the_mean_flattens_the_ridge"])
        # The same aliased block with a solved client that pays for the mean must not pass.
        penalised = self.harness._summarize(
            alias + [self._solved("heldout_mobile_dark", 1.00, 1.10),
                     self._solved("heldout_custom_same", 1.00, 1.30)])
        self.assertFalse(self.harness.predictions(penalised)
                         ["P3_the_mean_does_not_cost_the_solved_clients"])
        self.assertNotEqual(self.harness.verdict(penalised)["reading"], "ensemble-flattens")


@unittest.skipUnless(RECEIPT.exists(), "EXP-014's receipt has not been published yet")
class ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))

    def test_every_declared_size_is_published(self):
        self.assertEqual(self.receipt["format"], "exp014-appearance-ensemble-receipt/1")
        self.assertEqual([int(key) for key in self.receipt["summary"]["ensembles"]], [1, 2, 4, 8])

    def test_the_reading_is_the_card_row(self):
        verdict = self.receipt["verdict"]
        self.assertIn(verdict["reading"], BRANCH_ROWS)
        self.assertEqual(verdict["branch_row"], BRANCH_ROWS[verdict["reading"]])

    def test_the_single_draw_control_is_the_published_instrument(self):
        fidelity = self.receipt["summary"]["line_fidelity"]
        self.assertLessEqual(fidelity["max_deviation"], self.receipt["verdict"]["line_tolerance"])
        identity = self.receipt["summary"]["ensemble_identity"]
        self.assertLessEqual(identity["max_deviation"],
                             self.receipt["verdict"]["identity_tolerance"])

    def test_every_case_carries_eight_draws_and_four_means(self):
        for case in self.receipt["cases"]:
            self.assertEqual(len(case["draws"]), max(int(key) for key in case["ensembles"]))
            self.assertEqual(sorted(int(key) for key in case["ensembles"]), [1, 2, 4, 8])
            for row in case["draws"]:
                self.assertEqual(row["offset"], case["draw_offsets"][case["draws"].index(row)])

    def test_the_aliased_reading_is_recomputed_from_the_rows(self):
        alias = [case for case in self.receipt["cases"]
                 if case["client"] == self.receipt["verdict"]["aliased_client"]]
        sizes = [str(size) for size in self.receipt["declaration"]["ensemble_sizes"]]
        for size in sizes:
            values = [case["ensembles"][size]["barrier_ratio"] for case in alias
                      if case["ensembles"][size]["barrier_ratio"] is not None]
            mean = sum(values) / len(values) if values else None
            published = self.receipt["summary"]["per_client"][
                self.receipt["verdict"]["aliased_client"]]["ensembles"][size]["barrier_mean"]
            if mean is None:
                self.assertIsNone(published)
            else:
                self.assertAlmostEqual(mean, published, places=9)

    def test_the_curve_is_monotone_only_where_the_receipt_says_so(self):
        """`ensemble-flattens` must be supported by its own K = 1 and K = 8 rows."""
        verdict = self.receipt["verdict"]
        reading = verdict["reading"]
        self.assertEqual(verdict["registration_mechanism"], reading == "ensemble-flattens")
        if reading == "ensemble-flattens":
            self.assertLessEqual(verdict["aliased_barrier_full"], verdict["barrier_bar"])
            self.assertGreaterEqual(verdict["aliased_cases_at_or_below_bar"],
                                    verdict["aliased_cases_predicted"])


BRANCH_ROWS = {
    "control-diverges": "P0 fails: K = 1 does not reproduce EXP-010 and EXP-008, so no claim",
    "ensemble-flattens": "the mean over draws reaches the ridge bar on 8/12 without costing the "
                         "solved clients",
    "ensemble-partial": "the ridge falls by at least 0.25 but the bar or the solved-client clause "
                        "is missed: one more mechanism",
    "ensemble-inert": "the draws do not move the landscape, or the mean does not fall by 0.25: "
                      "the ridge is not draw noise",
}


if __name__ == "__main__":
    unittest.main()
