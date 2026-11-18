"""Re-derive the committed EXP-008 receipt from its committed per-case rows.

The card asks two things that must stay apart: a search-free roughness/barrier reading along the
declared start-to-truth path, and whether the blur-continued search moves the aliased client. Every
published summary is recomputed here from the per-case rows, the roughness statistics are re-decided
from their own declared bars, the corner reading is re-decided from EXP-006's bars (not read back
from the verdict), the geometry-blind control is re-checked, and the continuation's terminal sigma is
compared against EXP-007's, so a re-selected population, a dropped case, an edited bar, a barrier
averaged over the wrong cases or a predictor folded silently into the verdict cannot pass.
"""

import json
import statistics
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from exp003_oracle_recovery import _percentile, draw_indices  # noqa: E402
from exp008_blur_continuation import (ALIASED_CLIENT, BAR_MEAN, BAR_P95, CASES_UNDER_BAR,  # noqa: E402
                                      CONTROL_CASES, DRAW_CASES, LATENCY_BAR_SECONDS,
                                      MOBILE_MINIMA_MAX, ONE_BIT_INSIDE_PREDICTED, PASS_MEAN,
                                      PASS_P95, RESOLVING_CLIENT, ROUGHNESS_BARRIER_MIN,
                                      ROUGHNESS_MINIMA_MIN, TRUTH_MINIMUM_FRACTION_MAX,
                                      reading_registration)
from tetris_vision.appearance_match import GAIN_BOUNDS, SOFTEN_SIGMA_CANONICAL_PX  # noqa: E402
from tetris_vision.blur_continuation import (PATH_SAMPLES, PATH_TRUTH_TOLERANCE,  # noqa: E402
                                             SIGMA_SCHEDULE_CELLS)
from tetris_vision.family_search import (CENTRE_BOX_CELLS, LEVELS, ROTATION_BOX_DEGREES,  # noqa: E402
                                         ROTATION_SCAN_DEGREES, SCALE_BOX_FACTOR, SCALE_SEEDS,
                                         SIEVE_PORTIONS)
from tetris_vision.refine import CANONICAL_PIXELS_PER_CELL  # noqa: E402

RECEIPT = ROOT / "docs/exp008-blur-continuation.json"


class Exp008ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RECEIPT.read_text(encoding="utf-8"))
        cls.cases = cls.data["cases"]

    def test_population_is_exp003s_draw(self):
        population = self.data["population"]
        self.assertEqual(population["p1_total_cases"], 326)
        self.assertEqual(population["visible_nonempty_cases"], 301)
        self.assertEqual(population["drawn_cases"], DRAW_CASES)
        self.assertEqual(population["draw_indices"], draw_indices(301, DRAW_CASES))
        self.assertEqual(len(self.cases), DRAW_CASES)
        self.assertEqual(len({case["sample_id"] for case in self.cases}), DRAW_CASES)
        self.assertEqual({case["client"] for case in self.cases},
                         {ALIASED_CLIENT, RESOLVING_CLIENT, "heldout_custom_same"})

    def test_the_declaration_matches_the_committed_instruments(self):
        declaration = self.data["declaration"]
        self.assertEqual(declaration["levels"], [list(level) for level in LEVELS])
        self.assertEqual(declaration["sigma_schedule_cells"], list(SIGMA_SCHEDULE_CELLS))
        self.assertEqual(declaration["path_reading"]["samples"], PATH_SAMPLES)
        self.assertEqual(declaration["path_reading"]["minimum_epsilon"], 1e-9)
        self.assertEqual(declaration["path_reading"]["truth_tolerance"], PATH_TRUTH_TOLERANCE)
        self.assertEqual(PATH_TRUTH_TOLERANCE, 0.01)
        self.assertEqual(declaration["sieve_portions"], SIEVE_PORTIONS)
        self.assertEqual(declaration["seeds"],
                         [[d, f] for d in ROTATION_SCAN_DEGREES for f in SCALE_SEEDS])
        self.assertEqual(declaration["box"]["centre_cells"], CENTRE_BOX_CELLS)
        self.assertEqual(declaration["box"]["rotation_degrees"], ROTATION_BOX_DEGREES)
        self.assertEqual(declaration["box"]["scale_factor"], SCALE_BOX_FACTOR)
        self.assertEqual(declaration["pass_mean_cells"], PASS_MEAN)
        self.assertEqual(declaration["pass_p95_cells"], PASS_P95)
        self.assertEqual(declaration["bar_mean_cells"], BAR_MEAN)
        self.assertEqual(declaration["bar_p95_cells"], BAR_P95)
        self.assertEqual(declaration["cases_under_bar_bar"], CASES_UNDER_BAR)
        self.assertEqual(declaration["latency_bar_seconds"], LATENCY_BAR_SECONDS)
        self.assertEqual(declaration["control_cases_bar"], CONTROL_CASES)
        predictors = declaration["predictors"]
        self.assertEqual(predictors["aliased_client"], ALIASED_CLIENT)
        self.assertEqual(predictors["resolving_client"], RESOLVING_CLIENT)
        self.assertEqual(predictors["aliased_minima_bar"], ROUGHNESS_MINIMA_MIN)
        self.assertEqual(predictors["aliased_barrier_bar"], ROUGHNESS_BARRIER_MIN)
        self.assertEqual(predictors["aliased_truth_minimum_fraction_bar"],
                         TRUTH_MINIMUM_FRACTION_MAX)
        self.assertEqual(predictors["resolving_minima_bar"], MOBILE_MINIMA_MAX)
        self.assertEqual(predictors["aliased_cases_under_bar_predicted"],
                         ONE_BIT_INSIDE_PREDICTED)

    def test_the_terminal_objective_is_exp007s(self):
        # The card's comparability claim: the continuation ends on exactly the objective EXP-007
        # optimised, so a difference in the result belongs to the continuation.
        self.assertAlmostEqual(SIGMA_SCHEDULE_CELLS[-1] * CANONICAL_PIXELS_PER_CELL,
                               SOFTEN_SIGMA_CANONICAL_PX, places=12)
        exp007 = json.loads((ROOT / "docs/exp007-template-mismatch.json").read_text(encoding="utf-8"))
        self.assertEqual(exp007["declaration"]["soften_sigma_canonical_px"],
                         SIGMA_SCHEDULE_CELLS[-1] * CANONICAL_PIXELS_PER_CELL)

    def test_every_case_starts_at_the_declared_perturbation_and_carries_a_full_path(self):
        start = [value for case in self.cases for value in case["start_errors_cells"]]
        self.assertAlmostEqual(statistics.fmean(start), 2.5, delta=0.10)
        for case in self.cases:
            self.assertEqual(len(case["start_errors_cells"]), 4)
            self.assertEqual(len(case["final_errors_cells"]), 4)
            self.assertEqual(len(case["control_errors_cells"]), 4)
            self.assertTrue(case["truth_in_family"], case["sample_id"])
            self.assertGreaterEqual(min(case["final_errors_cells"]), 0.0)
            self.assertGreater(case["matched_truth_residual"], 0.0)
            # The path reading is complete, and its two undefined cases are labelled, not dropped.
            self.assertEqual(case["path_samples"], PATH_SAMPLES)
            self.assertEqual(len(case["path_residual"]), PATH_SAMPLES)
            self.assertGreaterEqual(case["path_minima"], 0)
            self.assertLessEqual(case["path_minima"], PATH_SAMPLES - 2)
            self.assertEqual(case["path_gap_positive"], case["path_barrier"] is not None)
            if case["path_gap_positive"]:
                values = case["path_residual"]
                gap = values[0] - values[-1]
                self.assertAlmostEqual(case["path_barrier"],
                                       (max(values) - values[-1]) / gap, places=5)
                self.assertGreaterEqual(case["path_barrier"], 1.0 - 1e-3)
                # The declared 1% rule, re-decided per case.
                self.assertEqual(case["truth_is_path_minimum"],
                                 min(values) >= values[-1] - PATH_TRUTH_TOLERANCE * gap)
            else:
                self.assertFalse(case["truth_is_path_minimum"])
            for gain in case["gain"]:
                self.assertGreaterEqual(gain, GAIN_BOUNDS[0] - 1e-6)
                self.assertLessEqual(gain, GAIN_BOUNDS[1] + 1e-6)

    def test_every_published_summary_recomputes_from_the_cases(self):
        summary = self.data["summary"]
        final = [value for case in self.cases for value in case["final_errors_cells"]]
        start = [value for case in self.cases for value in case["start_errors_cells"]]
        latencies = [case["latency_seconds"] for case in self.cases]
        self.assertEqual(summary["cases"], len(self.cases))
        self.assertEqual(summary["corner_count"], len(final))
        self.assertAlmostEqual(summary["corner_mean_cells"], statistics.fmean(final), places=12)
        self.assertAlmostEqual(summary["corner_p95_cells"], _percentile(final, 95), places=5)
        self.assertEqual(summary["corner_max_cells"], max(final))
        self.assertAlmostEqual(summary["start_corner_mean_cells"], statistics.fmean(start),
                               places=12)
        self.assertEqual(summary["cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["final_errors_cells"]) <= BAR_MEAN))
        self.assertEqual(summary["cases_under_pass"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["final_errors_cells"]) <= PASS_MEAN))
        for name in ("plain_truth_residual", "plain_start_residual", "plain_final_residual",
                     "matched_truth_residual", "matched_start_residual", "matched_final_residual"):
            self.assertAlmostEqual(summary[f"{name}_mean"],
                                   statistics.fmean(case[name] for case in self.cases), places=10)
        self.assertAlmostEqual(summary["control_matched_residual_mean"],
                               statistics.fmean(case["control_matched_residual"]
                                                for case in self.cases), places=10)
        self.assertEqual(summary["family_membership"],
                         sum(1 for case in self.cases if case["truth_in_family"]))
        self.assertEqual(summary["gain_mean"],
                         [round(statistics.fmean(case["gain"][channel] for case in self.cases), 6)
                          for channel in range(3)])
        # The published latencies are rounded to six decimals; the comparison is made at exactly
        # that precision, so a rounding convention cannot pass or fail the contract.
        self.assertEqual(summary["latency_seconds"]["mean"], round(statistics.fmean(latencies), 6))
        self.assertEqual(summary["latency_seconds"]["median"], round(statistics.median(latencies), 6))
        self.assertAlmostEqual(summary["latency_seconds"]["p95"],
                               round(_percentile(latencies, 95), 6), places=6)
        self.assertEqual(summary["warps"]["max"], max(case["warps"] for case in self.cases))
        path = summary["path"]
        self.assertEqual(path["samples"], PATH_SAMPLES)
        self.assertEqual(path["cases"], len(self.cases))
        self.assertEqual(path["gap_positive_cases"],
                         sum(1 for case in self.cases if case["path_gap_positive"]))
        self.assertAlmostEqual(path["minima_mean"],
                               statistics.fmean(case["path_minima"] for case in self.cases),
                               places=10)
        self.assertAlmostEqual(path["truth_minimum_fraction"],
                               sum(1 for case in self.cases if case["truth_is_path_minimum"]) /
                               len(self.cases), places=10)
        for client, block in summary["per_client"].items():
            rows = [case for case in self.cases if case["client"] == client]
            self.assertEqual(block["cases"], len(rows))
            self.assertAlmostEqual(block["corner_mean_cells"],
                                   statistics.fmean(value for row in rows
                                                    for value in row["final_errors_cells"]),
                                   places=12)
            self.assertEqual(block["cases_under_bar"],
                             sum(1 for row in rows
                                 if statistics.fmean(row["final_errors_cells"]) <= BAR_MEAN))
            self.assertAlmostEqual(block["matched_truth_residual"],
                                   statistics.fmean(row["matched_truth_residual"] for row in rows),
                                   places=10)
            self.assertAlmostEqual(block["plain_truth_residual"],
                                   statistics.fmean(row["plain_truth_residual"] for row in rows),
                                   places=10)
            self.assertAlmostEqual(block["minima_mean"],
                                   statistics.fmean(row["path_minima"] for row in rows), places=10)
            gaps = [row["path_barrier"] for row in rows if row["path_barrier"] is not None]
            self.assertEqual(block["barrier_cases"], len(gaps))
            self.assertEqual(block["gap_positive_cases"],
                             sum(1 for row in rows if row["path_gap_positive"]))
            if gaps:
                self.assertAlmostEqual(block["barrier_mean"], statistics.fmean(gaps), places=5)
            else:
                self.assertIsNone(block["barrier_mean"])
            self.assertAlmostEqual(block["truth_minimum_fraction"],
                                   sum(1 for row in rows if row["truth_is_path_minimum"]) /
                                   len(rows), places=10)

    def test_the_controls_recompute_and_can_invalidate_the_reading(self):
        summary = self.data["summary"]
        control = summary["control"]
        self.assertEqual(control["cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN))
        self.assertAlmostEqual(control["corner_mean_cells"],
                               statistics.fmean(value for case in self.cases
                                                for value in case["control_errors_cells"]),
                               places=12)
        self.assertEqual(self.data["verdict"]["control_holds"],
                         control["cases_under_bar"] <= CONTROL_CASES)
        self.assertGreater(statistics.fmean(
            statistics.fmean(case["start_errors_cells"]) for case in self.cases), BAR_MEAN)

    def test_the_predictors_recompute_from_their_own_numbers(self):
        summary = self.data["summary"]
        predictions = self.data["predictions"]
        verdict = self.data["verdict"]
        aliased = summary["per_client"][ALIASED_CLIENT]
        resolving = summary["per_client"][RESOLVING_CLIENT]
        self.assertAlmostEqual(predictions["aliased_minima_mean"], aliased["minima_mean"],
                               places=10)
        self.assertAlmostEqual(predictions["aliased_truth_minimum_fraction"],
                               aliased["truth_minimum_fraction"], places=10)
        self.assertAlmostEqual(predictions["resolving_minima_mean"], resolving["minima_mean"],
                               places=10)
        if aliased["barrier_mean"] is None:
            self.assertIsNone(predictions["aliased_barrier_mean"])
        else:
            self.assertAlmostEqual(predictions["aliased_barrier_mean"], aliased["barrier_mean"],
                                   places=6)
        rough = (aliased["minima_mean"] >= ROUGHNESS_MINIMA_MIN and
                 aliased["barrier_mean"] is not None and
                 aliased["barrier_mean"] >= ROUGHNESS_BARRIER_MIN and
                 aliased["truth_minimum_fraction"] <= TRUTH_MINIMUM_FRACTION_MAX and
                 resolving["minima_mean"] <= MOBILE_MINIMA_MAX)
        self.assertEqual(predictions["P1_landscape_is_rough"], rough)
        self.assertEqual(predictions["one_bit_cases_under_bar"], aliased["cases_under_bar"])
        self.assertEqual(predictions["P2_continuation_moves_the_search"],
                         aliased["cases_under_bar"] >= ONE_BIT_INSIDE_PREDICTED)
        self.assertEqual(verdict["roughness_prediction_met"],
                         predictions["P1_landscape_is_rough"] and
                         predictions["P2_continuation_moves_the_search"])
        # The verdict is the corner error: a met predictor alone never makes the card pass.
        if not verdict["registration_mechanism"]:
            self.assertFalse(verdict["exp002_unblocked"])
            self.assertNotEqual(verdict["reading"], "continuation-recovers")

    def test_the_reading_is_re_decided_from_the_bars(self):
        summary = self.data["summary"]
        verdict = self.data["verdict"]
        decided = reading_registration(summary["corner_mean_cells"], summary["corner_p95_cells"],
                                       summary["cases_under_bar"],
                                       summary["latency_seconds"]["mean"])
        if verdict["control_holds"]:
            self.assertEqual(verdict["reading"], decided)
        else:
            self.assertEqual(verdict["reading"], "control-invalid")
        inside = (summary["corner_mean_cells"] <= PASS_MEAN and
                  summary["corner_p95_cells"] <= PASS_P95 and
                  summary["cases_under_bar"] >= CASES_UNDER_BAR)
        self.assertEqual(verdict["cost_bound"],
                         inside and summary["latency_seconds"]["mean"] > LATENCY_BAR_SECONDS)
        passed = decided == "continuation-recovers" and verdict["control_holds"]
        self.assertEqual(verdict["registration_mechanism"], passed)
        self.assertEqual(verdict["exp002_unblocked"], passed)
        self.assertEqual(verdict["wall_confirmed"], decided == "continuation-stalls")
        self.assertIn(verdict["reading"], ("continuation-recovers", "continuation-partial",
                                           "continuation-stalls", "control-invalid"))
        self.assertIn("corner", verdict["reason"])

    def test_the_receipt_records_its_sources_and_bound(self):
        self.assertEqual(self.data["status"], "complete")
        self.assertEqual(self.data["experiment"], "EXP-008")
        self.assertEqual(self.data["format"], "exp008-blur-continuation-receipt/1")
        for name in ("render_v3.py", "render_compare.py", "family_search.py", "appearance_match.py",
                     "blur_continuation.py", "refine.py", "exp008_blur_continuation.py",
                     "exp003_oracle_recovery.py"):
            digest = self.data["sources"][name]
            self.assertEqual(len(digest), 64)
            int(digest, 16)
        job = self.data["bounded_job"]
        self.assertEqual(job["memory_ceiling_bytes"], 1_610_612_736)
        self.assertGreater(job["elapsed_seconds"], 0.0)
        self.assertLess(job["elapsed_seconds"], job["wall_ceiling_seconds"])
        self.assertEqual(job["work_items"], DRAW_CASES)

    def test_the_shared_draw_and_bars_are_exp006s(self):
        exp006 = json.loads((ROOT / "docs/exp006-family-search.json").read_text(encoding="utf-8"))
        declaration = self.data["declaration"]
        self.assertEqual(declaration["levels"], exp006["declaration"]["levels"])
        self.assertEqual(declaration["seeds"], exp006["declaration"]["seeds"])
        self.assertEqual(declaration["sieve_portions"], exp006["declaration"]["sieve_portions"])
        self.assertEqual(declaration["box"], exp006["declaration"]["box"])
        self.assertEqual(declaration["start"], exp006["declaration"]["start"])
        self.assertEqual(declaration["bar_mean_cells"], exp006["declaration"]["bar_mean_cells"])
        self.assertEqual(declaration["pass_mean_cells"], exp006["declaration"]["pass_mean_cells"])
        self.assertEqual(self.data["population"]["draw_indices"],
                         exp006["population"]["draw_indices"])


if __name__ == "__main__":
    unittest.main()
