"""Re-derive the committed EXP-007 receipt from its committed per-case rows.

The card asks one question - does compensating for the independently drawn template move the
search on the aliased client - and reports the two pre-registered predictors beside the reading.
Every published summary is recomputed here from the per-case rows, the reading is re-decided from
the declared bars (not read back from the verdict), the two predictors are re-decided from their
own declared numbers, and the geometry-blind control is re-checked, so a re-selected population, a
dropped case, an edited bar or a predictor folded silently into the verdict cannot pass.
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
from exp007_template_mismatch import (ALIASED_CLIENT, BAR_MEAN, BAR_P95, CASES_UNDER_BAR,  # noqa: E402
                                      CONTROL_CASES, DRAW_CASES, LATENCY_BAR_SECONDS,
                                      MISMATCH_RATIO_TARGET, ONE_BIT_INSIDE_PREDICTED, PASS_MEAN,
                                      PASS_P95, RESOLVING_CLIENT, reading_registration)
from tetris_vision.appearance_match import (GAIN_BOUNDS, SOFTEN_SIGMA_CANONICAL_PX)  # noqa: E402
from tetris_vision.family_search import (CENTRE_BOX_CELLS, LEVELS, ROTATION_BOX_DEGREES,  # noqa: E402
                                         ROTATION_SCAN_DEGREES, SCALE_BOX_FACTOR, SCALE_SEEDS,
                                         SIEVE_PORTIONS)

RECEIPT = ROOT / "docs/exp007-template-mismatch.json"


class Exp007ReceiptTests(unittest.TestCase):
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
        self.assertEqual(declaration["sieve_portions"], SIEVE_PORTIONS)
        self.assertEqual(declaration["seeds"],
                         [[d, f] for d in ROTATION_SCAN_DEGREES for f in SCALE_SEEDS])
        self.assertEqual(declaration["box"]["centre_cells"], CENTRE_BOX_CELLS)
        self.assertEqual(declaration["box"]["rotation_degrees"], ROTATION_BOX_DEGREES)
        self.assertEqual(declaration["box"]["scale_factor"], SCALE_BOX_FACTOR)
        self.assertEqual(declaration["soften_sigma_canonical_px"], SOFTEN_SIGMA_CANONICAL_PX)
        self.assertEqual(GAIN_BOUNDS, (0.5, 2.0))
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
        self.assertEqual(predictors["matched_truth_floor_ratio_target"], MISMATCH_RATIO_TARGET)
        self.assertEqual(predictors["aliased_cases_under_bar_predicted"], ONE_BIT_INSIDE_PREDICTED)

    def test_every_case_starts_at_the_declared_perturbation_and_is_solvable_in_family(self):
        start = [value for case in self.cases for value in case["start_errors_cells"]]
        self.assertAlmostEqual(statistics.fmean(start), 2.5, delta=0.10)
        for case in self.cases:
            self.assertEqual(len(case["start_errors_cells"]), 4)
            self.assertEqual(len(case["final_errors_cells"]), 4)
            self.assertEqual(len(case["control_errors_cells"]), 4)
            self.assertTrue(case["truth_in_family"], case["sample_id"])
            self.assertGreaterEqual(min(case["final_errors_cells"]), 0.0)
            self.assertGreater(case["matched_truth_residual"], 0.0)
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
        for name in ("plain_truth_residual", "plain_start_residual", "matched_truth_residual",
                     "matched_start_residual", "matched_final_residual"):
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
        self.assertAlmostEqual(summary["latency_seconds"]["mean"],
                               statistics.fmean(latencies), places=6)
        self.assertAlmostEqual(summary["latency_seconds"]["median"],
                               statistics.median(latencies), places=6)
        self.assertAlmostEqual(summary["latency_seconds"]["p95"], _percentile(latencies, 95),
                               places=5)
        self.assertEqual(summary["warps"]["max"], max(case["warps"] for case in self.cases))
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
        # The declared start is 2.5 cells out, so no reading is satisfiable by doing nothing.
        self.assertGreater(statistics.fmean(
            statistics.fmean(case["start_errors_cells"]) for case in self.cases), BAR_MEAN)

    def test_the_predictors_recompute_from_their_own_numbers(self):
        summary = self.data["summary"]
        predictions = self.data["predictions"]
        verdict = self.data["verdict"]
        aliased = summary["per_client"][ALIASED_CLIENT]
        resolving = summary["per_client"][RESOLVING_CLIENT]
        ratio = aliased["matched_truth_residual"] / resolving["matched_truth_residual"]
        self.assertAlmostEqual(predictions["matched_truth_floor_ratio"], ratio, places=5)
        self.assertAlmostEqual(predictions["plain_truth_floor_ratio"],
                               aliased["plain_truth_residual"] / resolving["plain_truth_residual"],
                               places=5)
        self.assertEqual(predictions["P1_floor_is_the_mismatch"], ratio <= MISMATCH_RATIO_TARGET)
        self.assertEqual(predictions["one_bit_cases_under_bar"], aliased["cases_under_bar"])
        self.assertEqual(predictions["P2_mismatch_is_the_search_cause"],
                         aliased["cases_under_bar"] >= ONE_BIT_INSIDE_PREDICTED)
        self.assertEqual(verdict["mismatch_prediction_met"],
                         predictions["P1_floor_is_the_mismatch"] and
                         predictions["P2_mismatch_is_the_search_cause"])
        # The verdict is the corner error: a met predictor alone never makes the card pass.
        if not verdict["registration_mechanism"]:
            self.assertFalse(verdict["exp002_unblocked"])
            self.assertNotEqual(verdict["reading"], "matched-appearance-recovers")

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
        passed = decided == "matched-appearance-recovers" and verdict["control_holds"]
        self.assertEqual(verdict["registration_mechanism"], passed)
        self.assertEqual(verdict["exp002_unblocked"], passed)
        self.assertEqual(verdict["wall_confirmed"], decided == "compensation-stalls")
        self.assertIn(verdict["reading"], ("matched-appearance-recovers",
                                           "matched-appearance-partial", "compensation-stalls",
                                           "control-invalid"))
        self.assertIn("corner", verdict["reason"])

    def test_the_receipt_records_its_sources_and_bound(self):
        self.assertEqual(self.data["status"], "complete")
        self.assertEqual(self.data["experiment"], "EXP-007")
        self.assertEqual(self.data["format"], "exp007-template-mismatch-receipt/1")
        for name in ("render_v3.py", "render_compare.py", "family_search.py", "appearance_match.py",
                     "refine.py", "exp007_template_mismatch.py", "exp003_oracle_recovery.py"):
            digest = self.data["sources"][name]
            self.assertEqual(len(digest), 64)
            int(digest, 16)
        job = self.data["bounded_job"]
        self.assertEqual(job["memory_ceiling_bytes"], 1_610_612_736)
        self.assertGreater(job["elapsed_seconds"], 0.0)
        self.assertLess(job["elapsed_seconds"], job["wall_ceiling_seconds"])
        self.assertEqual(job["work_items"], DRAW_CASES)

    def test_the_frozen_exp006_instrument_is_compared_not_reused_as_a_verdict(self):
        # The card's comparability claim: this experiment changes the comparison only, so the
        # family schedule it declares must be exactly EXP-006's declared schedule.
        exp006 = json.loads((ROOT / "docs/exp006-family-search.json").read_text(encoding="utf-8"))
        declaration = self.data["declaration"]
        self.assertEqual(declaration["levels"], exp006["declaration"]["levels"])
        self.assertEqual(declaration["seeds"], exp006["declaration"]["seeds"])
        self.assertEqual(declaration["sieve_portions"], exp006["declaration"]["sieve_portions"])
        self.assertEqual(declaration["box"], exp006["declaration"]["box"])
        self.assertEqual(declaration["start"], exp006["declaration"]["start"])
        self.assertEqual(declaration["bar_mean_cells"], exp006["declaration"]["bar_mean_cells"])
        self.assertEqual(declaration["pass_mean_cells"], exp006["declaration"]["pass_mean_cells"])


if __name__ == "__main__":
    unittest.main()
