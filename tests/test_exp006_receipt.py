"""Re-derive the committed EXP-006 receipt from its committed per-case rows.

The card asks one question - does the five-parameter family's search reach registration - and
reports three controls beside it. Every published summary is recomputed here from the per-case
corner errors, the reading is re-decided from the declared bars (not read back from the verdict),
and the controls are re-checked, so a re-selected population, a dropped case, an edited bar or a
verdict that reports a residual number instead of a corner error cannot pass.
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
from exp006_family_search import (BAR_MEAN, BAR_P95, CASES_UNDER_BAR, CONTROL_CASES,  # noqa: E402
                                  DRAW_CASES, LATENCY_BAR_SECONDS, PASS_MEAN, PASS_P95,
                                  control_holds, reading_registration)
from tetris_vision.family_search import (CENTRE_BOX_CELLS, LEVELS, ROTATION_BOX_DEGREES,  # noqa: E402
                                         ROTATION_SCAN_DEGREES, SCALE_BOX_FACTOR, SCALE_SEEDS,
                                         SIEVE_PORTIONS)

RECEIPT = ROOT / "docs/exp006-family-search.json"


class Exp006ReceiptTests(unittest.TestCase):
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

    def test_the_declaration_matches_the_committed_instrument(self):
        declaration = self.data["declaration"]
        self.assertEqual(declaration["levels"], [list(level) for level in LEVELS])
        self.assertEqual(declaration["sieve_portions"], SIEVE_PORTIONS)
        self.assertEqual(declaration["seeds"],
                         [[d, f] for d in ROTATION_SCAN_DEGREES for f in SCALE_SEEDS])
        self.assertEqual(declaration["box"]["centre_cells"], CENTRE_BOX_CELLS)
        self.assertEqual(declaration["box"]["rotation_degrees"], ROTATION_BOX_DEGREES)
        self.assertEqual(declaration["box"]["scale_factor"], SCALE_BOX_FACTOR)
        self.assertEqual(declaration["pass_mean_cells"], PASS_MEAN)
        self.assertEqual(declaration["bar_mean_cells"], BAR_MEAN)
        self.assertEqual(declaration["cases_under_bar_bar"], CASES_UNDER_BAR)
        self.assertEqual(declaration["latency_bar_seconds"], LATENCY_BAR_SECONDS)
        self.assertEqual(declaration["control_cases_bar"], CONTROL_CASES)

    def test_every_case_starts_at_the_declared_perturbation_and_is_solvable_in_family(self):
        start = [value for case in self.cases for value in case["start_errors_cells"]]
        self.assertAlmostEqual(statistics.fmean(start), 2.5, delta=0.10)
        for case in self.cases:
            self.assertEqual(len(case["start_errors_cells"]), 4)
            self.assertEqual(len(case["final_errors_cells"]), 4)
            self.assertEqual(len(case["control_errors_cells"]), 4)
            # The family's admission property: the truth is a rotated, anisotropically scaled
            # rectangle for every admitted case, so the search's family contains the answer.
            self.assertTrue(case["truth_in_family"], case["sample_id"])
            self.assertGreaterEqual(min(case["final_errors_cells"]), 0.0)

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
        self.assertEqual(summary["family_membership"],
                         sum(1 for case in self.cases if case["truth_in_family"]))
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

    def test_the_controls_recompute_and_can_invalidate_the_reading(self):
        summary = self.data["summary"]
        control = summary["control"]
        self.assertEqual(control["cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN))
        self.assertAlmostEqual(
            control["corner_mean_cells"],
            statistics.fmean(value for case in self.cases
                             for value in case["control_errors_cells"]), places=12)
        self.assertEqual(self.data["verdict"]["control_holds"],
                         control_holds(control["cases_under_bar"]))
        for case in self.cases:
            self.assertGreater(case["blind_residual"], 0.0)
        # The declared start is 2.5 cells out, so no reading is satisfiable by doing nothing.
        self.assertGreater(statistics.fmean(
            statistics.fmean(case["start_errors_cells"]) for case in self.cases), BAR_MEAN)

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
        passed = decided == "family-recovers" and verdict["control_holds"]
        self.assertEqual(verdict["registration_mechanism"], passed)
        self.assertEqual(verdict["exp002_unblocked"], passed)
        self.assertIn(verdict["reading"],
                      ("family-recovers", "family-partial", "family-stalls", "control-invalid"))
        self.assertIn("corner", verdict["reason"])

    def test_the_receipt_records_its_sources_and_bound(self):
        self.assertEqual(self.data["status"], "complete")
        self.assertEqual(self.data["experiment"], "EXP-006")
        for name in ("render_v3.py", "render_compare.py", "family_search.py", "refine.py",
                     "exp006_family_search.py", "exp003_oracle_recovery.py"):
            digest = self.data["sources"][name]
            self.assertEqual(len(digest), 64)
            int(digest, 16)
        self.assertEqual(self.data["bounded_job"]["memory_ceiling_bytes"], 1_610_612_736)
        # V-201: the receipt's own elapsed field was once negative because it mixed `time.time()`
        # with `time.monotonic()`, so it is checked as a duration against the declared wall cap.
        job = self.data["bounded_job"]
        self.assertGreater(job["elapsed_seconds"], 0.0)
        self.assertLess(job["elapsed_seconds"], job["wall_ceiling_seconds"])
        self.assertEqual(job["work_items"], DRAW_CASES)


if __name__ == "__main__":
    unittest.main()
