"""Re-derive the committed EXP-005 receipt from its committed per-case evidence.

The receipt's two readings are separate claims and both are recomputed here: the residual's
ranking of the true quad (no search involved) and the declared descent's corner error. The
population is pinned to EXP-003's draw, and the summary is rebuilt from the per-case rows, so a
re-selected population, a dropped case or an edited verdict cannot pass.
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
from exp005_quad_refine import (BAR_MEAN, BAR_P95, DRAW_CASES, LATENCY_BAR_SECONDS,  # noqa: E402
                                PASS_MEAN, PASS_P95, RANKING_AUC_BAR, reading_descent,
                                reading_identifies)
from tetris_vision.quad_refine import START_OFFSETS  # noqa: E402

RECEIPT = ROOT / "docs/exp005-quad-refine.json"


class Exp005ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RECEIPT.read_text(encoding="utf-8"))

    def test_population_is_exp003s_draw(self):
        population = self.data["population"]
        self.assertEqual(population["p1_total_cases"], 328)
        self.assertEqual(population["visible_nonempty_cases"], 301)
        self.assertEqual(population["drawn_cases"], DRAW_CASES)
        self.assertEqual(population["draw_indices"], draw_indices(301, DRAW_CASES))
        self.assertEqual(len(self.data["cases"]), DRAW_CASES)
        self.assertEqual(len({case["sample_id"] for case in self.data["cases"]}), DRAW_CASES)

    def test_every_case_starts_at_the_declared_perturbation(self):
        expected = [sum(abs(value) ** 2 for value in offset) ** 0.5 for offset in START_OFFSETS]
        for case in self.data["cases"]:
            self.assertEqual(len(case["start_errors_cells"]), 4)
            self.assertEqual(len(case["final_errors_cells"]), 4)
            # A client's lattice is not exactly square (aspect 1.0-1.12), so a 2.5-cell corner
            # displacement lands between 2.3 and 2.8 pixels-per-effective-cell; the declared start
            # is 2.5 cells by construction and its pooled mean is checked below.
            for value in case["start_errors_cells"]:
                self.assertGreaterEqual(value, 2.3)
                self.assertLessEqual(value, 2.8)
            self.assertTrue(all(value >= 0 for value in case["final_errors_cells"]))
            self.assertEqual(len(expected), 4)
        start = [value for case in self.data["cases"] for value in case["start_errors_cells"]]
        self.assertAlmostEqual(statistics.fmean(start), 2.5, delta=0.05)

    def test_the_ranking_reading_is_recomputed_from_the_per_case_residuals(self):
        cases = self.data["cases"]
        for case in cases:
            expected = (1.0 if case["truth_residual"] < case["start_residual"] else
                        0.5 if case["truth_residual"] == case["start_residual"] else 0.0)
            self.assertEqual(case["ranking"], expected)
        summary = self.data["summary"]
        self.assertEqual(summary["ranking_auc"],
                         statistics.fmean(case["ranking"] for case in cases))
        self.assertEqual(summary["cases_ranked"],
                         sum(1 for case in cases if case["ranking"] == 1.0))
        self.assertEqual(self.data["verdict"]["identifies"],
                         reading_identifies(summary["ranking_auc"]))

    def test_every_summary_recomputes_from_the_cases(self):
        cases = self.data["cases"]
        summary = self.data["summary"]
        final = [value for case in cases for value in case["final_errors_cells"]]
        start = [value for case in cases for value in case["start_errors_cells"]]
        latencies = [case["latency_seconds"] for case in cases]
        self.assertEqual(summary["corner_count"], len(final))
        self.assertAlmostEqual(summary["corner_mean_cells"], statistics.fmean(final), places=12)
        self.assertAlmostEqual(summary["corner_p95_cells"], _percentile(final, 95), places=5)
        self.assertEqual(summary["corner_max_cells"], max(final))
        self.assertAlmostEqual(summary["start_corner_mean_cells"], statistics.fmean(start),
                               places=12)
        self.assertAlmostEqual(summary["start_corner_p95_cells"], _percentile(start, 95),
                               places=5)
        self.assertAlmostEqual(summary["latency_seconds"]["mean"],
                               statistics.fmean(latencies), places=6)
        self.assertAlmostEqual(summary["latency_seconds"]["median"],
                               statistics.median(latencies), places=6)
        self.assertAlmostEqual(summary["latency_seconds"]["p95"], _percentile(latencies, 95),
                               places=5)
        self.assertEqual(summary["warps"]["max"], max(case["warps"] for case in cases))
        for client, block in summary["per_client"].items():
            rows = [case for case in cases if case["client"] == client]
            self.assertEqual(block["cases"], len(rows))
            self.assertAlmostEqual(block["corner_mean_cells"],
                                   statistics.fmean(value for row in rows
                                                    for value in row["final_errors_cells"]),
                                   places=12)

    def test_the_descent_reading_and_the_verdict_follow_the_rule(self):
        summary = self.data["summary"]
        verdict = self.data["verdict"]
        self.assertEqual(verdict["descent"],
                         reading_descent(summary["corner_mean_cells"], summary["corner_p95_cells"],
                                         summary["latency_seconds"]["mean"]))
        self.assertEqual(verdict["bar_mean_cells"], BAR_MEAN)
        self.assertEqual(verdict["bar_p95_cells"], BAR_P95)
        self.assertEqual(verdict["pass_mean_cells"], PASS_MEAN)
        self.assertEqual(verdict["pass_p95_cells"], PASS_P95)
        self.assertEqual(verdict["ranking_auc_bar"], RANKING_AUC_BAR)
        self.assertEqual(verdict["latency_bar_seconds"], LATENCY_BAR_SECONDS)
        passed = (verdict["identifies"] == "geometry-identifies" and
                  verdict["descent"] == "descent-recovers")
        self.assertEqual(verdict["registration_mechanism"], passed)
        self.assertEqual(verdict["exp002_unblocked"], passed)
        if not passed:
            self.assertFalse(verdict["registration_mechanism"])
        # The committed reading is the mixed one, and it may not be reported as a pass.
        self.assertEqual(verdict["identifies"], "geometry-identifies")
        self.assertNotEqual(verdict["descent"], "descent-recovers")
        self.assertNotEqual(verdict["reading"], "quad-passes")
        self.assertLessEqual(summary["corner_mean_cells"], summary["start_corner_mean_cells"])

    def test_the_receipt_records_its_sources_and_bound(self):
        self.assertEqual(self.data["status"], "complete")
        self.assertEqual(self.data["experiment"], "EXP-005")
        for name in ("render_v3.py", "render_compare.py", "quad_refine.py", "refine.py",
                     "exp005_quad_refine.py", "exp003_oracle_recovery.py"):
            digest = self.data["sources"][name]
            self.assertEqual(len(digest), 64)
            int(digest, 16)
        self.assertEqual(self.data["bounded_job"]["memory_ceiling_bytes"], 1_610_612_736)
        self.assertLessEqual(self.data["summary"]["warps"]["max"], 1 + 25 + 7 * 3 * 16 + 1)


if __name__ == "__main__":
    unittest.main()
