"""Re-derive the committed EXP-003 receipt from its committed per-case evidence.

The receipt is the experiment's evidence of record. These tests recompute every published summary
from the per-case rows, recompute the inventory draw from the population size, refuse a site whose
own label was unobservable, and re-check the pre-registered reading against its numeric rule - so a
re-selected population, an inflated recovery or a hand-edited verdict cannot pass.
"""

import json
import math
import statistics
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from exp003_oracle_recovery import (DRAW_CASES, LATENCY_BAR_SECONDS,  # noqa: E402
                                    RANKING_AUC_BAR, RECOVERY_BAR, RECOVERY_PASS, _percentile,
                                    draw_indices, reading)
from tetris_vision.render_compare import CELL_VALUES  # noqa: E402

RECEIPT = ROOT / "docs/exp003-oracle-recovery.json"
CELLS = 200


class Exp003ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RECEIPT.read_text(encoding="utf-8"))

    def test_population_is_exp001s_corner_visible_cases_with_a_declared_draw(self):
        population = self.data["population"]
        self.assertEqual(population["p1_total_cases"], 328)
        self.assertEqual(population["visible_cases"], 326)
        self.assertEqual(population["empty_cases"], 25)
        self.assertEqual(population["visible_nonempty_cases"], 301)
        self.assertEqual(population["drawn_cases"], DRAW_CASES)
        self.assertEqual(population["draw_indices"], draw_indices(301, DRAW_CASES))
        self.assertEqual(len(set(population["draw_indices"])), DRAW_CASES)
        self.assertEqual(len(self.data["cases"]), DRAW_CASES)
        self.assertEqual(len({case["sample_id"] for case in self.data["cases"]}), DRAW_CASES)
        self.assertEqual(sorted({case["client"] for case in self.data["cases"]}),
                         population["clients"])
        self.assertEqual(population["split_counts"],
                         {split: sum(1 for case in self.data["cases"] if case["split"] == split)
                          for split in ("development", "audit")})

    def test_every_site_was_applied_to_an_observable_label_and_scored_against_it(self):
        for case in self.data["cases"]:
            self.assertIn(len(case["sites"]), (1, 2))
            named = case["named_types"]
            # The retype half exists only where the client's ink names a type.
            self.assertEqual(len(case["sites"]), 2 if named else 1, case["sample_id"])
            kinds = [site["kind"] for site in case["sites"]]
            self.assertEqual(kinds, ["removed"] + (["retyped"] if named else []))
            for site in case["sites"]:
                self.assertIn(site["column"], range(10))
                self.assertIn(site["row"], range(20))
                self.assertNotEqual(site["expected"], "G")
                if site["kind"] == "retyped":
                    self.assertIsNotNone(site["expected"])

    def test_the_perturbation_was_real_and_fully_recovered(self):
        for case in self.data["cases"]:
            self.assertEqual(case["start_site_matches"], [False] * len(case["sites"]))
            self.assertEqual(case["final_site_matches"], [True] * len(case["sites"]))
            self.assertLess(case["start_cell_matches"], CELLS)
            self.assertEqual(case["final_cell_matches"], CELLS)

    def test_every_case_ranks_the_true_state_below_the_perturbed_one(self):
        for case in self.data["cases"]:
            self.assertLess(case["true_residual"], case["start_residual"])
            self.assertEqual(case["ranking"], 1.0)
            self.assertEqual(case["trace"][0]["step"], 1)
            sites = {(site["column"], site["row"]) for site in case["sites"]}
            for move in case["trace"]:
                self.assertIn((move["column"], move["row"]), sites)

    def test_the_loop_stayed_inside_its_declared_render_budget(self):
        declaration = self.data["declaration"]
        self.assertEqual(declaration["search"]["values"], list(CELL_VALUES))
        scans = declaration["search"]["scans"]
        propose = declaration["search"]["proposed_cells"]
        budget = 1 + scans * propose * (len(CELL_VALUES) - 1) + 2
        for case in self.data["cases"]:
            self.assertLessEqual(case["renders"], budget)
            self.assertLessEqual(len(case["trace"]), scans)
            self.assertLessEqual(len(case["scans"]), scans)

    def test_every_summary_recomputes_from_the_cases(self):
        cases = self.data["cases"]
        summary = self.data["summary"]
        sites = sum(len(case["sites"]) for case in cases)
        self.assertEqual(summary["sites"], sites)
        self.assertEqual(summary["sites_recovered"],
                         sum(sum(case["final_site_matches"]) for case in cases))
        self.assertEqual(summary["site_recovery_pooled"],
                         summary["sites_recovered"] / sites)
        self.assertEqual(summary["site_recovery_start"],
                         sum(sum(case["start_site_matches"]) for case in cases) / sites)
        self.assertAlmostEqual(summary["cell_exactness_pooled"],
                               sum(case["final_cell_matches"] for case in cases) / (CELLS * len(cases)),
                               places=12)
        self.assertAlmostEqual(summary["cell_exactness_start"],
                               sum(case["start_cell_matches"] for case in cases) / (CELLS * len(cases)),
                               places=12)
        self.assertEqual(summary["cases_fully_recovered"],
                         sum(1 for case in cases if all(case["final_site_matches"])))
        self.assertEqual(summary["cases_untouched"],
                         sum(1 for case in cases if not case["trace"]))
        self.assertAlmostEqual(summary["ranking_auc"],
                               statistics.fmean(case["ranking"] for case in cases), places=12)
        latencies = [case["latency_seconds"] for case in cases]
        self.assertAlmostEqual(summary["latency_seconds"]["mean"],
                               statistics.fmean(latencies), places=6)
        self.assertAlmostEqual(summary["latency_seconds"]["median"],
                               statistics.median(latencies), places=6)
        self.assertAlmostEqual(summary["latency_seconds"]["p95"],
                               _percentile(latencies, 95), places=5)
        self.assertEqual(summary["latency_seconds"]["max"], max(latencies))
        self.assertEqual(summary["renders"]["max"], max(case["renders"] for case in cases))
        for client, block in summary["per_client"].items():
            rows = [case for case in cases if case["client"] == client]
            self.assertEqual(block["cases"], len(rows))
            self.assertEqual(block["sites"], sum(len(row["sites"]) for row in rows))
            self.assertEqual(block["recovered"],
                             sum(sum(row["final_site_matches"]) for row in rows))

    def test_the_verdict_follows_the_pre_registered_rule(self):
        summary = self.data["summary"]
        verdict = self.data["verdict"]
        expected = reading(summary["site_recovery_pooled"], summary["ranking_auc"],
                           summary["latency_seconds"]["mean"])
        self.assertEqual(verdict["reading"], expected)
        self.assertEqual(expected, "recover-passes")
        self.assertEqual(verdict["recovery_bar"], RECOVERY_BAR)
        self.assertEqual(verdict["recovery_pass"], RECOVERY_PASS)
        self.assertEqual(verdict["ranking_auc_bar"], RANKING_AUC_BAR)
        self.assertEqual(verdict["latency_bar_seconds"], LATENCY_BAR_SECONDS)
        self.assertTrue(verdict["render_and_compare_admitted"])
        self.assertFalse(verdict["coverage_product_fallback"])
        self.assertGreaterEqual(summary["site_recovery_pooled"], RECOVERY_PASS)
        self.assertGreaterEqual(summary["ranking_auc"], RANKING_AUC_BAR)
        self.assertLessEqual(summary["latency_seconds"]["mean"], LATENCY_BAR_SECONDS)
        # The reading rule is a function of the three numbers, not of an assumption.
        self.assertEqual(reading(0.90, 0.95, 1.0), "recover-one-more-mechanism")
        self.assertEqual(reading(0.89, 0.95, 1.0), "recover-fails")
        self.assertEqual(reading(0.99, 0.89, 1.0), "recover-fails")
        self.assertEqual(reading(0.99, 0.95, 2.01), "recover-fails")

    def test_the_receipt_records_its_sources_and_bound(self):
        self.assertEqual(self.data["status"], "complete")
        self.assertEqual(self.data["experiment"], "EXP-003")
        self.assertEqual(self.data["date"], "2026-11-17")
        for name in ("play.py", "clients.py", "render_v3.py", "m2_stream_v3.py",
                     "render_compare.py", "refine.py", "exp003_oracle_recovery.py"):
            digest = self.data["sources"][name]
            self.assertEqual(len(digest), 64)
            int(digest, 16)
        self.assertEqual(self.data["bounded_job"]["memory_ceiling_bytes"], 1_610_612_736)
        for case in self.data["cases"]:
            self.assertTrue(math.isfinite(case["latency_seconds"]))
            self.assertGreater(case["latency_seconds"], 0.0)


if __name__ == "__main__":
    unittest.main()
