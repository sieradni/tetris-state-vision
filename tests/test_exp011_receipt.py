"""Contracts for the EXP-011 receipt.

Every published number must be re-derivable from the raw per-case rows: the escaped statistics, the
committed-answer baseline and its fidelity to EXP-008, the crest reaching, the line arithmetic, the
escape's bookkeeping, the per-client blocks, the branch decision (including the overshoot rule) and
the verdict. The receipt is the evidence, so a drifted harness or a hand-edited summary fails here.
"""

import json
import math
import statistics
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from exp003_oracle_recovery import draw_indices  # noqa: E402
from exp011_stronger_escape import (ALIASED_CLIENT, BAR_MEAN, BAR_P95, CASES_UNDER_BAR,  # noqa: E402
                                    CONTROL_CASES, CREST_CASES_PREDICTED,
                                    ESCAPE_CASES_PREDICTED, FIDELITY_TOLERANCE_CELLS,
                                    LATENCY_BAR_SECONDS, OVERSHOOT_IMPROVED_MIN, PASS_MEAN,
                                    PASS_P95, _percentile, overshoot, predictions,
                                    reading_registration, verdict)
from tetris_vision.basin_escape import LINE_SAMPLES  # noqa: E402
from tetris_vision.stronger_escape import ESCAPE_BOX_CELLS, RING_RADII_CELLS  # noqa: E402

RECEIPT = ROOT / "docs" / "exp011-stronger-escape.json"
EXP008 = ROOT / "docs" / "exp008-blur-continuation.json"
EXP006 = ROOT / "docs" / "exp006-family-search.json"


def load():
    with open(RECEIPT, encoding="utf-8") as stream:
        return json.load(stream)


class ShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]
        cls.cases = cls.report["cases"]

    def test_the_run_completed_on_the_shared_draw(self):
        self.assertEqual(self.report["status"], "complete")
        self.assertEqual(self.report["experiment"], "EXP-011")
        self.assertEqual(len(self.cases), 32)
        picks = draw_indices(self.report["population"]["visible_nonempty_cases"], 32)
        self.assertEqual(self.report["population"]["draw_indices"], picks)
        self.assertEqual(self.report["population"]["answers_from"],
                         "docs/exp008-blur-continuation.json")
        with open(EXP008, encoding="utf-8") as stream:
            previous = json.load(stream)
        self.assertEqual([case["sample_id"] for case in self.cases],
                         [case["sample_id"] for case in previous["cases"]])
        clients = {}
        for case in self.cases:
            clients[case["client"]] = clients.get(case["client"], 0) + 1
        self.assertEqual(clients, {"heldout_handheld_1bit": 12, "heldout_mobile_dark": 10,
                                   "heldout_custom_same": 10})

    def test_the_committed_answers_and_their_fidelity_are_rederived(self):
        with open(EXP008, encoding="utf-8") as stream:
            previous = json.load(stream)
        published = {case["sample_id"]: case for case in previous["cases"]}
        for case in self.cases:
            deviation = max(abs(left - right) for left, right in
                            zip(case["answer_errors_cells"],
                                published[case["sample_id"]]["final_errors_cells"]))
            self.assertAlmostEqual(case["fidelity_deviation_cells"], deviation, places=10)
            self.assertLessEqual(deviation, FIDELITY_TOLERANCE_CELLS)
        self.assertEqual(self.summary["fidelity"]["cases_within_tolerance"], 32)
        self.assertEqual(self.summary["fidelity"]["max_deviation_cells"],
                         max(case["fidelity_deviation_cells"] for case in self.cases))
        # The baseline means are the committed answers', and EXP-008 published the same per-client
        # means - the shortcut reproduces the search-run picture, not a nearby one.
        for client, entry in previous["summary"]["per_client"].items():
            theirs = statistics.fmean(
                [value for case in previous["cases"] if case["client"] == client
                 for value in case["final_errors_cells"]])
            self.assertAlmostEqual(self.summary["per_client"][client]["baseline_mean_cells"],
                                   theirs, places=9)

    def test_the_declaration_is_the_card(self):
        declaration = self.report["declaration"]
        self.assertEqual(tuple(declaration["escape"]["radii_cells"]), RING_RADII_CELLS)
        self.assertEqual(declaration["escape"]["box_cells"], ESCAPE_BOX_CELLS)
        self.assertEqual(declaration["escape"]["seed_count"], 16)
        self.assertTrue(declaration["translation_only"])
        self.assertEqual(declaration["line"]["samples"], LINE_SAMPLES)
        self.assertEqual(declaration["bar_mean_cells"], BAR_MEAN)
        self.assertEqual(declaration["bar_p95_cells"], BAR_P95)
        self.assertEqual(declaration["pass_mean_cells"], PASS_MEAN)
        self.assertEqual(declaration["pass_p95_cells"], PASS_P95)
        self.assertEqual(declaration["cases_under_bar_bar"], CASES_UNDER_BAR)
        self.assertEqual(declaration["latency_bar_seconds"], LATENCY_BAR_SECONDS)
        self.assertEqual(declaration["control_cases_bar"], CONTROL_CASES)
        self.assertEqual(declaration["fidelity_tolerance_cells"], FIDELITY_TOLERANCE_CELLS)
        self.assertEqual(declaration["predictors"]["overshoot_improved_min"],
                         OVERSHOOT_IMPROVED_MIN)
        with open(EXP006, encoding="utf-8") as stream:
            earlier = json.load(stream)
        self.assertEqual(earlier["declaration"]["bar_mean_cells"], BAR_MEAN)
        self.assertEqual(earlier["declaration"]["bar_p95_cells"], BAR_P95)
        self.assertEqual(earlier["declaration"]["cases_under_bar_bar"], CASES_UNDER_BAR)


class LineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load()["cases"]

    def test_every_line_reading_recomputes(self):
        for case in self.cases:
            line = case["line"]
            values = line["values"]
            self.assertEqual(len(values), LINE_SAMPLES)
            answer, truth = values[0], values[-1]
            gap = answer - truth
            self.assertEqual(line["gap_positive"], bool(gap > 1e-12))
            crest = max(range(len(values)), key=lambda index: values[index])
            distance = math.hypot(line["offsets_cells"][crest][0] - line["offsets_cells"][0][0],
                                  line["offsets_cells"][crest][1] - line["offsets_cells"][0][1])
            self.assertAlmostEqual(line["crest_cells"], distance, places=5)
            self.assertAlmostEqual(line["boundary_separation_cells"],
                                   2.0 * line["crest_cells"], places=5)
            if line["gap_positive"]:
                self.assertAlmostEqual(line["barrier_ratio"], (values[crest] - truth) / gap,
                                       places=5)
            else:
                self.assertIsNone(line["barrier_ratio"])
            minima = sum(1 for index in range(1, len(values) - 1)
                         if values[index] < values[index - 1] - 1e-9 and
                         values[index] < values[index + 1] - 1e-9)
            self.assertEqual(line["interior_minima"], minima)
            self.assertEqual(case["line"]["offsets_cells"][0], [0.0, 0.0])


class EscapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load()["cases"]

    def test_the_escape_bookkeeping_recomputes(self):
        for case in self.cases:
            escape = case["escape"]
            self.assertEqual(escape["seed_count"], 16)
            self.assertEqual(len(escape["seed_values"]), 16)
            self.assertAlmostEqual(escape["seed_value"], min(escape["seed_values"]), places=10)
            self.assertLessEqual(escape["escaped_value"], escape["seed_value"] + 1e-12)
            self.assertAlmostEqual(escape["answer_value"], case["line"]["answer_value"], places=10)
            self.assertEqual(escape["improved"],
                             bool(escape["escaped_value"] < escape["answer_value"] - 1e-12))
            self.assertEqual(escape["towards_truth"],
                             bool(escape["escaped_distance_cells"] <
                                  escape["answer_distance_cells"] - 1e-12))
            self.assertLessEqual(math.hypot(*escape["escaped_cells"]),
                                 ESCAPE_BOX_CELLS + 1e-6)
            self.assertEqual(case["evaluations"], LINE_SAMPLES + escape["evaluations"] +
                             case["control"]["evaluations"])

    def test_the_crest_reading_is_recomputable_from_the_line(self):
        for case in self.cases:
            escape = case["escape"]
            crest = case["line"]["crest_cells"]
            self.assertAlmostEqual(escape["crest_cells"], crest, places=6)
            self.assertEqual(escape["crossed_crest"],
                             bool(escape["escaped_distance_cells"] < crest))
            self.assertEqual(escape["crossed_crest"],
                             bool(escape["escaped_distance_cells"] <
                                  escape["answer_distance_cells"]) and escape["crossed_crest"])

    def test_the_control_is_the_same_budget_on_a_blind_template(self):
        summary = load()["summary"]
        cases = load()["cases"]
        blind = [value for case in cases for value in case["control_errors_cells"]]
        self.assertAlmostEqual(summary["control"]["corner_mean_cells"], statistics.fmean(blind),
                               places=9)
        self.assertEqual(summary["control"]["cases_under_bar"],
                         sum(1 for case in cases
                             if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN))
        for case in cases:
            self.assertEqual(case["control"]["seed_count"], 16)
            self.assertEqual(case["control"]["improved"],
                             bool(case["control"]["escaped_value"] <
                                  case["control"]["answer_value"] - 1e-12))


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]
        cls.cases = cls.report["cases"]

    def test_the_pooled_statistics_recompute(self):
        escaped = [value for case in self.cases for value in case["escaped_errors_cells"]]
        baseline = [value for case in self.cases for value in case["answer_errors_cells"]]
        summary = self.summary
        self.assertAlmostEqual(summary["escape_mean_cells"], statistics.fmean(escaped), places=9)
        self.assertAlmostEqual(summary["escape_p95_cells"], _percentile(escaped, 95), places=9)
        self.assertEqual(summary["escape_max_cells"], max(escaped))
        self.assertEqual(summary["escape_cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["escaped_errors_cells"]) <= BAR_MEAN))
        self.assertEqual(summary["escape_cases_under_pass"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["escaped_errors_cells"]) <= PASS_MEAN))
        self.assertEqual(summary["committed_cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["answer_errors_cells"]) <= BAR_MEAN))
        self.assertAlmostEqual(summary["baseline_mean_cells"], statistics.fmean(baseline), places=9)
        self.assertAlmostEqual(summary["baseline_p95_cells"], _percentile(baseline, 95), places=9)
        self.assertEqual(summary["improved_cases"],
                         sum(1 for case in self.cases if case["escape"]["improved"]))
        self.assertEqual(summary["towards_truth_cases"],
                         sum(1 for case in self.cases if case["escape"]["towards_truth"]))
        self.assertEqual(summary["crossed_cases"],
                         sum(1 for case in self.cases if case["escape"]["crossed_crest"]))
        self.assertAlmostEqual(summary["escape_distance_cells_mean"],
                               statistics.fmean(case["escape"]["escaped_distance_cells"]
                                                for case in self.cases), places=9)
        self.assertAlmostEqual(summary["answer_distance_cells_mean"],
                               statistics.fmean(case["escape"]["answer_distance_cells"]
                                                for case in self.cases), places=9)

    def test_the_barrier_statistics_recompute(self):
        summary = self.summary
        ratios = [case["line"]["barrier_ratio"] for case in self.cases
                  if case["line"]["barrier_ratio"] is not None]
        self.assertEqual(summary["barrier_ratio_cases"], len(ratios))
        self.assertAlmostEqual(summary["barrier_ratio_mean"], statistics.fmean(ratios), places=9)
        self.assertEqual(summary["barrier_cases_over_1_05"],
                         sum(1 for value in ratios if value > 1.05))
        self.assertAlmostEqual(summary["separation_cells_mean"],
                               statistics.fmean(case["line"]["boundary_separation_cells"]
                                                for case in self.cases), places=9)
        self.assertAlmostEqual(summary["interior_minima_mean"],
                               statistics.fmean(case["line"]["interior_minima"]
                                                for case in self.cases), places=9)
        self.assertEqual(summary["truth_is_line_minimum_cases"],
                         sum(1 for case in self.cases if case["line"]["truth_is_line_minimum"]))

    def test_the_per_client_blocks_recompute(self):
        for client in ("heldout_mobile_dark", "heldout_custom_same", ALIASED_CLIENT):
            rows = [case for case in self.cases if case["client"] == client]
            entry = self.summary["per_client"][client]
            escaped = [value for case in rows for value in case["escaped_errors_cells"]]
            self.assertEqual(entry["cases"], len(rows))
            self.assertAlmostEqual(entry["escape_mean_cells"], statistics.fmean(escaped), places=9)
            self.assertAlmostEqual(entry["escape_p95_cells"], _percentile(escaped, 95), places=9)
            self.assertAlmostEqual(entry["baseline_mean_cells"],
                                   statistics.fmean(value for case in rows
                                                    for value in case["answer_errors_cells"]),
                                   places=9)
            self.assertEqual(entry["escape_cases_at_bar"],
                             sum(1 for case in rows
                                 if statistics.fmean(case["escaped_errors_cells"]) <= BAR_MEAN and
                                 case["escape"]["improved"]))
            self.assertEqual(entry["crossed_cases"],
                             sum(1 for case in rows if case["escape"]["crossed_crest"]))
            self.assertEqual(entry["improved"], sum(1 for case in rows
                                                    if case["escape"]["improved"]))
            self.assertEqual(entry["towards"], sum(1 for case in rows
                                                   if case["escape"]["towards_truth"]))

    def test_the_predictors_verdict_and_branches_are_rederived(self):
        self.assertEqual(self.report["predictions"], predictions(self.summary))
        self.assertEqual(self.report["verdict"], verdict(self.summary))
        predicted = self.report["predictions"]
        alias = self.summary["per_client"][ALIASED_CLIENT]
        self.assertEqual(predicted["escape_cases"], alias["escape_cases_at_bar"])
        self.assertEqual(predicted["P1_the_escape_reaches_the_bar"],
                         predicted["escape_cases"] >= ESCAPE_CASES_PREDICTED)
        self.assertEqual(predicted["crest_cases"], alias["crossed_cases"])
        self.assertEqual(predicted["P2_the_escape_passes_the_crest"],
                         predicted["crest_cases"] >= CREST_CASES_PREDICTED)
        self.assertEqual(predicted["P3_the_shortcut_is_faithful"],
                         self.summary["fidelity"]["max_deviation_cells"] <=
                         FIDELITY_TOLERANCE_CELLS)
        self.assertEqual(predicted["overshoot"], overshoot(self.summary))
        self.assertEqual(predicted["overshoot"],
                         bool(alias["escape_mean_cells"] >= alias["baseline_mean_cells"] and
                              alias["improved"] < OVERSHOOT_IMPROVED_MIN))
        expected = ("shortcut-diverges" if not predicted["P3_the_shortcut_is_faithful"] else
                    "ridge-crossing-supported" if predicted["P1_the_escape_reaches_the_bar"] else
                    "crossed-without-reaching" if predicted["P2_the_escape_passes_the_crest"] else
                    "ridge-not-crossed")
        self.assertEqual(predicted["explanation"], expected)
        self.assertEqual(self.report["verdict"]["explanation"], expected)

    def test_the_reading_follows_the_declared_order(self):
        summary = self.summary
        expected = reading_registration(summary["escape_mean_cells"], summary["escape_p95_cells"],
                                        summary["escape_cases_under_bar"],
                                        summary["latency_seconds"]["mean"],
                                        summary["control"]["cases_under_bar"],
                                        overshoot(summary))
        if summary["fidelity"]["max_deviation_cells"] > FIDELITY_TOLERANCE_CELLS:
            expected = "shortcut-diverges"
        self.assertEqual(self.report["verdict"]["reading"], expected)
        self.assertEqual(self.report["verdict"]["control_holds"],
                         summary["control"]["cases_under_bar"] <= CONTROL_CASES)
        inside = (summary["escape_mean_cells"] <= PASS_MEAN and
                  summary["escape_p95_cells"] <= PASS_P95 and
                  summary["escape_cases_under_bar"] >= CASES_UNDER_BAR)
        self.assertEqual(self.report["verdict"]["cost_bound"],
                         inside and summary["latency_seconds"]["mean"] > LATENCY_BAR_SECONDS)

    def test_cost_is_published_separately_and_recomputes(self):
        latencies = [case["latency_seconds"] for case in self.cases]
        summary = self.summary
        self.assertAlmostEqual(summary["latency_seconds"]["mean"], statistics.fmean(latencies),
                               places=5)
        self.assertAlmostEqual(summary["latency_seconds"]["median"], statistics.median(latencies),
                               places=5)
        self.assertAlmostEqual(summary["latency_seconds"]["max"], max(latencies), places=5)
        self.assertEqual(set(summary["phase_seconds"]), {"line", "escape", "control"})
        self.assertAlmostEqual(summary["evaluations_mean"],
                               statistics.fmean(case["evaluations"] for case in self.cases),
                               delta=0.005)


if __name__ == "__main__":
    unittest.main()
