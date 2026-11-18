"""Contracts for the EXP-010 receipt.

The receipt is the evidence, so every published number must be re-derivable from the raw per-case
rows in the same file: the escaped and baseline statistics, the control, both basin predictors, the
fidelity clause that licenses the shortcut at all, the line reading's barrier arithmetic, the escape's
own bookkeeping, and the verdict. The committed answers are also checked against EXP-008's published
per-case corners, so the "no search was run" claim is a measurement rather than a promise.
"""

import json
import math
import statistics
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from exp003_oracle_recovery import draw_indices  # noqa: E402
from exp010_basin_escape import (ALIASED_CLIENT, BARRIER_CASES_PREDICTED,  # noqa: E402
                                 BAR_MEAN, BAR_P95, CASES_UNDER_BAR, CONTROL_CASES,
                                 ESCAPE_CASES_PREDICTED, FIDELITY_TOLERANCE_CELLS,
                                 LATENCY_BAR_SECONDS, PASS_MEAN, PASS_P95, _percentile,
                                 predictions, reading_registration, verdict)
from tetris_vision.basin_escape import (ESCAPE_BOX_CELLS, ESCAPE_RADII_CELLS,  # noqa: E402
                                        ESCAPE_STEPS_CELLS, ESCAPE_SWEEPS, LINE_SAMPLES)
from tetris_vision.family_search import corners_from_parameters  # noqa: E402

RECEIPT = ROOT / "docs" / "exp010-basin-escape.json"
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

    def test_the_run_completed_on_the_draw_with_committed_answers(self):
        self.assertEqual(self.report["status"], "complete")
        self.assertEqual(len(self.cases), 32)
        picks = draw_indices(self.report["population"]["visible_nonempty_cases"], 32)
        self.assertEqual(self.report["population"]["draw_indices"], picks)
        self.assertEqual(self.report["population"]["answers_from"], "docs/exp008-blur-continuation.json")
        with open(EXP008, encoding="utf-8") as stream:
            previous = json.load(stream)
        self.assertEqual([case["sample_id"] for case in self.cases],
                         [case["sample_id"] for case in previous["cases"]])
        clients = {}
        for case in self.cases:
            clients[case["client"]] = clients.get(case["client"], 0) + 1
        self.assertEqual(clients, {"heldout_handheld_1bit": 12, "heldout_mobile_dark": 10,
                                   "heldout_custom_same": 10})

    def test_the_answers_are_exp008s_and_the_fidelity_clause_is_recomputed(self):
        with open(EXP008, encoding="utf-8") as stream:
            previous = {case["sample_id"]: case for case in json.load(stream)["cases"]}
        for case in self.cases:
            published = previous[case["sample_id"]]["final_errors_cells"]
            deviation = max(abs(left - right) for left, right in
                            zip(case["answer_errors_cells"], published))
            self.assertAlmostEqual(case["fidelity_deviation_cells"], deviation, places=10)
            self.assertLessEqual(deviation, FIDELITY_TOLERANCE_CELLS)
            # The corner errors are the committed answer's own, so the baseline this card prices is
            # EXP-008's, not a re-measurement.
            self.assertEqual([round(value, 9) for value in case["answer_errors_cells"]],
                             [round(value, 9) for value in published])
        self.assertEqual(self.summary["fidelity"]["cases_within_tolerance"], 32)
        self.assertEqual(self.summary["fidelity"]["max_deviation_cells"],
                         max(case["fidelity_deviation_cells"] for case in self.cases))

    def test_the_declaration_is_the_card(self):
        declaration = self.report["declaration"]
        self.assertEqual(declaration["bar_mean_cells"], BAR_MEAN)
        self.assertEqual(declaration["bar_p95_cells"], BAR_P95)
        self.assertEqual(declaration["pass_mean_cells"], PASS_MEAN)
        self.assertEqual(declaration["pass_p95_cells"], PASS_P95)
        self.assertEqual(declaration["cases_under_bar_bar"], CASES_UNDER_BAR)
        self.assertEqual(declaration["latency_bar_seconds"], LATENCY_BAR_SECONDS)
        self.assertEqual(declaration["control_cases_bar"], CONTROL_CASES)
        self.assertEqual(declaration["fidelity_tolerance_cells"], FIDELITY_TOLERANCE_CELLS)
        self.assertTrue(declaration["translation_only"])
        self.assertEqual(declaration["line"]["samples"], LINE_SAMPLES)
        self.assertEqual(declaration["escape"]["radii_cells"], list(ESCAPE_RADII_CELLS))
        self.assertEqual(declaration["escape"]["steps_cells"], list(ESCAPE_STEPS_CELLS))
        self.assertEqual(declaration["escape"]["sweeps"], ESCAPE_SWEEPS)
        self.assertEqual(declaration["escape"]["box_cells"], ESCAPE_BOX_CELLS)
        with open(EXP006, encoding="utf-8") as stream:
            earlier = json.load(stream)
        self.assertEqual(earlier["declaration"]["bar_mean_cells"], BAR_MEAN)
        self.assertEqual(earlier["declaration"]["cases_under_bar_bar"], CASES_UNDER_BAR)


class LineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load()["cases"]

    def test_every_line_reading_recomputes_from_its_own_values(self):
        for case in self.cases:
            line = case["line"]
            values = line["values"]
            self.assertEqual(len(values), LINE_SAMPLES)
            self.assertEqual(len(line["offsets_cells"]), LINE_SAMPLES)
            answer, truth = values[0], values[-1]
            self.assertAlmostEqual(line["answer_value"], answer, places=10)
            self.assertAlmostEqual(line["truth_value"], truth, places=10)
            gap = answer - truth
            self.assertEqual(line["gap_positive"], bool(gap > 1e-12))
            crest = max(range(len(values)), key=lambda index: values[index])
            distance = math.hypot(line["offsets_cells"][crest][0] - line["offsets_cells"][0][0],
                                  line["offsets_cells"][crest][1] - line["offsets_cells"][0][1])
            self.assertAlmostEqual(line["crest_cells"], distance, places=5)
            self.assertAlmostEqual(line["boundary_separation_cells"],
                                   2.0 * line["crest_cells"], places=5)
            if line["gap_positive"]:
                self.assertAlmostEqual(line["barrier_ratio"],
                                       (values[crest] - truth) / gap, places=5)
            else:
                self.assertIsNone(line["barrier_ratio"])
            minima = sum(1 for index in range(1, len(values) - 1)
                         if values[index] < values[index - 1] - 1e-9 and
                         values[index] < values[index + 1] - 1e-9)
            self.assertEqual(line["interior_minima"], minima)
            self.assertEqual(line["truth_is_line_minimum"],
                             bool(truth <= min(values) + 0.01 * max(gap, 0.0)))

    def test_the_line_starts_at_the_answer_and_ends_at_the_truth(self):
        for case in self.cases:
            self.assertEqual(case["line"]["offsets_cells"][0], [0.0, 0.0])
            # The reading is taken about the answer's own centre and lattice, so its end point is
            # the truth's offset *in that lattice* - the same number the escape prices its
            # distance with. The published `answer_offset_cells` is in the truth's lattice, which
            # differs by the answer's own rotation and scale, so it is not asserted equal here.
            truth = case["line"]["offsets_cells"][-1]
            self.assertAlmostEqual(case["escape"]["answer_distance_cells"],
                                   math.hypot(*truth), delta=1e-6)


class EscapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.cases = cls.report["cases"]

    def test_every_escape_recomputes_from_its_own_seeds_and_steps(self):
        for case in self.cases:
            escape = case["escape"]
            self.assertEqual(len(escape["seed_values"]), len(escape["seed_values"]))
            self.assertAlmostEqual(escape["seed_value"], min(escape["seed_values"]), places=10)
            self.assertLessEqual(escape["escaped_value"], escape["seed_value"] + 1e-12)
            self.assertAlmostEqual(escape["answer_value"],
                                   case["line"]["answer_value"], places=10)
            self.assertEqual(escape["improved"],
                             bool(escape["escaped_value"] < escape["answer_value"] - 1e-12))
            self.assertEqual(escape["towards_truth"],
                             bool(escape["escaped_distance_cells"] <
                                  escape["answer_distance_cells"] - 1e-12))
            self.assertLessEqual(math.hypot(*escape["escaped_cells"]), ESCAPE_BOX_CELLS + 1e-6)
            self.assertEqual(case["evaluations"], LINE_SAMPLES + escape["evaluations"] +
                             case["control"]["evaluations"])

    def test_the_baseline_is_the_committed_answers(self):
        escaped = [value for case in self.cases for value in case["escaped_errors_cells"]]
        baseline = [value for case in self.cases for value in case["answer_errors_cells"]]
        summary = self.report["summary"]
        self.assertAlmostEqual(summary["escape_mean_cells"], statistics.fmean(escaped), places=9)
        self.assertAlmostEqual(summary["escape_p95_cells"], _percentile(escaped, 95), places=9)
        self.assertAlmostEqual(summary["baseline_mean_cells"], statistics.fmean(baseline), places=9)
        self.assertAlmostEqual(summary["baseline_p95_cells"], _percentile(baseline, 95), places=9)
        self.assertEqual(summary["escape_cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["escaped_errors_cells"]) <= BAR_MEAN))
        self.assertEqual(summary["improved_cases"],
                         sum(1 for case in self.cases if case["escape"]["improved"]))
        self.assertEqual(summary["towards_truth_cases"],
                         sum(1 for case in self.cases if case["escape"]["towards_truth"]))
        self.assertEqual(summary["escape_max_cells"], max(escaped))

    def test_the_basin_statistics_recompute(self):
        summary = self.report["summary"]
        ratios = [case["line"]["barrier_ratio"] for case in self.cases
                  if case["line"]["barrier_ratio"] is not None]
        self.assertEqual(summary["barrier_ratio_cases"], len(ratios))
        self.assertAlmostEqual(summary["barrier_ratio_mean"], statistics.fmean(ratios), places=9)
        self.assertEqual(summary["barrier_cases_over_1_05"],
                         sum(1 for value in ratios if value > 1.05))
        self.assertAlmostEqual(summary["separation_cells_mean"],
                               statistics.fmean(case["line"]["boundary_separation_cells"]
                                                for case in self.cases), places=9)
        self.assertEqual(summary["truth_is_line_minimum_cases"],
                         sum(1 for case in self.cases if case["line"]["truth_is_line_minimum"]))

    def test_the_control_is_the_same_budget_on_a_blind_template(self):
        summary = self.report["summary"]
        blind = [value for case in self.cases for value in case["control_errors_cells"]]
        self.assertAlmostEqual(summary["control"]["corner_mean_cells"], statistics.fmean(blind),
                               places=9)
        self.assertEqual(summary["control"]["cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN))
        for case in self.cases:
            self.assertEqual(case["control"]["improved"],
                             bool(case["control"]["escaped_value"] <
                                  case["control"]["answer_value"] - 1e-12))


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]
        cls.cases = cls.report["cases"]

    def test_the_per_client_blocks_recompute(self):
        for client in ("heldout_mobile_dark", "heldout_custom_same", ALIASED_CLIENT):
            rows = [case for case in self.cases if case["client"] == client]
            entry = self.summary["per_client"][client]
            escaped = [value for case in rows for value in case["escaped_errors_cells"]]
            self.assertEqual(entry["cases"], len(rows))
            self.assertAlmostEqual(entry["escape_mean_cells"], statistics.fmean(escaped), places=9)
            self.assertAlmostEqual(entry["escape_p95_cells"], _percentile(escaped, 95), places=9)
            self.assertEqual(entry["escape_cases_at_bar"],
                             sum(1 for case in rows
                                 if statistics.fmean(case["escaped_errors_cells"]) <= BAR_MEAN and
                                 case["escape"]["improved"]))
            self.assertEqual(entry["barrier_cases"],
                             sum(1 for case in rows
                                 if case["line"]["barrier_ratio"] is not None and
                                 case["line"]["barrier_ratio"] > 1.05))
            self.assertEqual(entry["improved"], sum(1 for case in rows if case["escape"]["improved"]))
            self.assertEqual(entry["towards"], sum(1 for case in rows
                                                   if case["escape"]["towards_truth"]))

    def test_the_predictors_and_verdict_are_rederived(self):
        self.assertEqual(self.report["predictions"], predictions(self.summary))
        self.assertEqual(self.report["verdict"], verdict(self.summary))
        predicted = self.report["predictions"]
        self.assertEqual(predicted["escape_cases"],
                         self.summary["per_client"][ALIASED_CLIENT]["escape_cases_at_bar"])
        self.assertEqual(predicted["P1_the_escape_reaches_the_bar"],
                         predicted["escape_cases"] >= ESCAPE_CASES_PREDICTED)
        self.assertEqual(predicted["barrier_cases"],
                         self.summary["per_client"][ALIASED_CLIENT]["barrier_cases"])
        self.assertEqual(predicted["P2_a_ridge_separates_the_basins"],
                         predicted["barrier_cases"] >= BARRIER_CASES_PREDICTED)
        self.assertEqual(predicted["P3_the_shortcut_is_faithful"],
                         self.summary["fidelity"]["max_deviation_cells"] <=
                         FIDELITY_TOLERANCE_CELLS)
        expected = ("shortcut-diverges" if not predicted["P3_the_shortcut_is_faithful"] else
                    "basin-selection-supported" if predicted["P1_the_escape_reaches_the_bar"] else
                    "ridge-blocked" if predicted["P2_a_ridge_separates_the_basins"] else
                    "basin-selection-unsupported")
        self.assertEqual(predicted["explanation"], expected)
        self.assertEqual(self.report["verdict"]["explanation"], expected)

    def test_the_reading_follows_the_bars_and_the_fidelity_clause(self):
        summary = self.summary
        expected = reading_registration(summary["escape_mean_cells"], summary["escape_p95_cells"],
                                        summary["escape_cases_under_bar"],
                                        summary["latency_seconds"]["mean"],
                                        summary["control"]["cases_under_bar"])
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
        self.assertEqual(set(summary["phase_seconds"]),
                         {"case_build", "line", "escape", "control"})
        # Published to two decimals, so the contract compares at that precision (V-205's lesson).
        self.assertAlmostEqual(summary["evaluations_mean"],
                               statistics.fmean(case["evaluations"] for case in self.cases),
                               delta=0.005)

    def test_every_case_prices_a_real_answer_quad(self):
        for case in self.cases:
            parameters = case["answer_parameters"]
            quad = corners_from_parameters(
                torch.tensor(parameters["centre"], dtype=torch.float32),
                torch.tensor(float(parameters["rotation_radians"]), dtype=torch.float32),
                torch.tensor(float(parameters["pixels_per_cell_u"]), dtype=torch.float32),
                torch.tensor(float(parameters["pixels_per_cell_v"]), dtype=torch.float32))
            self.assertEqual(tuple(quad.shape), (4, 2))
            self.assertTrue(torch.all(torch.isfinite(quad)))
            # The offset is a real displacement: it cannot exceed the answer's own corner error in
            # the same units, and it is bounded by the declared escape box's surroundings.
            self.assertLessEqual(math.hypot(*case["answer_offset_cells"]),
                                 max(case["answer_errors_cells"]) + 0.5)


if __name__ == "__main__":
    unittest.main()
