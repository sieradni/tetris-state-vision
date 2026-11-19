"""Contracts for the EXP-012 receipt.

Every published number must be re-derivable from the raw per-case rows: the consensus and value
statistics, the paired rule comparison, the distances (from the published truth quad and each
candidate's own quad), the cluster/support figures, the committed-answer baseline and its fidelity to
EXP-008, the cost block, and the branch decision the verdict reports.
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

import torch  # noqa: E402

from exp003_oracle_recovery import draw_indices  # noqa: E402
from exp012_basin_consensus import (ALIASED_CLIENT, BAR_MEAN, BAR_P95, BUDGET_MEAN_PREDICTED,  # noqa: E402
                                    CASES_UNDER_BAR, CONTROL_CASES, DIFFERING_CASES_PREDICTED,
                                    FIDELITY_TOLERANCE_CELLS, LATENCY_BAR_SECONDS, PASS_MEAN,
                                    PASS_P95, _percentile, predictions, reading_registration,
                                    verdict)
from tetris_vision.basin_consensus import (CLUSTER_CELLS, POLISH_LEVELS,  # noqa: E402
                                           SWEEP_LEVELS, SWEEP_OFFSETS_CELLS)
from tetris_vision.basin_escape import offset_of  # noqa: E402

RECEIPT = ROOT / "docs" / "exp012-basin-consensus.json"
EXP008 = ROOT / "docs" / "exp008-blur-continuation.json"


def load():
    with open(RECEIPT, encoding="utf-8") as stream:
        return json.load(stream)


def distance(quad_px, truth_px):
    du, dv = offset_of(torch.tensor(truth_px).mean(dim=0), torch.tensor(quad_px))
    return math.hypot(du, dv)


class ShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]
        cls.cases = cls.report["cases"]

    def test_the_run_completed_on_the_shared_draw(self):
        self.assertEqual(self.report["status"], "complete")
        self.assertEqual(self.report["experiment"], "EXP-012")
        self.assertEqual(len(self.cases), 32)
        picks = draw_indices(self.report["population"]["visible_nonempty_cases"], 32)
        self.assertEqual(self.report["population"]["draw_indices"], picks)
        with open(EXP008, encoding="utf-8") as stream:
            previous = json.load(stream)
        self.assertEqual([case["sample_id"] for case in self.cases],
                         [case["sample_id"] for case in previous["cases"]])
        clients = {}
        for case in self.cases:
            clients[case["client"]] = clients.get(case["client"], 0) + 1
        self.assertEqual(clients, {"heldout_handheld_1bit": 12, "heldout_mobile_dark": 10,
                                   "heldout_custom_same": 10})

    def test_the_committed_answers_and_the_fidelity_clause_recompute(self):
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
        self.assertAlmostEqual(self.summary["fidelity"]["max_deviation_cells"],
                               max(case["fidelity_deviation_cells"] for case in self.cases),
                               places=12)
        for client in previous["summary"]["per_client"]:
            theirs = statistics.fmean([value for case in previous["cases"]
                                       if case["client"] == client
                                       for value in case["final_errors_cells"]])
            self.assertAlmostEqual(self.summary["per_client"][client]["baseline_mean_cells"],
                                   theirs, places=9)

    def test_the_declaration_is_the_card(self):
        declaration = self.report["declaration"]
        self.assertEqual([tuple(offset) for offset in declaration["sweep"]["offsets_cells"]],
                         list(SWEEP_OFFSETS_CELLS))
        self.assertEqual([tuple(level) for level in declaration["sweep"]["levels"]],
                         list(SWEEP_LEVELS))
        self.assertEqual([tuple(level) for level in declaration["sweep"]["polish_levels"]],
                         list(POLISH_LEVELS))
        self.assertEqual(declaration["sweep"]["cluster_cells"], CLUSTER_CELLS)
        self.assertEqual(declaration["bar_mean_cells"], BAR_MEAN)
        self.assertEqual(declaration["bar_p95_cells"], BAR_P95)
        self.assertEqual(declaration["pass_mean_cells"], PASS_MEAN)
        self.assertEqual(declaration["pass_p95_cells"], PASS_P95)
        self.assertEqual(declaration["cases_under_bar_bar"], CASES_UNDER_BAR)
        self.assertEqual(declaration["latency_bar_seconds"], LATENCY_BAR_SECONDS)
        self.assertEqual(declaration["control_cases_bar"], CONTROL_CASES)
        self.assertEqual(declaration["fidelity_tolerance_cells"], FIDELITY_TOLERANCE_CELLS)
        self.assertEqual(declaration["predictors"]["budget_mean_predicted"], BUDGET_MEAN_PREDICTED)
        self.assertEqual(declaration["predictors"]["differing_cases_predicted"],
                         DIFFERING_CASES_PREDICTED)


class SweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.cases = cls.report["cases"]

    def test_every_published_distance_recomputes_from_the_published_quads(self):
        for case in self.cases:
            truth = case["truth_px"]
            self.assertAlmostEqual(case["answer_distance_cells"],
                                   distance(case["answer_quad_px"], truth), places=6)
            self.assertAlmostEqual(case["consensus_distance_cells"],
                                   distance(case["sweep"]["consensus"]["quad_px"], truth), places=6)
            self.assertAlmostEqual(
                case["consensus_landing_distance_cells"],
                distance(case["sweep"]["consensus"]["landing_quad_px"], truth), places=6)
            self.assertAlmostEqual(case["value_distance_cells"],
                                   distance(case["sweep"]["value"]["landing_quad_px"], truth),
                                   places=6)
            # The polish is a descent on the same declared loss, so it cannot raise the residual.
            if case["sweep"]["consensus"]["polish_steps"]:
                self.assertLessEqual(case["sweep"]["consensus"]["residual"],
                                     case["sweep"]["consensus"]["landing_residual"] + 1e-12)

    def test_the_sweep_publishes_a_landing_per_start(self):
        for case in self.cases:
            sweep = case["sweep"]
            self.assertEqual(sweep["offsets_cells"], [list(offset) for offset in SWEEP_OFFSETS_CELLS])
            self.assertEqual(len(sweep["landings"]), len(SWEEP_OFFSETS_CELLS))
            self.assertEqual([landing["start_offset_cells"] for landing in sweep["landings"]],
                             [list(offset) for offset in SWEEP_OFFSETS_CELLS])
            clusters = {landing["cluster"] for landing in sweep["landings"]}
            self.assertEqual(clusters, set(range(sweep["cluster_count"])))
            supports = [landing["cluster_support"] for landing in sweep["landings"]]
            self.assertEqual(max(supports), sweep["support"])
            self.assertEqual(sweep["consensus"]["landing_cluster_support"], sum(
                1 for landing in sweep["landings"]
                if landing["cluster"] == sweep["consensus"]["landing_cluster"]))

    def test_the_consensus_choice_is_the_largest_cluster(self):
        for case in self.cases:
            sweep = case["sweep"]
            landings = sweep["landings"]
            sizes = {}
            for landing in landings:
                sizes[landing["cluster"]] = sizes.get(landing["cluster"], 0) + 1
            # The consensus landing's cluster must be a maximal one, and within it the landing with
            # the lowest residual.
            best_support = max(sizes.values())
            chosen = sweep["consensus"]["landing_cluster"]
            self.assertEqual(sizes[chosen], best_support)
            self.assertEqual(sweep["support"], best_support)
            within = [landing for landing in landings if landing["cluster"] == chosen]
            self.assertAlmostEqual(sweep["consensus"]["landing_residual"],
                                   min(landing["residual"] for landing in within), places=12)

    def test_the_value_choice_is_the_lowest_residual_landing(self):
        for case in self.cases:
            sweep = case["sweep"]
            self.assertAlmostEqual(sweep["value"]["landing_residual"],
                                   min(landing["residual"] for landing in sweep["landings"]),
                                   places=12)
            self.assertEqual(case["paired"]["agree"],
                             sweep["consensus"]["landing_residual"] ==
                             sweep["value"]["landing_residual"])

    def test_the_paired_flags_follow_the_published_numbers(self):
        for case in self.cases:
            paired = case["paired"]
            self.assertEqual(paired["consensus_nearer"],
                             bool(case["consensus_landing_distance_cells"] <
                                  case["value_distance_cells"] - 1e-12))
            self.assertEqual(paired["consensus_better"],
                             bool(statistics.fmean(case["consensus_landing_errors_cells"]) <
                                  statistics.fmean(case["value_errors_cells"]) - 1e-12))
            self.assertEqual(paired["consensus_at_bar"],
                             bool(statistics.fmean(case["consensus_errors_cells"]) <= BAR_MEAN))
            self.assertEqual(paired["value_at_bar"],
                             bool(statistics.fmean(case["value_errors_cells"]) <= BAR_MEAN))

    def test_the_control_is_the_same_rule_on_a_blind_template(self):
        cases = load()["cases"]
        blind = [value for case in cases for value in case["control_errors_cells"]]
        summary = load()["summary"]
        self.assertAlmostEqual(summary["control"]["corner_mean_cells"], statistics.fmean(blind),
                               places=9)
        self.assertEqual(summary["control"]["cases_under_bar"],
                         sum(1 for case in cases
                             if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN))
        for case in cases:
            self.assertEqual(len(case["control"]["sweep"]["quad_px"]), 4)


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]
        cls.cases = cls.report["cases"]

    def test_the_pooled_statistics_recompute(self):
        consensus = [value for case in self.cases for value in case["consensus_errors_cells"]]
        value = [v for case in self.cases for v in case["value_errors_cells"]]
        baseline = [v for case in self.cases for v in case["answer_errors_cells"]]
        summary = self.summary
        self.assertAlmostEqual(summary["consensus_mean_cells"], statistics.fmean(consensus),
                               places=9)
        self.assertAlmostEqual(summary["consensus_p95_cells"], _percentile(consensus, 95),
                               places=9)
        self.assertEqual(summary["consensus_max_cells"], max(consensus))
        self.assertEqual(summary["consensus_cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["consensus_errors_cells"]) <= BAR_MEAN))
        self.assertEqual(summary["consensus_cases_under_pass"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["consensus_errors_cells"]) <= PASS_MEAN))
        self.assertAlmostEqual(summary["value_mean_cells"], statistics.fmean(value), places=9)
        self.assertAlmostEqual(summary["value_p95_cells"], _percentile(value, 95), places=9)
        self.assertEqual(summary["value_max_cells"], max(value))
        self.assertEqual(summary["value_cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["value_errors_cells"]) <= BAR_MEAN))
        self.assertAlmostEqual(summary["baseline_mean_cells"], statistics.fmean(baseline), places=9)
        self.assertAlmostEqual(summary["baseline_p95_cells"], _percentile(baseline, 95), places=9)
        self.assertEqual(summary["baseline_cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["answer_errors_cells"]) <= BAR_MEAN))

    def test_the_rule_statistics_recompute(self):
        summary = self.summary
        differing = [case for case in self.cases if not case["paired"]["agree"]]
        self.assertEqual(summary["differing_cases"], len(differing))
        self.assertEqual(summary["consensus_nearer_cases"],
                         sum(1 for case in differing if case["paired"]["consensus_nearer"]))
        self.assertEqual(summary["agree_cases"], len(self.cases) - len(differing))
        self.assertAlmostEqual(summary["support_mean"],
                               statistics.fmean(case["sweep"]["support"]
                                                for case in self.cases), places=9)
        self.assertEqual(summary["support_max"], max(case["sweep"]["support"]
                                                     for case in self.cases))
        self.assertAlmostEqual(summary["cluster_count_mean"],
                               statistics.fmean(case["sweep"]["cluster_count"]
                                                for case in self.cases), places=9)
        self.assertEqual(summary["single_cluster_cases"],
                         sum(1 for case in self.cases if case["sweep"]["cluster_count"] == 1))

    def test_the_distance_and_cost_blocks_recompute(self):
        summary = self.summary
        self.assertAlmostEqual(summary["consensus_distance_cells_mean"],
                               statistics.fmean(case["consensus_distance_cells"]
                                                for case in self.cases), places=9)
        self.assertAlmostEqual(summary["value_distance_cells_mean"],
                               statistics.fmean(case["value_distance_cells"]
                                                for case in self.cases), places=9)
        self.assertAlmostEqual(summary["answer_distance_cells_mean"],
                               statistics.fmean(case["answer_distance_cells"]
                                                for case in self.cases), places=9)
        latencies = [case["latency_seconds"] for case in self.cases]
        self.assertAlmostEqual(summary["latency_seconds"]["mean"], statistics.fmean(latencies),
                               places=6)
        self.assertAlmostEqual(summary["latency_seconds"]["max"], max(latencies), places=6)
        self.assertEqual(set(summary["phase_seconds"]), {"sweep", "control"})
        self.assertAlmostEqual(summary["evaluations_mean"],
                               statistics.fmean(case["evaluations"] for case in self.cases),
                               delta=0.005)

    def test_the_per_client_blocks_recompute(self):
        for client in ("heldout_mobile_dark", "heldout_custom_same", ALIASED_CLIENT):
            rows = [case for case in self.cases if case["client"] == client]
            entry = self.summary["per_client"][client]
            consensus = [v for case in rows for v in case["consensus_errors_cells"]]
            self.assertEqual(entry["cases"], len(rows))
            self.assertAlmostEqual(entry["consensus_mean_cells"], statistics.fmean(consensus),
                                   places=9)
            self.assertAlmostEqual(entry["consensus_p95_cells"], _percentile(consensus, 95),
                                   places=9)
            self.assertAlmostEqual(entry["baseline_mean_cells"],
                                   statistics.fmean(v for case in rows
                                                    for v in case["answer_errors_cells"]),
                                   places=9)
            self.assertEqual(entry["differing_cases"],
                             sum(1 for case in rows if not case["paired"]["agree"]))
            self.assertEqual(entry["consensus_nearer_cases"],
                             sum(1 for case in rows if not case["paired"]["agree"] and
                                 case["paired"]["consensus_nearer"]))
            self.assertEqual(entry["consensus_cases_at_bar"],
                             sum(1 for case in rows
                                 if statistics.fmean(case["consensus_errors_cells"]) <= BAR_MEAN))


class VerdictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]

    def test_the_predictors_are_rederived(self):
        predicted = predictions(self.summary)
        self.assertEqual(self.report["predictions"], predicted)
        alias = self.summary["per_client"][ALIASED_CLIENT]
        self.assertEqual(predicted["differing_cases"], alias["differing_cases"])
        self.assertEqual(predicted["consensus_nearer_cases"], alias["consensus_nearer_cases"])
        self.assertEqual(predicted["P1_the_rule_finds_the_truth_side"],
                         predicted["differing_cases"] >= DIFFERING_CASES_PREDICTED and
                         3 * predicted["consensus_nearer_cases"] >= 2 * predicted["differing_cases"])
        self.assertEqual(predicted["P1_inverted"],
                         predicted["differing_cases"] >= DIFFERING_CASES_PREDICTED and
                         2 * predicted["consensus_nearer_cases"] < predicted["differing_cases"])
        self.assertEqual(predicted["P2_the_consensus_answer_is_not_worse"],
                         alias["consensus_mean_cells"] <= alias["baseline_mean_cells"])
        self.assertEqual(predicted["P0_the_budget_is_not_enough"],
                         self.summary["consensus_mean_cells"] > BUDGET_MEAN_PREDICTED)
        self.assertEqual(predicted["P3_the_baseline_is_faithful"],
                         self.summary["fidelity"]["max_deviation_cells"] <=
                         FIDELITY_TOLERANCE_CELLS)
        expected = ("shortcut-diverges" if not predicted["P3_the_baseline_is_faithful"] else
                    "selection-rule-inverted" if predicted["P1_inverted"] else
                    "selection-rule-supported" if predicted["P1_the_rule_finds_the_truth_side"] else
                    "selection-rule-not-exercised")
        self.assertEqual(predicted["explanation"], expected)

    def test_the_branch_order_is_the_declared_one(self):
        summary = self.summary
        expected = reading_registration(summary)
        if summary["fidelity"]["max_deviation_cells"] > FIDELITY_TOLERANCE_CELLS:
            expected = "shortcut-diverges"
        self.assertEqual(self.report["verdict"]["reading"], expected)
        if summary["control"]["cases_under_bar"] > CONTROL_CASES:
            self.assertEqual(self.report["verdict"]["reading"], "control-invalid")
        if self.report["predictions"]["P1_inverted"]:
            self.assertIn(self.report["verdict"]["reading"],
                          {"search-consensus-inverts", "control-invalid", "shortcut-diverges"})
        self.assertEqual(self.report["verdict"]["control_holds"],
                         summary["control"]["cases_under_bar"] <= CONTROL_CASES)
        inside = (summary["consensus_mean_cells"] <= PASS_MEAN and
                  summary["consensus_p95_cells"] <= PASS_P95 and
                  summary["consensus_cases_under_bar"] >= CASES_UNDER_BAR)
        self.assertEqual(self.report["verdict"]["cost_bound"],
                         inside and summary["latency_seconds"]["mean"] > LATENCY_BAR_SECONDS)
        self.assertEqual(self.report["verdict"]["registration_mechanism"],
                         self.report["verdict"]["reading"] == "search-consensus-recovers")

    def test_a_pass_requires_the_mechanism_and_the_inside_bands(self):
        # Inside the pass bands but with the rule unexercised, the best the card may claim is the
        # partial reading: `recovers` is reserved for a pass the rule actually caused.
        summary = dict(self.summary)
        summary["consensus_mean_cells"] = PASS_MEAN
        summary["consensus_p95_cells"] = PASS_P95
        summary["consensus_cases_under_bar"] = CASES_UNDER_BAR
        summary["control"] = dict(summary["control"], cases_under_bar=0)
        if predictions(summary)["P1_the_rule_finds_the_truth_side"]:
            self.assertEqual(reading_registration(summary), "search-consensus-recovers")
        else:
            self.assertEqual(reading_registration(summary), "search-consensus-crosses-short")


if __name__ == "__main__":
    unittest.main()
