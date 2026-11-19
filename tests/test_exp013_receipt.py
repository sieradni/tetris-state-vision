"""Contracts for the EXP-013 receipt.

Every published number must be re-derivable from the raw per-case rows: the accepted, accept-all and
soft-only statistics, the agreement statistics, the distances (from the published candidate and truth
quads), the committed-answer baseline and its fidelity to EXP-008, the controls, the cost block, and
the branch decision the verdict reports. The receipt must also carry the tree it was produced from and
a harness hash that matches this tree, so a stale or orphaned receipt cannot be read as the result.
"""

import hashlib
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
from exp013_raster_agreement import (AGREEMENT_CELLS, BAR_MEAN, BAR_P95,  # noqa: E402
                                     BASELINE_TOLERANCE_CELLS, BUDGET_MEAN_PREDICTED,
                                     CASES_UNDER_BAR, CONTROL_CASES, DISAGREEMENTS_PREDICTED,
                                     FIDELITY_TOLERANCE_CELLS, LATENCY_BAR_SECONDS, PASS_MEAN,
                                     PASS_P95, SOFT_SIGMA_CELLS, _percentile, predictions,
                                     reading_registration, verdict)
from tetris_vision.basin_escape import offset_of  # noqa: E402
from tetris_vision.objective_profile import TERMINAL_SIGMA_CELLS  # noqa: E402
from tetris_vision.raster_agreement import AGREEMENT_CELLS as INSTRUMENT_AGREEMENT  # noqa: E402

RECEIPT = ROOT / "docs" / "exp013-raster-agreement.json"
EXP008 = ROOT / "docs" / "exp008-blur-continuation.json"
EXP012 = ROOT / "docs" / "exp012-basin-consensus.json"


def load():
    with open(RECEIPT, encoding="utf-8") as stream:
        return json.load(stream)


def _near(first, second, tolerance=1e-6):
    return max(abs(a - b) for left, right in zip(first, second)
               for a, b in zip(left, right)) <= tolerance


def distance(quad_px, truth_px):
    du, dv = offset_of(torch.tensor(truth_px).mean(dim=0), torch.tensor(quad_px))
    return math.hypot(du, dv)


class ProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()

    def test_the_receipt_comes_from_a_clean_tree_at_the_declared_commit(self):
        tree = self.report["tree"]
        self.assertEqual(tree["expect_head"], tree["head"])
        self.assertFalse(tree["dirty"])
        self.assertEqual(self.report["status"], "complete")
        self.assertEqual(self.report["experiment"], "EXP-013")

    def test_every_source_hash_matches_this_tree(self):
        for name, digest in self.report["sources"].items():
            candidates = [ROOT / "src" / "tetris_vision" / name, ROOT / "scripts" / name,
                          ROOT / "docs" / name, ROOT / name]
            found = next((path for path in candidates if path.exists()), None)
            self.assertIsNotNone(found, f"{name} is not in this tree")
            self.assertEqual(hashlib.sha256(found.read_bytes()).hexdigest(), digest, name)


class ShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]
        cls.cases = cls.report["cases"]

    def test_the_run_used_the_shared_draw_and_the_two_receipts(self):
        self.assertEqual(len(self.cases), 32)
        picks = draw_indices(self.report["population"]["visible_nonempty_cases"], 32)
        self.assertEqual(self.report["population"]["draw_indices"], picks)
        with open(EXP008, encoding="utf-8") as stream:
            previous = json.load(stream)
        with open(EXP012, encoding="utf-8") as stream:
            candidates = json.load(stream)
        self.assertEqual([case["sample_id"] for case in self.cases],
                         [case["sample_id"] for case in previous["cases"]])
        self.assertEqual([case["sample_id"] for case in self.cases],
                         [case["sample_id"] for case in candidates["cases"]])
        self.assertEqual(candidates["verdict"]["reading"], "search-consensus-stalls")
        clients = {}
        for case in self.cases:
            clients[case["client"]] = clients.get(case["client"], 0) + 1
        self.assertEqual(clients, {"heldout_handheld_1bit": 12, "heldout_mobile_dark": 10,
                                   "heldout_custom_same": 10})

    def test_the_candidate_set_is_EXP012s_published_quads(self):
        with open(EXP012, encoding="utf-8") as stream:
            previous = json.load(stream)
        published = {case["sample_id"]: case for case in previous["cases"]}
        for case in self.cases:
            row = published[case["sample_id"]]
            quads = [entry["quad_px"] for entry in case["candidates"]]
            self.assertEqual(case["candidates"][0]["name"], "committed_answer")
            self.assertEqual(quads[0], row["answer_quad_px"])
            declared = [row["answer_quad_px"], row["sweep"]["consensus"]["quad_px"]]
            declared += [landing["quad_px"] for landing in row["sweep"]["landings"]]
            declared += [row["sweep"]["consensus"]["landing_quad_px"],
                         row["sweep"]["value"]["landing_quad_px"]]
            for quad in quads:
                self.assertTrue(any(_near(quad, other) for other in declared))
            self.assertEqual(len(case["fine_scores"]), len(case["candidates"]))
            self.assertEqual(len(case["soft_scores"]), len(case["candidates"]))
            self.assertEqual(len(case["permuted_scores"]), len(case["candidates"]))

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
        for client in previous["summary"]["per_client"]:
            theirs = statistics.fmean([value for case in previous["cases"]
                                       if case["client"] == client
                                       for value in case["final_errors_cells"]])
            self.assertAlmostEqual(self.summary["per_client"][client]["baseline_mean_cells"],
                                   theirs, places=9)

    def test_the_declaration_is_the_card(self):
        declaration = self.report["declaration"]
        self.assertEqual(declaration["fine_sigma_cells"], float(TERMINAL_SIGMA_CELLS))
        self.assertEqual(declaration["soft_sigma_cells"], SOFT_SIGMA_CELLS)
        self.assertEqual(declaration["agreement_cells"], AGREEMENT_CELLS)
        self.assertEqual(AGREEMENT_CELLS, INSTRUMENT_AGREEMENT)
        bars = declaration["bars"]
        self.assertEqual(bars["bar_mean_cells"], BAR_MEAN)
        self.assertEqual(bars["bar_p95_cells"], BAR_P95)
        self.assertEqual(bars["pass_mean_cells"], PASS_MEAN)
        self.assertEqual(bars["pass_p95_cells"], PASS_P95)
        self.assertEqual(bars["cases_under_bar_bar"], CASES_UNDER_BAR)
        self.assertEqual(bars["latency_bar_seconds"], LATENCY_BAR_SECONDS)
        self.assertEqual(bars["control_cases_bar"], CONTROL_CASES)
        self.assertEqual(bars["fidelity_tolerance_cells"], FIDELITY_TOLERANCE_CELLS)
        self.assertEqual(declaration["predictors"]["disagreements_predicted"],
                         DISAGREEMENTS_PREDICTED)
        self.assertEqual(declaration["predictors"]["baseline_tolerance_cells"],
                         BASELINE_TOLERANCE_CELLS)
        self.assertEqual(declaration["predictors"]["budget_mean_predicted"], BUDGET_MEAN_PREDICTED)
        self.assertFalse(declaration["bounds"]["translation_only"])


class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load()["cases"]

    def test_every_gate_decision_follows_the_published_scores(self):
        for case in self.cases:
            fine = case["fine_scores"]
            soft = case["soft_scores"]
            gate = case["agreement"]
            self.assertEqual(gate["fine_index"], min(range(len(fine)),
                                                     key=lambda index: (fine[index], index)))
            self.assertEqual(gate["soft_index"], min(range(len(soft)),
                                                     key=lambda index: (soft[index], index)))
            first = case["candidates"][gate["fine_index"]]["quad_px"]
            second = case["candidates"][gate["soft_index"]]["quad_px"]
            cell = case["effective_cell_px"]
            measured = float(sum(math.dist(a, b) for a, b in zip(first, second)) / 4.0) / cell
            self.assertAlmostEqual(gate["winner_distance_cells"], measured, places=5)
            self.assertEqual(gate["agree"], bool(measured <= AGREEMENT_CELLS))
            self.assertEqual(gate["accepted_index"],
                             gate["fine_index"] if gate["agree"] else 0)
            self.assertEqual(gate["accepted_by_fallback"], not gate["agree"])
            self.assertEqual(gate["soft_nearer"],
                             bool(gate["soft_distance_cells"] < gate["fine_distance_cells"] - 1e-12))

    def test_every_distance_recomputes_from_the_published_quads(self):
        for case in self.cases:
            truth = case["truth_px"]
            self.assertAlmostEqual(case["answer_distance_cells"],
                                   distance(case["answer_quad_px"], truth), places=5)
            self.assertAlmostEqual(case["accepted_distance_cells"],
                                   distance(case["candidates"][case["agreement"]["accepted_index"]]
                                            ["quad_px"], truth), places=5)
            self.assertAlmostEqual(case["accept_all_distance_cells"],
                                   distance(case["accept_all"]["quad_px"], truth), places=5)
            self.assertAlmostEqual(case["soft_only_distance_cells"],
                                   distance(case["soft_only"]["quad_px"], truth), places=5)

    def test_the_controls_are_the_declared_ones(self):
        cases = load()["cases"]
        for case in cases:
            # The permuted control runs the same gate on the permuted soft scores.
            self.assertEqual(len(case["permuted_scores"]), len(case["candidates"]))
            gate = case["shuffled_gate"]
            self.assertEqual(gate["agree"], bool(gate["winner_distance_cells"] <=
                                                 AGREEMENT_CELLS))
            self.assertIn(gate["accepted_index"], range(len(case["candidates"])))
            # The blind control's price must be the price of the quad it accepted.
            self.assertEqual(case["candidates"][case["control"]["accepted_index"]]["quad_px"],
                             case["control"]["accepted_quad_px"])


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]
        cls.cases = cls.report["cases"]

    def _pooled(self, field):
        return [value for case in self.cases for value in case[field]]

    def test_the_pooled_statistics_recompute(self):
        summary = self.summary
        for name, field in (("accepted", "accepted_errors_cells"),
                            ("accept_all", "accept_all_errors_cells"),
                            ("soft_only", "soft_only_errors_cells"),
                            ("baseline", "answer_errors_cells")):
            pooled = self._pooled(field)
            self.assertAlmostEqual(summary[f"{name}_mean_cells"], statistics.fmean(pooled),
                                   places=9)
            self.assertAlmostEqual(summary[f"{name}_p95_cells"], _percentile(pooled, 95),
                                   places=9)
            # The three published maxima are the accepted, accept-all and baseline answers; the
            # soft-only comparison is published as mean, p95 and count only.
            if f"{name}_max_cells" in summary:
                self.assertEqual(summary[f"{name}_max_cells"], max(pooled))
        for name, field in (("accepted", "accepted_errors_cells"),
                            ("accept_all", "accept_all_errors_cells"),
                            ("soft_only", "soft_only_errors_cells"),
                            ("baseline", "answer_errors_cells")):
            self.assertEqual(summary[f"{name}_cases_under_bar"],
                             sum(1 for case in self.cases
                                 if statistics.fmean(case[field]) <= BAR_MEAN))
        self.assertEqual(summary["accepted_cases_under_pass"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["accepted_errors_cells"]) <= PASS_MEAN))

    def test_the_agreement_statistics_recompute(self):
        summary = self.summary
        differing = [case for case in self.cases if not case["agreement"]["agree"]]
        self.assertEqual(summary["disagreement_cases"], len(differing))
        self.assertEqual(summary["agreement_cases"], len(self.cases) - len(differing))
        self.assertEqual(summary["soft_nearer_cases"],
                         sum(1 for case in differing if case["agreement"]["soft_nearer"]))
        self.assertEqual(summary["fallback_cases"],
                         sum(1 for case in self.cases if case["agreement"]["accepted_by_fallback"]))
        self.assertAlmostEqual(summary["candidates_mean"],
                               statistics.fmean(case["candidate_count"] for case in self.cases),
                               places=9)

    def test_the_distance_cost_and_control_blocks_recompute(self):
        summary = self.summary
        self.assertAlmostEqual(summary["accepted_distance_cells_mean"],
                               statistics.fmean(case["accepted_distance_cells"]
                                                for case in self.cases), places=9)
        self.assertAlmostEqual(summary["accept_all_distance_cells_mean"],
                               statistics.fmean(case["accept_all_distance_cells"]
                                                for case in self.cases), places=9)
        self.assertAlmostEqual(summary["answer_distance_cells_mean"],
                               statistics.fmean(case["answer_distance_cells"]
                                                for case in self.cases), places=9)
        latencies = [case["latency_seconds"] for case in self.cases]
        self.assertAlmostEqual(summary["latency_seconds"]["mean"], statistics.fmean(latencies),
                               places=6)
        self.assertAlmostEqual(summary["latency_seconds"]["max"], max(latencies), places=6)
        self.assertEqual(set(summary["phase_seconds"]), {"score", "control"})
        self.assertAlmostEqual(summary["evaluations_mean"],
                               statistics.fmean(case["evaluations"] for case in self.cases),
                               delta=0.01)
        blind = [value for case in self.cases for value in case["control_errors_cells"]]
        self.assertAlmostEqual(summary["control"]["corner_mean_cells"], statistics.fmean(blind),
                               places=9)
        self.assertEqual(summary["control"]["cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN))
        self.assertAlmostEqual(summary["control"]["shuffled_mean_cells"],
                               statistics.fmean(statistics.fmean(case["shuffled_errors_cells"])
                                                for case in self.cases), places=9)
        self.assertEqual(summary["control"]["shuffled_cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["shuffled_errors_cells"]) <= BAR_MEAN))

    def test_the_per_client_blocks_recompute(self):
        for client in ("heldout_mobile_dark", "heldout_custom_same",
                       "heldout_handheld_1bit"):
            rows = [case for case in self.cases if case["client"] == client]
            entry = self.summary["per_client"][client]
            accepted = [value for case in rows for value in case["accepted_errors_cells"]]
            self.assertEqual(entry["cases"], len(rows))
            self.assertAlmostEqual(entry["accepted_mean_cells"], statistics.fmean(accepted),
                                   places=9)
            self.assertAlmostEqual(entry["accepted_p95_cells"], _percentile(accepted, 95),
                                   places=9)
            self.assertAlmostEqual(entry["baseline_mean_cells"],
                                   statistics.fmean(value for case in rows
                                                    for value in case["answer_errors_cells"]),
                                   places=9)
            self.assertEqual(entry["disagreements"],
                             sum(1 for case in rows if not case["agreement"]["agree"]))
            self.assertEqual(entry["soft_nearer"],
                             sum(1 for case in rows if not case["agreement"]["agree"] and
                                 case["agreement"]["soft_nearer"]))
            self.assertEqual(entry["accepted_cases_at_bar"],
                             sum(1 for case in rows
                                 if statistics.fmean(case["accepted_errors_cells"]) <= BAR_MEAN))


class VerdictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]

    def test_the_predictors_are_rederived(self):
        predicted = predictions(self.summary)
        self.assertEqual(self.report["predictions"], predicted)
        summary = self.summary
        alias = summary["per_client"][predicted["aliased_client"]]
        differing = summary["disagreement_cases"]
        nearer = summary["soft_nearer_cases"]
        self.assertEqual(predicted["P1_the_rasters_disagree"],
                         differing >= DISAGREEMENTS_PREDICTED)
        self.assertEqual(predicted["P2_the_soft_winner_is_nearer_the_truth"],
                         differing >= DISAGREEMENTS_PREDICTED and 3 * nearer >= 2 * differing)
        self.assertEqual(predicted["P1_inverted"],
                         differing >= DISAGREEMENTS_PREDICTED and 2 * nearer < differing)
        self.assertEqual(predicted["P3_the_gate_does_not_degrade_the_baseline"],
                         summary["accepted_mean_cells"] <= summary["baseline_mean_cells"] +
                         BASELINE_TOLERANCE_CELLS)
        self.assertEqual(predicted["P4_accept_all_fails_the_bar"],
                         summary["accept_all_mean_cells"] > BAR_MEAN)
        self.assertEqual(predicted["P0_the_candidate_set_cannot_reach_the_bar"],
                         summary["accepted_mean_cells"] > BUDGET_MEAN_PREDICTED)
        self.assertEqual(predicted["P5_the_baseline_is_faithful"],
                         summary["fidelity"]["max_deviation_cells"] <=
                         FIDELITY_TOLERANCE_CELLS)
        expected = ("shortcut-diverges" if not predicted["P5_the_baseline_is_faithful"] else
                    "raster-agreement-inverted" if predicted["P1_inverted"] else
                    "raster-agreement-supported"
                    if predicted["P2_the_soft_winner_is_nearer_the_truth"] else
                    "raster-agreement-not-exercised")
        self.assertEqual(predicted["explanation"], expected)

    def test_the_branch_order_is_the_declared_one(self):
        summary = self.summary
        expected = reading_registration(summary)
        if summary["fidelity"]["max_deviation_cells"] > FIDELITY_TOLERANCE_CELLS:
            expected = "shortcut-diverges"
        self.assertEqual(self.report["verdict"]["reading"], expected)
        if summary["control"]["cases_under_bar"] > CONTROL_CASES:
            self.assertEqual(self.report["verdict"]["reading"], "control-invalid")
        self.assertEqual(self.report["verdict"]["control_holds"],
                         summary["control"]["cases_under_bar"] <= CONTROL_CASES)
        self.assertEqual(self.report["verdict"]["shuffled_control_holds"],
                         summary["control"]["shuffled_cases_under_bar"] <=
                         summary["accepted_cases_under_bar"])
        self.assertEqual(self.report["verdict"]["registration_mechanism"],
                         self.report["verdict"]["reading"] == "raster-agreement-recovers")

    def test_a_pass_requires_the_rule(self):
        summary = dict(self.summary)
        summary["accepted_mean_cells"] = PASS_MEAN
        summary["accepted_p95_cells"] = PASS_P95
        summary["accepted_cases_under_bar"] = CASES_UNDER_BAR
        summary["control"] = dict(summary["control"], cases_under_bar=0)
        if predictions(summary)["P2_the_soft_winner_is_nearer_the_truth"]:
            self.assertEqual(reading_registration(summary), "raster-agreement-recovers")
        else:
            self.assertNotEqual(reading_registration(summary), "raster-agreement-recovers")


if __name__ == "__main__":
    unittest.main()
