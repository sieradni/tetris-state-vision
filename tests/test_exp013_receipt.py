"""Contracts for the EXP-013 corrective receipt.

Every published number must be re-derivable from the raw per-case rows: the accepted, accept-all and
soft-only statistics, the agreement statistics, the distances (from the published candidate and truth
quads), the committed-answer baseline and its fidelity to EXP-008, **both controls priced from the
receipt's own quads**, the cost block, and the branch row the verdict reports. The receipt must also
carry the tree it was produced from, the pre-registration it amends, and a harness hash that matches
this tree, so a stale or orphaned receipt cannot be read as the result. The superseded `control-invalid`
receipt is preserved byte for byte and must keep its own (wrong) verdict.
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
                                     PASS_P95, POST_HOC, PRE_REGISTRATION_HEAD, SOFT_SIGMA_CELLS,
                                     _percentile, branch_row, predictions, reading_registration,
                                     verdict)
from tetris_vision.basin_escape import offset_of  # noqa: E402
from tetris_vision.objective_profile import TERMINAL_SIGMA_CELLS  # noqa: E402
from tetris_vision.quad_refine import corner_errors_cells  # noqa: E402
from tetris_vision.raster_agreement import AGREEMENT_CELLS as INSTRUMENT_AGREEMENT  # noqa: E402
from tetris_vision.raster_agreement import FALLBACK_INDEX  # noqa: E402
from tetris_vision.refine import frame_from_corners  # noqa: E402

# Re-issued twice: r2 on the committed tree after the device plumbing moved family_search.py's
# digest (V-219), then r3 at the head that carries this contract after the history rewrite made r2's
# recorded head unreachable (V-220). Every accuracy, agreement, control and verdict reading is
# identical across all three; only the wall-clock latencies and the recorded head differ. The
# earlier receipts are preserved unmodified as historical artifacts.
RECEIPT = ROOT / "docs" / "exp013-raster-agreement-r3.json"
SUPERSEDED = ROOT / "docs" / "exp013-raster-agreement-r1-control-invalid.json"
SUPERSEDED_SHA256 = "008c90739d7eb95eafc6d36bd9173a2555071a5a8feb7737cd82abc5f48b4565"
EXP008 = ROOT / "docs" / "exp008-blur-continuation.json"
EXP012 = ROOT / "docs" / "exp012-basin-consensus.json"


def load(path=RECEIPT):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _near(first, second, tolerance=1e-6):
    return max(abs(a - b) for left, right in zip(first, second)
               for a, b in zip(left, right)) <= tolerance


def distance(quad_px, truth_px):
    du, dv = offset_of(torch.tensor(truth_px).mean(dim=0), torch.tensor(quad_px))
    return math.hypot(du, dv)


def price(case, quad_px):
    """The campaign's corner errors of any published quad, from the receipt alone."""
    size = torch.tensor([float(case["image_size"][0]), float(case["image_size"][1])])
    truth = torch.tensor(case["truth_px"], dtype=torch.float32)
    base = frame_from_corners(truth / size)
    return [float(value) for value in corner_errors_cells(
        frame_from_corners(torch.as_tensor(quad_px, dtype=torch.float32) / size), base,
        case["effective_cell_px"], tuple(case["image_size"]))]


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

    def test_the_receipt_names_the_pre_registration_it_amends(self):
        amendment = self.report["instrument_amendment"]
        self.assertEqual(amendment["pre_registration_head"], PRE_REGISTRATION_HEAD)
        self.assertTrue(amendment["thresholds_bar_predictors_candidates_unchanged"])
        self.assertEqual(amendment["supersedes"],
                         "docs/exp013-raster-agreement-r1-control-invalid.json")
        self.assertNotEqual(self.report["tree"]["head"], PRE_REGISTRATION_HEAD)
        # The pre-registration commit is an ancestor of the correcting one, not a sibling.
        import subprocess

        ancestry = subprocess.run(("git", "merge-base", "--is-ancestor", PRE_REGISTRATION_HEAD,
                                  self.report["tree"]["head"]), cwd=ROOT)
        self.assertEqual(ancestry.returncode, 0)

    def test_every_source_hash_matches_this_tree(self):
        for name, digest in self.report["sources"].items():
            candidates = [ROOT / "src" / "tetris_vision" / name, ROOT / "scripts" / name,
                          ROOT / "docs" / name, ROOT / name]
            found = next((path for path in candidates if path.exists()), None)
            self.assertIsNotNone(found, f"{name} is not in this tree")
            self.assertEqual(hashlib.sha256(found.read_bytes()).hexdigest(), digest, name)

    def test_the_superseded_receipt_is_preserved_unmodified(self):
        self.assertTrue(SUPERSEDED.exists())
        self.assertEqual(hashlib.sha256(SUPERSEDED.read_bytes()).hexdigest(), SUPERSEDED_SHA256)
        old = load(SUPERSEDED)
        # Preserved as written: its verdict must still be the wrong one it landed.
        self.assertEqual(old["verdict"]["reading"], "control-invalid")
        self.assertFalse(old["verdict"]["control_holds"])
        self.assertEqual(old["format"], "exp013-raster-agreement-receipt/1")
        self.assertEqual(old["summary"]["control"]["cases_under_bar"],
                         sum(1 for case in old["cases"]
                             if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN))
        # And it is labelled superseded where the campaign cites it.
        card = (ROOT / "docs" / "EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
        narrative = (ROOT / "docs" / "EXP013_RASTER_AGREEMENT.md").read_text(encoding="utf-8")
        self.assertIn("superseded", card.lower())
        self.assertIn("exp013-raster-agreement-r1-control-invalid.json", narrative)

    def test_the_post_hoc_clause_is_declared_and_marked(self):
        self.assertEqual(self.report["post_hoc"], POST_HOC)
        found = self.report["verdict"]["post_hoc"]
        self.assertEqual(found["label"], POST_HOC["label"])
        self.assertEqual(found["applies"],
                         self.report["predictions"]["explanation_post_hoc"])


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
        self.assertIn("1.20", declaration["bounds"]["note"])
        self.assertIn("not used as a selection signal", declaration["bounds"]["note"])
        self.assertIn("fallback disabled", declaration["control_pricing"])

    def test_the_accepted_answers_are_unchanged_by_the_control_fix(self):
        """Only control pricing moved: the gate's own output must match the superseded receipt."""
        old = load(SUPERSEDED)
        previous = {case["sample_id"]: case for case in old["cases"]}
        for case in self.cases:
            theirs = previous[case["sample_id"]]
            self.assertEqual(case["accepted_errors_cells"], theirs["accepted_errors_cells"])
            self.assertEqual(case["accept_all_errors_cells"], theirs["accept_all_errors_cells"])
            self.assertEqual(case["soft_only_errors_cells"], theirs["soft_only_errors_cells"])
            self.assertEqual(case["agreement"]["accepted_index"],
                             theirs["agreement"]["accepted_index"])
            self.assertEqual(case["fine_scores"], theirs["fine_scores"])
            self.assertEqual(case["soft_scores"], theirs["soft_scores"])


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
                             gate["fine_index"] if gate["agree"] else FALLBACK_INDEX)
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

    def test_the_blind_control_is_priced_on_the_rules_own_winner(self):
        """V-213: no case may price the control on the fallback publication."""
        committed_winners = 0
        for case in self.cases:
            control = case["control"]
            self.assertFalse(control["fallback"])
            self.assertTrue(control["fallback_disabled"])
            self.assertEqual(control["accepted_index"], control["fine_index"])
            self.assertEqual(control["winner_is_committed"],
                             control["accepted_index"] == FALLBACK_INDEX)
            self.assertEqual(control["accepted_quad_px"],
                             case["candidates"][control["accepted_index"]]["quad_px"])
            # The recorded price is the price of that winner, recomputed from the receipt's quads.
            measured = price(case, control["accepted_quad_px"])
            for left, right in zip(case["control_errors_cells"], measured):
                self.assertAlmostEqual(left, right, places=6)
            committed_winners += int(control["winner_is_committed"])
        self.assertGreater(committed_winners, 0)
        self.assertLess(committed_winners, len(self.cases))
        summary = load()["summary"]
        self.assertEqual(summary["control"]["winner_is_committed_cases"], committed_winners)
        self.assertTrue(summary["control"]["fallback_disabled"])
        # The control is not the baseline: its pooled price must differ from the committed answers'.
        self.assertNotAlmostEqual(summary["control"]["corner_mean_cells"],
                                  summary["baseline_mean_cells"], places=6)
        self.assertGreater(summary["control"]["corner_mean_cells"], BAR_MEAN)

    def test_the_controls_are_the_declared_ones(self):
        for case in self.cases:
            # The permuted control runs the same rule on the permuted soft scores, priced on its
            # own winner: same key set as the blind control, no fallback.
            self.assertEqual(len(case["permuted_scores"]), len(case["candidates"]))
            gate = case["shuffled_gate"]
            permuted = case["permuted_scores"]
            self.assertEqual(gate["fine_index"], min(range(len(permuted)),
                                                     key=lambda index: (case["fine_scores"][index],
                                                                        index)))
            self.assertFalse(gate["fallback"])
            self.assertEqual(gate["accepted_index"], gate["fine_index"])
            self.assertEqual(gate["agree"], bool(gate["winner_distance_cells"] <=
                                                 AGREEMENT_CELLS))
            measured = price(case, case["candidates"][gate["accepted_index"]]["quad_px"])
            for left, right in zip(case["shuffled_errors_cells"], measured):
                self.assertAlmostEqual(left, right, places=6)


class ControlPricingTests(unittest.TestCase):
    """The corrected controls, re-derived from the receipt alone (V-213, V-215)."""

    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.cases = cls.report["cases"]
        cls.summary = cls.report["summary"]

    def test_the_blind_control_cannot_borrow_the_baseline(self):
        """Every inside-bar blind case is a blind selection, not the committed answer handed over."""
        inside = [case for case in self.cases
                  if statistics.fmean(case["control_errors_cells"]) <= BAR_MEAN]
        committed = [case for case in inside if case["control"]["winner_is_committed"]]
        # Priced on the winner: some cases are the blind raster choosing the committed answer, and at
        # least one is a different candidate - so the control is selecting, not inheriting.
        self.assertEqual(len(committed), 3)
        self.assertEqual(len(inside), 4)
        self.assertTrue(any(not case["control"]["winner_is_committed"] for case in inside))
        # The superseded pricing (the fallback's publication) would have counted one more.
        superseded = [case for case in self.cases
                      if statistics.fmean(price(case, case["candidates"]
                                                [case["control"]["fallback_publication_index"]]
                                                ["quad_px"])) <= BAR_MEAN]
        self.assertEqual(len(superseded), 5)
        self.assertNotEqual([case["sample_id"] for case in inside],
                            [case["sample_id"] for case in superseded])

    def test_the_permuted_control_is_rederived_in_both_pricing_forms(self):
        """V-215: winner pricing makes the permuted control equal accept-all by construction.

        The declared control is the *gate* with a permuted soft raster, so its own publication (fine
        winner when the permuted raster agrees, committed answer otherwise) is recomputed here; both
        forms land the same number of cases at the bar, so the verdict's permuted check is invariant
        to the pricing defect.
        """
        published, winners = [], []
        for case in self.cases:
            gate = case["shuffled_gate"]
            self.assertEqual(gate["accepted_index"], gate["fine_index"])
            self.assertFalse(gate["fallback"])
            self.assertAlmostEqual(
                statistics.fmean(case["shuffled_errors_cells"]),
                statistics.fmean(price(case, case["candidates"][gate["accepted_index"]]
                                       ["quad_px"])), places=6)
            index = gate["fine_index"] if gate["agree"] else FALLBACK_INDEX
            published.append(statistics.fmean(price(case, case["candidates"][index]["quad_px"])))
            winners.append(statistics.fmean(case["shuffled_errors_cells"]))
        self.assertLess(statistics.fmean(published), statistics.fmean(winners))
        self.assertEqual(sum(1 for value in published if value <= BAR_MEAN),
                         sum(1 for value in winners if value <= BAR_MEAN))
        self.assertAlmostEqual(statistics.fmean(winners), self.summary["accept_all_mean_cells"],
                               places=9)
        self.assertAlmostEqual(self.summary["control"]["shuffled_mean_cells"],
                               statistics.fmean(winners), places=9)
        self.assertEqual(self.summary["control"]["shuffled_cases_under_bar"],
                         sum(1 for value in winners if value <= BAR_MEAN))
        # The permuted control agrees with the fine winner in only a handful of cases, which is what
        # makes it a control at all.
        self.assertEqual(sum(1 for case in self.cases if case["shuffled_gate"]["agree"]), 5)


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
            if f"{name}_max_cells" in summary:
                self.assertEqual(summary[f"{name}_max_cells"], max(pooled))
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
        self.assertAlmostEqual(summary["control"]["case_mean_cells"],
                               statistics.fmean(statistics.fmean(case["control_errors_cells"])
                                                for case in self.cases), places=9)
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
        ambiguous = (predicted["P1_the_rasters_disagree"] and
                     not predicted["P2_the_soft_winner_is_nearer_the_truth"] and
                     not predicted["P1_inverted"])
        self.assertEqual(predicted["explanation_post_hoc"], ambiguous)
        self.assertEqual(predicted["explanation"], POST_HOC["label"] if ambiguous else
                         predicted["explanation"])

    def test_the_branch_order_is_the_declared_one(self):
        summary = self.summary
        expected = reading_registration(summary)
        if summary["fidelity"]["max_deviation_cells"] > FIDELITY_TOLERANCE_CELLS:
            expected = "shortcut-diverges"
        if summary["control"]["cases_under_bar"] > CONTROL_CASES:
            expected = "control-invalid"
        self.assertEqual(self.report["verdict"]["reading"], expected)
        self.assertEqual(self.report["verdict"]["branch_row"], branch_row(expected))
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

    def test_a_control_that_inherits_the_baseline_is_named_invalid(self):
        """The superseded receipt's own defect, reproduced on a synthetic summary."""
        summary = dict(self.summary)
        summary["control"] = dict(summary["control"], cases_under_bar=CONTROL_CASES + 2)
        self.assertEqual(reading_registration(summary), "control-invalid")
        self.assertEqual(verdict(summary)["branch_row"], branch_row("control-invalid"))


if __name__ == "__main__":
    unittest.main()
