"""Contracts for the EXP-009 receipt.

The receipt is only evidence if a reader can re-derive every number the verdict rests on: the two
predictors' counts, the explanation they decide, the accuracy reading, the dip fractions, the profile
cost, and the metre. These contracts do that from the committed JSON alone, so a drifted harness, a
hand-edited summary or a softened predictor fails here rather than in prose.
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
from exp009_objective_profile import (ALIASED_CLIENT, ANSWER_DIP_FRACTION_MAX,  # noqa: E402
                                      CASES_UNDER_BAR, DIRECTION_COSINE_MIN,
                                      DISPLACED_CASES_PREDICTED, DISPLACEMENT_MIN_CELLS,
                                      LATENCY_BAR_SECONDS, LOCAL_MINIMUM_CASES_PREDICTED,
                                      MAGNITUDE_RATIO_BOUNDS, PASS_MEAN, PASS_P95,
                                      _displaced, _mean_defined, _summarize, predictions,
                                      reading_registration, verdict)
from tetris_vision.objective_profile import (ANSWER_PROFILE, EDGE_TOLERANCE,  # noqa: E402
                                             REFINE_STEPS, TRUTH_PROFILE, cosine)

RECEIPT = ROOT / "docs" / "exp009-objective-profile.json"
EXP008 = ROOT / "docs" / "exp008-blur-continuation.json"
EXP006 = ROOT / "docs" / "exp006-family-search.json"


def load():
    with open(RECEIPT, encoding="utf-8") as stream:
        return json.load(stream)


class ReceiptShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]
        cls.cases = cls.report["cases"]

    def test_the_run_completed_on_the_shared_draw(self):
        self.assertEqual(self.report["status"], "complete")
        self.assertEqual(len(self.cases), 32)
        picks = draw_indices(self.report["population"]["visible_nonempty_cases"], 32)
        self.assertEqual(self.report["population"]["draw_indices"], picks)
        self.assertEqual(self.cases[0]["sample_id"], self.report["cases"][0]["sample_id"])
        clients = {}
        for case in self.cases:
            clients[case["client"]] = clients.get(case["client"], 0) + 1
        self.assertEqual(clients, {"heldout_handheld_1bit": 12, "heldout_mobile_dark": 10,
                                   "heldout_custom_same": 10})

    def test_the_draw_is_the_one_exp008_scored(self):
        with open(EXP008, encoding="utf-8") as stream:
            previous = json.load(stream)
        self.assertEqual([case["sample_id"] for case in self.cases],
                         [case["sample_id"] for case in previous["cases"]])

    def test_the_answers_are_exp008s_search(self):
        self.assertEqual(self.report["declaration"]["answers_from"],
                         "EXP-008's continuation search, unchanged")
        self.assertEqual({case["warps"] for case in self.cases}, {1140})
        self.assertEqual({len(case["parameters"]) for case in self.cases}, {6})
        with open(EXP008, encoding="utf-8") as stream:
            previous = json.load(stream)
        self.assertEqual(self.report["declaration"]["sigma_schedule_cells"],
                         previous["declaration"]["sigma_schedule_cells"])
        self.assertEqual(self.report["declaration"]["levels"], previous["declaration"]["levels"])

    def test_the_bars_are_exp006s(self):
        declaration = self.report["declaration"]
        self.assertEqual((declaration["pass_mean_cells"], declaration["pass_p95_cells"],
                          declaration["bar_mean_cells"], declaration["bar_p95_cells"],
                          declaration["cases_under_bar_bar"], declaration["latency_bar_seconds"]),
                         (PASS_MEAN, PASS_P95, 0.25, 0.40, CASES_UNDER_BAR,
                          LATENCY_BAR_SECONDS))
        with open(EXP006, encoding="utf-8") as stream:
            previous = json.load(stream)
        self.assertEqual(previous["declaration"]["bar_mean_cells"], 0.25)
        self.assertEqual(previous["declaration"]["bar_p95_cells"], 0.40)
        self.assertEqual(previous["declaration"]["cases_under_bar_bar"], CASES_UNDER_BAR)

    def test_the_profile_is_the_declared_grid(self):
        self.assertEqual(self.report["declaration"]["profile"]["truth"], TRUTH_PROFILE)
        self.assertEqual(self.report["declaration"]["profile"]["answer"], ANSWER_PROFILE)
        self.assertEqual(self.report["declaration"]["profile"]["refine_steps"], REFINE_STEPS)
        self.assertTrue(self.report["declaration"]["profile"]["translation_only"])
        per_profile = {"truth": TRUTH_PROFILE, "answer": ANSWER_PROFILE}
        for case in self.cases:
            for name, grid in per_profile.items():
                reading = case[f"{name}_profile"]
                self.assertEqual(reading["points"], grid["points"])
                self.assertEqual(reading["step_cells"], grid["step"])
                self.assertEqual(reading["extent_cells"], grid["extent"])
                self.assertEqual(len(reading["offsets_cells"]), grid["points"])
                self.assertEqual(len(reading["values"]), grid["points"])
                documented = grid["points"] ** 2 + 1 + 2 * 2 * REFINE_STEPS + 1
                self.assertGreaterEqual(reading["evaluations"], documented)
            self.assertEqual(case["profile_evaluations"],
                             case["truth_profile"]["evaluations"] +
                             case["answer_profile"]["evaluations"] - TRUTH_PROFILE["points"] ** 2 -
                             1 - 2 * 2 * REFINE_STEPS - 1)

    def test_each_profile_reports_its_own_minimum(self):
        for case in self.cases:
            for name in ("truth_profile", "answer_profile"):
                reading = case[name]
                offsets = reading["offsets_cells"]
                values = reading["values"]
                grid_minimum = min(value for row in values for value in row)
                self.assertLessEqual(reading["minimum"], grid_minimum + 1e-12)
                self.assertLessEqual(reading["minimum"], reading["centre_value"])
                self.assertAlmostEqual(reading["dip"],
                                       reading["centre_value"] - reading["minimum"], places=9)
                du, dv = reading["minimiser_cells"]
                self.assertLessEqual(abs(du), reading["extent_cells"] + 1e-9)
                self.assertLessEqual(abs(dv), reading["extent_cells"] + 1e-9)
                self.assertEqual(reading["edge"],
                                 bool(abs(abs(du) - reading["extent_cells"]) <= EDGE_TOLERANCE or
                                      abs(abs(dv) - reading["extent_cells"]) <= EDGE_TOLERANCE))
                self.assertEqual(offsets[0], -reading["extent_cells"])

    def test_dip_fractions_follow_the_declared_rule(self):
        for case in self.cases:
            gap = case["matched_start_residual"] - case["matched_truth_residual"]
            self.assertEqual(case["matched_gap_positive"], bool(gap > 1e-12))
            if not case["matched_gap_positive"]:
                self.assertIsNone(case["truth_dip_fraction"])
                self.assertIsNone(case["answer_dip_fraction"])
                continue
            self.assertAlmostEqual(case["truth_dip_fraction"],
                                   case["truth_profile"]["dip"] / gap, places=5)
            self.assertAlmostEqual(case["answer_dip_fraction"],
                                   case["answer_profile"]["dip"] / gap, places=5)
        self.assertEqual(self.summary["profile"]["dip_fraction_undefined_cases"],
                         sum(1 for case in self.cases if case["truth_dip_fraction"] is None))
        self.assertAlmostEqual(self.summary["profile"]["truth_dip_fraction_mean"],
                               _mean_defined(self.cases, "truth_dip_fraction"), places=9)

    def test_the_offset_cosine_is_the_one_the_predictor_uses(self):
        for case in self.cases:
            offset = case["answer_offset_cells"]
            minimiser = case["truth_profile"]["minimiser_cells"]
            self.assertAlmostEqual(case["offset_cosine"],
                                   cosine(offset, minimiser), places=5)
            # A settled answer on the mobile client sits within a tenth of a cell; the aliased
            # client's answers are the ones the card is about, so no claim is made here.
            if case["client"] == "heldout_mobile_dark" and math.hypot(*offset) < 0.1:
                self.assertLess(statistics.fmean(case["final_errors_cells"]), 0.25)


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load()
        cls.summary = cls.report["summary"]
        cls.cases = cls.report["cases"]

    def test_the_aliased_counts_are_rederived(self):
        aliased = [case for case in self.cases if case["client"] == ALIASED_CLIENT]
        self.assertEqual(len(aliased), 12)
        displaced = 0
        local = 0
        for case in aliased:
            magnitude = math.hypot(*case["truth_profile"]["minimiser_cells"])
            answer = math.hypot(*case["answer_offset_cells"])
            ratio = answer / magnitude if magnitude > 1e-9 else None
            condition = (magnitude >= DISPLACEMENT_MIN_CELLS and
                         case["offset_cosine"] >= DIRECTION_COSINE_MIN and
                         ratio is not None and
                         MAGNITUDE_RATIO_BOUNDS[0] <= ratio <= MAGNITUDE_RATIO_BOUNDS[1])
            displaced += int(condition)
            local += int(case["answer_dip_fraction"] is not None and
                         case["answer_dip_fraction"] < ANSWER_DIP_FRACTION_MAX)
            self.assertEqual(_displaced(case)["condition"], condition)
        self.assertEqual(self.summary["per_client"][ALIASED_CLIENT]["P1_cases"], displaced)
        self.assertEqual(self.summary["per_client"][ALIASED_CLIENT]["P2_cases"], local)
        predicted = self.report["predictions"]
        self.assertEqual(predicted["displaced_cases"], displaced)
        self.assertEqual(predicted["local_minimum_cases"], local)
        self.assertEqual(predicted["P1_objective_minimum_is_displaced"],
                         displaced >= DISPLACED_CASES_PREDICTED)
        self.assertEqual(predicted["P2_answers_are_local_minima"],
                         local >= LOCAL_MINIMUM_CASES_PREDICTED)
        expected = ("objective-displaced" if predicted["P1_objective_minimum_is_displaced"] else
                    "descent-lost" if predicted["P2_answers_are_local_minima"] else
                    "explanation-inconclusive")
        self.assertEqual(predicted["explanation"], expected)
        self.assertEqual(self.report["verdict"]["explanation"], expected)

    def test_the_verdict_is_rederived_from_the_summary(self):
        self.assertEqual(self.report["verdict"], verdict(self.summary))
        reading = reading_registration(self.summary["corner_mean_cells"],
                                       self.summary["corner_p95_cells"],
                                       self.summary["cases_under_bar"],
                                       self.summary["latency_seconds"]["mean"])
        if self.summary["control"]["cases_under_bar"] > 3:
            reading = "control-invalid"
        self.assertEqual(self.report["verdict"]["reading"], reading)
        self.assertEqual(self.report["predictions"], predictions(self.summary))

    def test_accuracy_and_cost_are_published_separately(self):
        verdict_entry = self.report["verdict"]
        for key in ("corner_mean_cells", "corner_p95_cells", "cases_under_bar",
                    "mean_latency_seconds", "cost_bound"):
            self.assertIn(key, verdict_entry)
        inside = (self.summary["corner_mean_cells"] <= PASS_MEAN and
                  self.summary["corner_p95_cells"] <= PASS_P95 and
                  self.summary["cases_under_bar"] >= CASES_UNDER_BAR)
        self.assertEqual(verdict_entry["cost_bound"],
                         inside and self.summary["latency_seconds"]["mean"] > LATENCY_BAR_SECONDS)
        self.assertIn("phase_seconds", self.summary)
        self.assertEqual(set(self.summary["phase_seconds"]),
                         {"search", "truth_profile", "answer_profile", "control"})

    def test_the_pooled_reading_is_the_corners_own_mean(self):
        corners = [value for case in self.cases for value in case["final_errors_cells"]]
        self.assertEqual(self.summary["corner_count"], len(corners))
        self.assertAlmostEqual(self.summary["corner_mean_cells"], statistics.fmean(corners),
                               places=9)
        self.assertEqual(self.summary["cases_under_bar"],
                         sum(1 for case in self.cases
                             if statistics.fmean(case["final_errors_cells"]) <= 0.25))
        self.assertEqual(self.summary["family_membership"], 32)

    def test_predictions_refuse_a_subset(self):
        with self.assertRaises(ValueError) as raised:
            predictions({"per_client": {}})
        self.assertIn(ALIASED_CLIENT, str(raised.exception))

    def test_an_undefined_dip_never_satisfies_p2(self):
        case = dict(self.cases[0], client=ALIASED_CLIENT, answer_dip_fraction=None,
                    truth_dip_fraction=None)
        summary = _summarize([case])
        self.assertEqual(summary["per_client"][ALIASED_CLIENT]["P2_cases"], 0)
        self.assertEqual(summary["per_client"][ALIASED_CLIENT]["dip_fraction_undefined_cases"], 1)
        self.assertEqual(summary["profile"]["dip_fraction_undefined_cases"], 1)


if __name__ == "__main__":
    unittest.main()
