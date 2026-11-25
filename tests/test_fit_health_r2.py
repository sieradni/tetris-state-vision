"""EXP-053's units: the evaluation trajectory, its standard error, and the four-band health rule."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp053_fit_health as health  # noqa: E402


def evaluations(series, images=24, training=None):
    """A committed-style `evaluations.jsonl` directory for a development accuracy series."""
    directory = Path(tempfile.mkdtemp())
    rows = []
    for index, value in enumerate(series):
        rows.append({"step": index*128,
                     "training": {"cell_accuracy": (training or series)[index], "images": images},
                     "development": {"cell_accuracy": value, "images": images}})
    (directory/"evaluations.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return str(directory)


class TrajectoryTests(unittest.TestCase):
    def test_a_rising_series_is_not_descending_and_reports_its_peak(self):
        block = health.trajectory(evaluations([0.70, 0.74, 0.78, 0.81, 0.84]))
        self.assertTrue(block["present"])
        self.assertFalse(block["descending"])
        self.assertEqual(block["peak"], 0.84)
        self.assertEqual(block["peak_step"], 512)
        self.assertEqual(block["points"], 5)

    def test_a_run_that_falls_from_its_peak_is_descending(self):
        block = health.trajectory(evaluations([0.75, 0.82, 0.81, 0.78, 0.71]))
        self.assertTrue(block["descending"])
        self.assertEqual(block["peak"], 0.82)
        self.assertAlmostEqual(block["delta_from_peak"], -0.11, places=6)

    def test_the_standard_error_is_measured_so_the_band_can_tell_signal_from_noise(self):
        block = health.trajectory(evaluations([0.75, 0.82, 0.81, 0.78, 0.71]))
        self.assertEqual(block["cells"], 24*200)
        self.assertAlmostEqual(block["standard_error"], (0.71*0.29/(24*200))**0.5, places=6)
        self.assertGreater(abs(block["last_z"]), 2.0)

    def test_a_record_too_short_to_carry_a_trend_is_refused(self):
        block = health.trajectory(evaluations([0.7, 0.8]))
        self.assertFalse(block["present"])

    def test_a_missing_record_is_refused_rather_than_guessed(self):
        self.assertFalse(health.trajectory(tempfile.mkdtemp())["present"])


def health_fixture(mix, heldout, series):
    trajectory = health.trajectory(evaluations(series))
    return {"mix": {"per_cell_error": mix}, "heldout": {"per_cell_error": heldout},
            "trajectory": trajectory,
            "heldout_calibration": {"expected_calibration_error": 0.02}}


class DecisionTests(unittest.TestCase):
    def test_a_run_below_its_own_peak_is_overfitting(self):
        decision = health.decide(health_fixture(0.11, 0.16, [0.75, 0.82, 0.80, 0.75, 0.71]))
        self.assertEqual(decision["verdict"], "overfitting")

    def test_a_run_still_gaining_at_the_last_evaluation_is_budget_limited(self):
        decision = health.decide(health_fixture(0.05, 0.08, [0.70, 0.71, 0.72, 0.73, 0.76]))
        self.assertEqual(decision["verdict"], "budget-limited")

    def test_a_flat_run_that_cannot_fit_its_mix_is_fit_limited(self):
        decision = health.decide(health_fixture(0.07, 0.08, [0.80, 0.801, 0.802, 0.803, 0.804]))
        self.assertEqual(decision["verdict"], "fit-limited")

    def test_a_flat_run_that_fits_its_mix_is_corpus_limited(self):
        decision = health.decide(health_fixture(0.02, 0.09, [0.80, 0.801, 0.802, 0.803, 0.804]))
        self.assertEqual(decision["verdict"], "corpus-limited")

    def test_the_held_out_error_is_priced_against_the_requirement(self):
        decision = health.decide(health_fixture(0.02, 0.0870657, [0.80, 0.801, 0.802, 0.803, 0.804]))
        self.assertEqual(decision["ratio_to_requirement"], 100.0)


class ReissueTests(unittest.TestCase):
    def test_the_reissue_names_the_instrument_it_replaces_and_its_source(self):
        self.assertEqual(health.DECLARED["replaces"], "EXP-051")
        self.assertEqual(health.TRIAL, "EXP-053")
        self.assertEqual(health.DECLARED["evaluation_file"], "evaluations.jsonl")

    def test_the_plan_keeps_the_same_population_and_declares_the_new_source(self):
        declared = health.plan()
        self.assertEqual(declared["declared_board_reads"], 102)
        self.assertEqual(declared["mix_cases"], 36)
        self.assertEqual(declared["trajectory_source"], "evaluations.jsonl")


if __name__ == "__main__":
    unittest.main()
