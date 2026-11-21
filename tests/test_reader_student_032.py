"""Pin EXP-032's pre-registration, the student's loss and the two-term rule."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_student_read as shown  # noqa: E402
import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
DECLARED = read.TRIALS["EXP-032"]["student"]
FLOOR = DECLARED["jump_floor"]


def card_text():
    start = CARDS.index("## EXP-032 ")
    return CARDS[start:].split("\n## EXP-", 1)[0]


class CardTests(unittest.TestCase):
    def test_the_card_declares_the_student_its_teacher_and_the_rule(self):
        text = card_text()
        for fragment in ("`0.02`", "`student-confirmed`", "`student-fails`", "`15`", "`36`",
                         "`504`", "`2,700`", "`<= 0.10` GiB", "a9fcba2c", "`0.847703`",
                         "`0.656766`", "`0.898894`", "`0.051191`", "teacher"):
            self.assertIn(fragment, text)

    def test_the_card_fills_all_seven_direction_answers(self):
        text = card_text()
        for answer in ("**mechanism**", "**information**", "**generalization**",
                       "**population**", "**kill criterion**", "**cost**",
                       "**learning-path check**"):
            self.assertIn(answer, text)

    def test_the_card_carries_the_workflow_fields(self):
        text = card_text()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)


class RegistryTests(unittest.TestCase):
    def test_the_trial_declares_the_same_checkpoint_and_the_standing_read(self):
        entry = read.TRIALS["EXP-032"]
        self.assertEqual(entry["student"], DECLARED)
        self.assertEqual(tuple(DECLARED["conditions"]), ("own", "stage", "student", "oracle"))
        self.assertEqual(DECLARED["source_run"], "runs/exp026-fit")
        self.assertEqual(DECLARED["source_weights_sha256"][:8], "a9fcba2c")
        self.assertEqual(DECLARED["stage_f1"], 0.847703)
        self.assertEqual(DECLARED["residual"], 0.051191)
        self.assertEqual(DECLARED["jump_floor"], 0.02)

    def test_the_plan_prices_the_draws_from_the_committed_sampler(self):
        resolved = shown.plan()
        self.assertEqual(resolved["populations"]["heldout"], 15)
        self.assertEqual(resolved["populations"]["heldout_clients"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])
        self.assertEqual(resolved["populations"]["training_rows"], 36)
        self.assertEqual(resolved["populations"]["training_draws"], 36*len(DECLARED["render_seeds"]))
        self.assertEqual(resolved["populations"]["training_draws"],
                         36*len(DECLARED["render_seeds"]))
        json.dumps(resolved)


class LossTests(unittest.TestCase):
    """The loss is the read's own metric, so it must be the metric and nothing else."""

    def basis(self, origin, u, v):
        return [[origin[0], origin[1]], [u[0], u[1]], [v[0], v[1]]]

    def test_an_identical_basis_costs_nothing(self):
        import torch
        one = self.basis((0.1, 0.6), (0.05, 0.0), (0.0, -0.02))
        predicted = torch.tensor([one], dtype=torch.float64)
        self.assertAlmostEqual(float(shown.cell_distance(predicted, predicted)), 0.0, places=9)

    def test_a_one_cell_shift_costs_one_cell(self):
        import torch
        u, v = (0.05, 0.0), (0.0, -0.02)
        true = self.basis((0.1, 0.6), u, v)
        shifted = self.basis((0.1+u[0], 0.6), u, v)
        predicted = torch.tensor([shifted], dtype=torch.float64)
        target = torch.tensor([true], dtype=torch.float64)
        self.assertAlmostEqual(float(shown.cell_distance(predicted, target)), 1.0, places=6)

    def test_a_stretched_pitch_costs_the_distance_it_claims(self):
        import torch
        u, v = (0.05, 0.0), (0.0, -0.02)
        true = self.basis((0.1, 0.6), u, v)
        wide = self.basis((0.1, 0.6), (0.05*1.2, 0.0), v)
        predicted = torch.tensor([wide], dtype=torch.float64)
        target = torch.tensor([true], dtype=torch.float64)
        self.assertGreater(float(shown.cell_distance(predicted, target)), 1.0)


class RuleTests(unittest.TestCase):
    def test_a_student_above_the_floor_with_green_gates_is_confirmed(self):
        gates = {"g": {"passed": True}}
        verdict = shown.decide_student({"f1_at_zero": 0.847703+FLOOR}, {"f1_at_zero": 0.847703},
                                       gates)
        self.assertEqual(verdict["verdict"], "student-confirmed")
        self.assertEqual(verdict["reasons"], [])
        self.assertAlmostEqual(verdict["delta_vs_stage"], FLOOR)

    def test_a_tie_or_a_loss_leaves_the_stage_standing(self):
        gates = {"g": {"passed": True}}
        for value in (0.847703, 0.847703-0.05):
            verdict = shown.decide_student({"f1_at_zero": value}, {"f1_at_zero": 0.847703}, gates)
            self.assertEqual(verdict["verdict"], "student-fails")
            self.assertEqual(verdict["reasons"], ["below_floor"])

    def test_a_failed_gate_refuses_confirmation_whatever_the_numbers(self):
        gates = {"teacher_only": {"passed": False}}
        verdict = shown.decide_student({"f1_at_zero": 0.99}, {"f1_at_zero": 0.847703}, gates)
        self.assertEqual(verdict["verdict"], "student-fails")
        self.assertIn("gate_failed", verdict["reasons"])

    def test_the_accepting_path_reports_how_much_of_the_residual_it_closed(self):
        gates = {"g": {"passed": True}}
        verdict = shown.decide_student({"f1_at_zero": 0.847703+0.051191/2},
                                       {"f1_at_zero": 0.847703}, gates)
        self.assertAlmostEqual(verdict["closes_fraction"], 0.5, places=5)


class ShapeTests(unittest.TestCase):
    def test_the_report_contract_covers_the_student_block(self):
        required = {"trial", "identity", "student", "populations", "own", "stage", "student_arm",
                    "oracle", "delta", "arithmetic", "gates", "decision", "status", "limitations"}
        self.assertTrue(required <= set(shown.REPORT_KEYS))
        self.assertNotIn("student", {k for k in shown.REPORT_KEYS if k == "student_arm"})

    def test_the_student_starts_from_its_declared_prior(self):
        import torch
        prior = [[0.1, 0.6], [0.05, 0.0], [0.0, -0.02]]
        student = shown.LatticeStudent(prior)
        batch = torch.zeros(1, 4, *shown.RESOLUTION, dtype=torch.float32)
        out = student.forward_basis(batch)[0].tolist()
        for row, expected in zip(out, prior):
            for value, target in zip(row, expected):
                self.assertAlmostEqual(value, target, places=5)


if __name__ == "__main__":
    unittest.main()
