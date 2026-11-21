"""Pin EXP-031's pre-registration, its wrong-convention control and the two-term rule."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_convention_read as shown  # noqa: E402
import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
DECLARED = read.TRIALS["EXP-031"]["convention"]
FLOOR = DECLARED["jump_floor"]


def card_text():
    start = CARDS.index("## EXP-031 ")
    return CARDS[start:].split("\n## EXP-", 1)[0]


class CardTests(unittest.TestCase):
    def test_the_card_declares_the_control_and_its_rule(self):
        text = card_text()
        for fragment in ("`0.02`", "`stage-confirmed`", "`stage-refuted`", "`1.0`", "`15`",
                         "`1,800`", "`<= 0.05` GiB", "a9fcba2c", "`0.847703`", "`0.656766`",
                         "u` and `v` exchanged", "V-244"):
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
    def test_the_trial_declares_four_conditions_and_both_identities(self):
        entry = read.TRIALS["EXP-031"]
        self.assertEqual(entry["convention"], DECLARED)
        self.assertEqual(tuple(DECLARED["conditions"]), ("own", "stage", "flipped", "oracle"))
        self.assertEqual(DECLARED["own_f1"], 0.656766)
        self.assertEqual(DECLARED["stage_f1"], 0.847703)
        self.assertEqual(DECLARED["source_read"], "runs/exp030-read.json")
        self.assertEqual(DECLARED["minimum_separation_cells"], 1.0)

    def test_the_plan_resolves_one_population_and_four_arms(self):
        resolved = shown.plan()
        self.assertEqual(resolved["populations"]["heldout"], 15)
        self.assertEqual(len(resolved["conditions"]), 4)
        self.assertEqual(resolved["populations"]["heldout_clients"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])
        json.dumps(resolved)


class ControlTests(unittest.TestCase):
    prepared = SimpleNamespace(padded_size=(100, 200))
    origin = [0.1, 0.6]
    u = [0.05, 0.0]
    v = [0.0, -0.02]

    def test_the_same_basis_is_zero_cells_apart(self):
        basis = [self.origin, self.u, self.v]
        self.assertAlmostEqual(shown.separation(basis, basis, self.prepared), 0.0, places=9)

    def test_swapping_the_axes_separates_the_bases_by_cells_not_rounding(self):
        basis = [self.origin, self.u, self.v]
        swapped = [self.origin, self.v, self.u]
        distance = shown.separation(basis, swapped, self.prepared)
        self.assertGreater(distance, DECLARED["minimum_separation_cells"])
        self.assertGreater(distance, 5.0)

    def test_a_gain_from_the_wrong_convention_refutes_the_stage(self):
        gates = {"convention_control": {"passed": True}}
        own = {"f1_at_zero": 0.656766}
        stage = {"f1_at_zero": 0.847703}
        flipped = {"f1_at_zero": 0.847703}
        verdict = shown.decide_convention(own, stage, flipped, gates)
        self.assertEqual(verdict["verdict"], "stage-refuted")
        self.assertIn("control_gain_comparable", verdict["reasons"])

    def test_a_control_that_does_not_move_confirms_the_stage(self):
        gates = {"convention_control": {"passed": True}}
        own = {"f1_at_zero": 0.656766}
        stage = {"f1_at_zero": 0.847703}
        flipped = {"f1_at_zero": 0.660000}
        verdict = shown.decide_convention(own, stage, flipped, gates)
        self.assertEqual(verdict["verdict"], "stage-confirmed")
        self.assertAlmostEqual(verdict["stage_gain"], round(0.847703-0.656766, 6))

    def test_a_failed_gate_refuses_confirmation_whatever_the_numbers(self):
        gates = {"convention_control": {"passed": False}}
        verdict = shown.decide_convention({"f1_at_zero": 0.656766}, {"f1_at_zero": 0.847703},
                                          {"f1_at_zero": 0.66}, gates)
        self.assertEqual(verdict["verdict"], "stage-refuted")
        self.assertIn("gate_failed", verdict["reasons"])

    def test_a_stage_below_the_floor_refutes_the_stage(self):
        gates = {"convention_control": {"passed": True}}
        verdict = shown.decide_convention({"f1_at_zero": 0.656766},
                                          {"f1_at_zero": 0.656766+FLOOR-0.001},
                                          {"f1_at_zero": 0.656766}, gates)
        self.assertEqual(verdict["verdict"], "stage-refuted")
        self.assertIn("stage_below_floor", verdict["reasons"])


if __name__ == "__main__":
    unittest.main()
