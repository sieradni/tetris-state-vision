"""Pin EXP-030's pre-registration, its stage-as-instrument claim and the 0.02 rule."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_stage_read as shown  # noqa: E402
import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
DECLARED = read.TRIALS["EXP-030"]["stage"]
FLOOR = DECLARED["jump_floor"]


def card_text():
    start = CARDS.index("## EXP-030 ")
    return CARDS[start:].split("\n## EXP-", 1)[0]


class CardTests(unittest.TestCase):
    def test_the_card_declares_the_stage_design_and_its_rule(self):
        text = card_text()
        for fragment in ("`0.02`", "`stage-transfers`", "`stage-fails`", "`stage_sane`",
                         "`1.5`", "`15`", "`1,800`", "`<= 0.05` GiB", "a9fcba2c",
                         "`box_search.detect_box`", "`column_consensus.anchor_lattice`",
                         "measurement instrument", "`0.656766`"):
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
    def test_the_trial_declares_the_stage_conditions_and_source(self):
        entry = read.TRIALS["EXP-030"]
        self.assertEqual(entry["stage"], DECLARED)
        self.assertEqual(tuple(DECLARED["conditions"]), ("own", "stage", "oracle"))
        self.assertEqual(DECLARED["source_read"], "runs/exp029-read.json")
        self.assertEqual(DECLARED["own_f1"], 0.656766)
        self.assertEqual(DECLARED["sanity_ceiling_cells"], 1.5)

    def test_the_plan_resolves_the_one_deciding_population(self):
        resolved = shown.plan()
        self.assertEqual(resolved["populations"]["heldout"], 15)
        self.assertEqual(resolved["populations"]["heldout_clients"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])
        self.assertEqual(resolved["decides"], "stage over own, on the 15 held-out boards")
        json.dumps(resolved)


class RuleTests(unittest.TestCase):
    def test_the_two_verdicts_are_separated_at_the_floor(self):
        gates = {"stage_sane": {"passed": True}, "source_identity": {"passed": True}}
        own = {"f1_at_zero": 0.656766}
        up = shown.decide_stage(own, {"f1_at_zero": 0.656766+FLOOR}, gates)
        down = shown.decide_stage(own, {"f1_at_zero": 0.656766+FLOOR-0.001}, gates)
        self.assertEqual(up["verdict"], "stage-transfers")
        self.assertEqual(down["verdict"], "stage-fails")
        self.assertEqual(down["reasons"], ["below_floor_or_insane"])
        self.assertAlmostEqual(up["delta"], FLOOR, places=9)

    def test_an_insane_basis_is_refused_even_with_a_large_jump(self):
        gates = {"stage_sane": {"passed": False}}
        verdict = shown.decide_stage({"f1_at_zero": 0.656766}, {"f1_at_zero": 0.99}, gates)
        self.assertEqual(verdict["verdict"], "stage-fails")
        self.assertFalse(verdict["gates_green"])


if __name__ == "__main__":
    unittest.main()


class ResultTests(unittest.TestCase):
    def test_the_committed_aggregate_holds_the_receipted_numbers(self):
        body = json.loads((ROOT/"docs/evidence/exp030-stage/result.json").read_text(
            encoding="utf-8"))
        self.assertEqual(body["decision"]["verdict"], "stage-fails")
        self.assertAlmostEqual(body["conditions"]["own"]["f1_at_zero"], 0.656766)
        self.assertAlmostEqual(body["conditions"]["stage_geometry"]["f1_at_zero"], 0.847703)
        self.assertAlmostEqual(body["conditions"]["oracle"]["f1_at_zero"], 0.898894)
        self.assertAlmostEqual(body["delta"]["stage_over_own"], 0.190937)
        self.assertAlmostEqual(body["displacement"]["stage"], 1.695097)
        self.assertAlmostEqual(body["reading"]["gap_captured"], 0.788579)
        self.assertFalse(body["gates"]["stage_sane"]["passed"])
