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


class ResultTests(unittest.TestCase):
    """The committed aggregate holds the receipted numbers, not a retelling of them."""

    def setUp(self):
        self.body = json.loads((ROOT/"docs/evidence/exp031-convention/result.json").read_text(
            encoding="utf-8"))

    def test_the_control_confirmed_the_stage_and_kept_the_old_card_failed(self):
        decision = self.body["decision"]
        self.assertEqual(decision["verdict"], "stage-confirmed")
        self.assertEqual(decision["reasons"], [])
        self.assertTrue(decision["gates_green"])
        self.assertAlmostEqual(decision["stage_gain"], 0.190937)
        self.assertAlmostEqual(decision["control_gain"], -0.135159)
        self.assertAlmostEqual(decision["stage_over_control"], 0.326096)

    def test_all_four_arms_are_committed_with_their_receipts(self):
        conditions = self.body["conditions"]
        self.assertEqual(set(conditions), {"own", "stage", "flipped", "oracle"})
        self.assertAlmostEqual(conditions["own"]["f1_at_zero"], 0.656766)
        self.assertAlmostEqual(conditions["stage"]["f1_at_zero"], 0.847703)
        self.assertAlmostEqual(conditions["flipped"]["f1_at_zero"], 0.521607)
        self.assertAlmostEqual(conditions["oracle"]["f1_at_zero"], 0.898894)
        self.assertAlmostEqual(self.body["reading"]["gap_captured"], 0.788579)
        self.assertAlmostEqual(self.body["reading"]["residual_to_oracle"], 0.051191)
        for block in self.body["gates"].values():
            self.assertTrue(block["passed"], block)
        self.assertEqual(self.body["receipts"]["read"]["status"], "passed")
        self.assertEqual(self.body["receipts"]["read"]["git_head"][:7], "9749898")
        self.assertFalse(self.body["receipts"]["read"]["git_dirty"])

    def test_the_control_arm_is_below_the_baseline_on_every_client(self):
        own = self.body["conditions"]["own"]["by_client"]
        flipped = self.body["conditions"]["flipped"]["by_client"]
        self.assertEqual(set(own), set(flipped))
        for client in own:
            self.assertLess(flipped[client]["f1_at_zero"], own[client]["f1_at_zero"], client)


class DurableFindingTests(unittest.TestCase):
    """The adjudication is pinned where a future session reads it first."""

    def test_the_rule_and_the_result_are_written_into_the_standing_documents(self):
        for name, fragments in {
            "AGENTS.md": ("confirmed by a control, not by a constant", "`0.521607`",
                          "`stage-confirmed`", "`0.326096`"),
            "docs/DIRECTION.md": ("Order unchanged", "`0.521607`", "`0.051191`",
                                  "EXP-031"),
            "docs/PLAN.md": ("Confirmed 2026-11-21 (EXP-031)", "`0.521607`", "`0.051191`"),
            "docs/CONTINUATION_STATE.md": ("EXP-031", "`stage-confirmed`", "`0.521607`"),
            "docs/BUG_LOG.md": ("V-246", "`0.326096`", "**not** re-scored"),
            "docs/EXP031_CONVENTION_CONTROL.md": ("`0.521607`", "`-0.135159`",
                                                  "`9.404520`", "`0.051191`"),
        }.items():
            text = (ROOT/name).read_text(encoding="utf-8")
            for fragment in fragments:
                self.assertIn(fragment, text, f"{name} lost {fragment!r}")


if __name__ == "__main__":
    unittest.main()
