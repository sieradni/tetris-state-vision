"""EXP-045's pre-registration: the learned canonicalizer against the stage at 240/1,024."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_stage_read as shown  # noqa: E402
import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
DECLARED = read.TRIALS["EXP-045"]["stage"]


def card_text():
    start = CARDS.index("## EXP-045 ")
    return CARDS[start:].split("\n## EXP-", 1)[0]


class CardTests(unittest.TestCase):
    def test_the_card_declares_the_pair_and_the_baseline(self):
        text = card_text()
        for fragment in ("`0.756720`", "`0.862637`", "`0.867703`", "learned lattice",
                         "deterministic stage", "`15` held-out", "`240`", "`1,024`",
                         "`box_search.detect_box`", "`column_consensus.anchor_lattice`"):
            self.assertIn(fragment, text)

    def test_the_card_states_the_prediction_and_the_rule(self):
        text = card_text()
        for fragment in ("Prediction:", "`0.66-0.76`", "`-0.100` to `0.000`", "`4` of `15`",
                         "`stage-over-learned`", "Decision rule (fixed now):", "`tie`"):
            self.assertIn(fragment, text)

    def test_the_card_discloses_the_three_board_instrument_check(self):
        text = card_text()
        self.assertIn("Instrument disclosure", text)
        for value in ("`0.704545`", "`0.727273`", "`0.722689`", "`0.813953`", "`0.598131`"):
            self.assertIn(value, text)

    def test_the_card_carries_every_workflow_field_and_the_seven_answers(self):
        text = card_text()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)
        for answer in ("**mechanism**", "**information**", "**generalization**", "**population**",
                       "**kill criterion**", "**cost**", "**learning-path check**"):
            self.assertIn(answer, text)


class RegistryTests(unittest.TestCase):
    def test_the_pair_and_the_bars_are_declared_before_any_read(self):
        self.assertEqual(DECLARED["reference_condition"], "stage")
        self.assertEqual(DECLARED["lever_condition"], "own")
        self.assertEqual(DECLARED["reference_f1"], 0.756720)
        self.assertEqual(DECLARED["replacement_bar"], 0.862637)
        self.assertEqual(DECLARED["claim_bar"], 0.867703)
        self.assertEqual(DECLARED["jump_floor"], 0.020)
        self.assertEqual(DECLARED["source_run"], "runs/exp044-d240-fit")
        self.assertTrue(DECLARED["source_weights_sha256"].startswith("f2c7bbd1"))

    def test_the_conditions_include_the_oracle_ceiling(self):
        self.assertEqual(tuple(DECLARED["conditions"]), ("own", "stage", "oracle"))

    def test_the_plan_names_the_trial_it_will_score(self):
        shown.TRIAL, shown.DECLARED = "EXP-045", DECLARED
        shown.CONDITIONS = tuple(DECLARED["conditions"])
        try:
            resolved = shown.plan()
        finally:
            shown.TRIAL, shown.DECLARED = "EXP-030", read.TRIALS["EXP-030"]["stage"]
            shown.CONDITIONS = tuple(shown.DECLARED["conditions"])
        self.assertEqual(resolved["populations"]["heldout"], 15)
        self.assertEqual(resolved["decides"], "own over stage, on the 15 held-out boards")
        json.dumps(resolved)


class ResolutionTests(unittest.TestCase):
    def test_the_defaults_come_from_the_selected_trial_not_the_module_default(self):
        from types import SimpleNamespace
        args = SimpleNamespace(trial="EXP-045", output=None, run=None, source=None)
        resolved = shown.resolve(args)
        try:
            self.assertEqual(resolved.run, "runs/exp044-d240-fit")
            self.assertEqual(resolved.source, "runs/exp044-read-d240.json")
            self.assertEqual(resolved.output, "runs/exp045-read.json")
        finally:
            shown.TRIAL, shown.DECLARED = "EXP-030", read.TRIALS["EXP-030"]["stage"]
            shown.CONDITIONS = tuple(shown.DECLARED["conditions"])
            shown.JOURNAL = shown.DECLARED["journal"]


class RuleTests(unittest.TestCase):
    def rule(self):
        return {"jump_floor": 0.02, "replacement_bar": 0.862637, "claim_bar": 0.867703}

    def gates(self, passed=True):
        return {"source_identity": {"passed": passed}}

    def test_a_learned_lattice_below_the_bar_is_refused_and_loses_rank(self):
        decision = shown.decide_canonicalizer({"f1_at_zero": 0.756720},
                                             {"f1_at_zero": 0.720000}, self.gates(), self.rule())
        self.assertEqual(decision["verdict"], "refused")
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["preference"], "stage-over-learned")
        self.assertAlmostEqual(decision["delta"], -0.036720, places=6)
        self.assertEqual(decision["reasons"], ["below_replacement_bar"])

    def test_a_gain_at_the_floor_makes_the_learned_lattice_preferred_but_unclaimed(self):
        decision = shown.decide_canonicalizer({"f1_at_zero": 0.756720},
                                             {"f1_at_zero": 0.776720}, self.gates(), self.rule())
        self.assertEqual(decision["preference"], "learned-over-stage")
        self.assertEqual(decision["verdict"], "refused")

    def test_a_sub_floor_difference_is_a_tie(self):
        decision = shown.decide_canonicalizer({"f1_at_zero": 0.756720},
                                             {"f1_at_zero": 0.760000}, self.gates(), self.rule())
        self.assertEqual(decision["preference"], "tie")

    def test_the_bar_replaces_only_with_every_gate_green(self):
        up = shown.decide_canonicalizer({"f1_at_zero": 0.756720},
                                        {"f1_at_zero": 0.862637}, self.gates(), self.rule())
        red = shown.decide_canonicalizer({"f1_at_zero": 0.756720},
                                         {"f1_at_zero": 0.862637}, self.gates(False), self.rule())
        self.assertEqual(up["verdict"], "replaced")
        self.assertTrue(up["accepted"])
        self.assertFalse(red["accepted"])


if __name__ == "__main__":
    unittest.main()
