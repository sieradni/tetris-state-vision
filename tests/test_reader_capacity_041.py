"""EXP-041's capacity card and its two-bar verdict rule are executable before any fit exists."""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"


def card():
    text = CARDS.read_text(encoding="utf-8")
    head = "## EXP-041 "
    assert head in text, "EXP-041 card is missing"
    start = text.index(head)
    following = re.search(r"\n## EXP-", text[start+len(head):])
    return text[start:start+len(head)+(following.start() if following else len(text))]


def declared():
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_trial_read
    return reader_trial_read.TRIALS["EXP-041"]


def instrument():
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_capacity_read
    return reader_capacity_read


class CardTests(unittest.TestCase):
    def test_the_card_fills_every_required_field(self):
        text = card()
        for field in ("Population", "Admission", "Kill", "Cost", "Disk"):
            self.assertIn(field, text)

    def test_the_kill_names_both_bars_separately(self):
        kill = re.search(r"- Kill:(.*\n(?:  .*\n)*)", card()).group(1)
        self.assertIn("0.862637", kill)
        self.assertIn("0.867703", kill)
        self.assertIn("refused", kill)

    def test_the_card_carries_its_pre_run_arithmetic(self):
        text = " ".join(card().split())
        for phrase in ("Pre-run arithmetic, stated before execution",
                       "0.005066", "`0.45-0.75`", "`0.918894`", "`0.026%`",
                       "starts fresh", "pre-registered before any EXP-041 profile"):
            self.assertIn(phrase, text)

    def test_the_card_states_what_the_capacity_lever_is_not(self):
        text = " ".join(card().split())
        self.assertIn("not a wider occupancy head", text)
        self.assertIn("V-082", text)
        self.assertIn("M3-final-capture-v1", text)


class RegistryTests(unittest.TestCase):
    def test_the_registry_carries_both_bars_and_the_budget(self):
        block = declared()["capacity"]
        self.assertEqual(block["replacement_bar"], 0.862637)
        self.assertEqual(block["claim_bar"], 0.867703)
        self.assertEqual(block["instrument_ceiling"], 0.918894)
        self.assertEqual(block["component_capacity"], 64)
        self.assertEqual(block["corpus"], "v3")
        self.assertEqual(block["init_weights_from"], "runs/m3-percell-balance-r1")
        self.assertEqual(block["base_weights_sha256"], "9ae1fef9f649")
        self.assertEqual(declared()["steps"], 1024)
        self.assertEqual(declared()["budgets"]["fit"]["wall_seconds"], 3400)


class VerdictTests(unittest.TestCase):
    def test_a_score_above_the_claim_bar_claims(self):
        decision = instrument().decide(0.870000, 0.900000, 0.847703)
        self.assertEqual(decision["verdict"], "claimed")
        self.assertAlmostEqual(decision["vs_claim"], 0.002297)

    def test_a_score_between_the_bars_replaces_without_claiming(self):
        decision = instrument().decide(0.865000, 0.880000, 0.847703)
        self.assertEqual(decision["verdict"], "replaced")
        self.assertLess(decision["vs_claim"], 0)

    def test_a_score_below_the_replacement_bar_is_refused(self):
        decision = instrument().decide(0.600000, 0.910000, 0.847703)
        self.assertEqual(decision["verdict"], "refused")
        self.assertAlmostEqual(decision["vs_replacement"], -0.262637)

    def test_the_bound_never_decides_the_verdict(self):
        decision = instrument().decide(0.600000, 0.999000, 0.847703)
        self.assertEqual(decision["verdict"], "refused")
        self.assertIn("bound_is_never_a_claim", decision)

    def test_a_missing_score_is_refused(self):
        self.assertEqual(instrument().decide(None, 0.9)["verdict"], "refused")


class PlanTests(unittest.TestCase):
    def test_the_plan_separates_fit_and_scored_populations(self):
        plan = instrument().plan()
        self.assertEqual(plan["population"]["heldout"], 15)
        self.assertEqual(plan["population"]["fit"], 36)
        self.assertEqual(plan["bars"]["replacement"], 0.862637)
        self.assertEqual(plan["bars"]["claim"], 0.867703)


if __name__ == "__main__":
    unittest.main()
