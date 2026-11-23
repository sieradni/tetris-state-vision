"""EXP-036's contract is executable before its receipt exists.

The card states a numeric kill on the standing read; the registry carries the same numbers; the
decider is a pure function of the curve. These tests fail if any of the three drifts, so the run that
follows cannot be reinterpreted after the fact.
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"


def card():
    text = CARDS.read_text(encoding="utf-8")
    head = "## EXP-036 "
    assert head in text, "EXP-036 card is missing"
    start = text.index(head)
    following = re.search(r"\n## EXP-", text[start+len(head):])
    return text[start:start+len(head)+(following.start() if following else len(text))]


def declared():
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_trial_read
    return reader_trial_read.TRIALS["EXP-036"]


class CardTests(unittest.TestCase):
    def test_the_card_fills_every_required_section(self):
        text = card()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)

    def test_the_kill_is_numeric_and_names_the_standing_read(self):
        kill = re.search(r"- Kill:(.*\n(?:  .*\n)*)", card()).group(1)
        self.assertIn("0.867703", kill)
        self.assertIn("0.847703", kill)
        self.assertRegex(kill, r"0\.60")
        self.assertIn("coverage-null", kill)

    def test_the_card_is_pre_registered_before_any_receipt(self):
        self.assertIn("pre-registered before any EXP-036 receipt exists", card())


class RegistryTests(unittest.TestCase):
    def test_the_registry_carries_the_cards_numbers(self):
        block = declared()["coverage"]
        self.assertEqual(block["baseline_f1"], 0.847703)
        self.assertEqual(block["jump_floor"], 0.02)
        self.assertEqual(block["retention_floor"], 0.60)
        self.assertEqual(block["floors"], [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0])
        self.assertEqual(block["condition"], "stage")
        self.assertEqual(block["source_weights_sha256"][:8], "a9fcba2c")

    def test_the_registry_states_both_outcomes(self):
        block = declared()["coverage"]
        self.assertIn("0.867703", block["claim"])
        self.assertIn("0.867703", block["null_hypothesis"])
        self.assertIn("coverage", declared()["verdict_rule"]+"-product")


class DeciderTests(unittest.TestCase):
    def point(self, floor, coverage, value):
        return {"floor": floor, "coverage": coverage, "boards": round(15*coverage), "f1": value,
                "cell_error": 0.04, "exact_boards": 0, "known_cells": 100}

    def test_a_floor_at_the_retention_edge_that_clears_the_bar_confirms(self):
        import sys
        sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
        import reader_coverage_read
        curve = [self.point(0.0, 1.0, 0.847703), self.point(1.0, 0.60, 0.867703)]
        decision = reader_coverage_read.decide(curve)
        self.assertEqual(decision["verdict"], "coverage-confirmed")
        self.assertEqual(decision["gain_over_standing"], 0.02)

    def test_a_retained_read_under_the_bar_is_a_null_with_its_shortfall(self):
        import sys
        sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
        import reader_coverage_read
        curve = [self.point(0.0, 1.0, 0.847703), self.point(1.0, 0.60, 0.860000)]
        decision = reader_coverage_read.decide(curve)
        self.assertEqual(decision["verdict"], "coverage-null")
        self.assertAlmostEqual(decision["shortfall"], 0.007703)

    def test_a_floor_below_the_retention_floor_cannot_confirm(self):
        import sys
        sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
        import reader_coverage_read
        curve = [self.point(0.0, 1.0, 0.847703), self.point(2.0, 0.53, 0.950000)]
        decision = reader_coverage_read.decide(curve)
        self.assertEqual(decision["verdict"], "coverage-null")

    def test_the_full_coverage_point_is_the_identity_not_a_candidate(self):
        import sys
        sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
        import reader_coverage_read
        curve = [self.point(0.0, 1.0, 0.847703)]
        decision = reader_coverage_read.decide(curve)
        self.assertEqual(decision["verdict"], "coverage-null")


if __name__ == "__main__":
    unittest.main()
