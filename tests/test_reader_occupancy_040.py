"""EXP-040's occupancy-head reach contract is executable before its receipt exists."""
import json
import math
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"


def card():
    text = CARDS.read_text(encoding="utf-8")
    head = "## EXP-040 "
    assert head in text, "EXP-040 card is missing"
    start = text.index(head)
    following = re.search(r"\n## EXP-", text[start+len(head):])
    return text[start:start+len(head)+(following.start() if following else len(text))]


def declared():
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_trial_read
    return reader_trial_read.TRIALS["EXP-040"]


def instrument():
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_occupancy_read
    return reader_occupancy_read


def records():
    """Two synthetic boards whose head ordering is known, so the bound can be checked by hand."""
    return [{"name": "dev-1-v0", "client": "c", "logits": [3.0, 2.0, 1.0, -1.0, -2.0, -3.0],
             "labels": [True, True, True, False, False, False], "known_cells": 6, "exact": True},
            {"name": "dev-2-v0", "client": "c", "logits": [3.0, 2.0, 1.0, -1.0, -2.0, -3.0],
             "labels": [True, True, False, False, False, False], "known_cells": 6, "exact": False}]


class CardTests(unittest.TestCase):
    def test_the_card_fills_every_required_section(self):
        text = card()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)

    def test_the_kill_is_numeric_and_names_the_standing_read(self):
        kill = re.search(r"- Kill:(.*\n(?:  .*\n)*)", card()).group(1)
        self.assertIn("0.867703", kill)
        self.assertIn("0.847703", kill)
        self.assertIn("readout-saturated", kill)

    def test_the_card_carries_its_pre_run_arithmetic(self):
        text = " ".join(card().split())
        for phrase in ("Pre-run arithmetic, stated before execution",
                       "predicted `[0.850, 0.880]`",
                       "ceiling this card can win is `0.051191`",
                       "Any bound above `0.918894`",
                       "too large to be a real read",
                       "0.026%",
                       "Nothing is fitted"):
            self.assertIn(phrase, text)

    def test_the_card_names_the_head_the_checkpoint_exposes(self):
        text = " ".join(card().split())
        self.assertIn("component_capacity: 0", text)
        self.assertIn("Linear(dim, 1)", text)
        self.assertIn("pre-registered before any EXP-040 receipt exists", text)


class RegistryTests(unittest.TestCase):
    def test_the_registry_carries_the_cards_numbers(self):
        block = declared()["occupancy"]
        self.assertEqual(block["baseline_f1"], 0.847703)
        self.assertEqual(block["jump_floor"], 0.02)
        self.assertEqual(block["oracle_bound"], 0.898894)
        self.assertEqual(block["source_weights_sha256"][:8], "a9fcba2c")
        self.assertEqual(declared()["budgets"]["read"]["work_items"], 15)


class BoundTests(unittest.TestCase):
    def test_a_perfect_ordering_reaches_one(self):
        logits, labels, _board = instrument().pooled(records()[:1])
        best = instrument().sweep(logits, labels)
        self.assertAlmostEqual(best["f1"], 1.0, places=6)

    def test_an_inverted_ordering_cannot_beat_predicting_all_occupied(self):
        import numpy as np
        logits = np.array([3.0, 2.0, 1.0, -1.0, -2.0, -3.0])
        labels = np.array([False, False, False, True, True, True])  # the head's ordering is inverted
        best = instrument().sweep(logits, labels)
        self.assertAlmostEqual(best["f1"], 2/3, places=6)  # all three predicted occupied

    def test_the_bound_is_the_best_of_every_threshold_the_logits_admit(self):
        logits, labels, _board = instrument().pooled(records())
        best = instrument().sweep(logits, labels)
        values = []
        for threshold in sorted(set(float(value) for value in logits)):
            tp, fp, fn, _tn = instrument().counts(logits, labels, threshold)
            value = instrument().read.f1(tp, fp, fn)
            if value is not None:
                values.append(value)
        self.assertAlmostEqual(best["f1"], max(values), places=6)

    def test_counts_partition_the_cells(self):
        logits, labels, _board = instrument().pooled(records())
        tp, fp, fn, tn = instrument().counts(logits, labels, 0.0)
        self.assertEqual(tp+fp+fn+tn, len(labels))
        self.assertEqual((tp, fp, fn, tn), (5, 1, 0, 6))  # five positives, one empty cell above 0.0

    def test_the_confidence_buckets_cover_every_cell_once(self):
        logits, labels, _board = instrument().pooled(records())
        rows = instrument().confidence(logits, labels)
        self.assertEqual(sum(row["cells"] for row in rows), len(logits))
        self.assertEqual(sum(row["errors"] for row in rows),
                         sum(1 for value, label in zip(logits, labels) if (value > 0) != label))

    def test_a_saturated_bound_fails_with_its_margin(self):
        decision = instrument().decide(0.847703, 0.860000)
        self.assertEqual(decision["verdict"], "readout-saturated")
        self.assertAlmostEqual(decision["margin"], 0.007703)

    def test_a_bound_over_the_bar_is_a_readout_shortfall_with_its_gap(self):
        decision = instrument().decide(0.847703, 0.870000)
        self.assertEqual(decision["verdict"], "readout-shortfall")
        self.assertAlmostEqual(decision["gap"], 0.022297)

    def test_the_identity_bound_is_saturated(self):
        decision = instrument().decide(0.847703, 0.847703)
        self.assertEqual(decision["verdict"], "readout-saturated")
        self.assertAlmostEqual(decision["margin"], 0.02)


class PlanTests(unittest.TestCase):
    def test_the_plan_resolves_the_population_and_fits_nothing(self):
        plan = instrument().plan()
        self.assertEqual(plan["populations"]["heldout"], 15)
        self.assertEqual(plan["populations"]["fit"], 0)
        self.assertEqual(plan["bar"], 0.867703)


if __name__ == "__main__":
    unittest.main()
