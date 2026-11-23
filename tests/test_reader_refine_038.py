"""EXP-038's refinement contract is executable before its receipts exist."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"


def card():
    text = CARDS.read_text(encoding="utf-8")
    head = "## EXP-038 "
    assert head in text, "EXP-038 card is missing"
    start = text.index(head)
    following = re.search(r"\n## EXP-", text[start+len(head):])
    return text[start:start+len(head)+(following.start() if following else len(text))]


def declared():
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_trial_read
    return reader_trial_read.TRIALS["EXP-038"]


def instrument():
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_refine_read
    return reader_refine_read


class CardTests(unittest.TestCase):
    def test_the_card_fills_every_required_section(self):
        text = card()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)

    def test_the_kill_is_numeric_and_names_the_standing_read(self):
        kill = re.search(r"- Kill:(.*\n(?:  .*\n)*)", card()).group(1)
        self.assertIn("0.867703", kill)
        self.assertIn("0.847703", kill)
        self.assertIn("refined-fails", kill)

    def test_the_card_requires_a_disjoint_fit_and_an_identity_cell(self):
        text = card()
        self.assertIn("training_population()", text)
        self.assertIn("no fit board's name, split or client", text)
        self.assertIn("1e-9", text)
        self.assertIn("pre-registered before any EXP-038 receipt exists", text)


class RegistryTests(unittest.TestCase):
    def test_the_registry_carries_the_cards_numbers(self):
        block = declared()["refinement"]
        self.assertEqual(block["baseline_f1"], 0.847703)
        self.assertEqual(block["jump_floor"], 0.02)
        self.assertEqual(block["ridge"], 1.0)
        self.assertEqual(block["fit_split"], "training")
        self.assertEqual(block["target_cells"], 4.803253)
        self.assertEqual(block["source_weights_sha256"][:8], "a9fcba2c")

    def test_the_declared_features_are_label_free(self):
        features = declared()["refinement"]["features"]
        self.assertEqual(features[0], "intercept")
        self.assertEqual(len(features), 11)
        for forbidden in ("label", "target", "occupied", "client"):
            self.assertNotIn(forbidden, " ".join(features))


class FitTests(unittest.TestCase):
    def test_ridge_recovers_a_linear_correction(self):
        import importlib
        instrument_module = importlib.import_module("reader_refine_read")
        rows = [{"features": [1.0, 1.0], "correction": [2.0, -1.0]},
                {"features": [1.0, 2.0], "correction": [4.0, -2.0]},
                {"features": [1.0, 3.0], "correction": [6.0, -3.0]},
                {"features": [1.0, 4.0], "correction": [8.0, -4.0]}]
        weight, report = instrument_module.ridge_fit(rows, 0.0)
        self.assertAlmostEqual(float(weight[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(weight[1, 0]), 2.0, places=6)
        self.assertAlmostEqual(float(weight[1, 1]), -1.0, places=6)
        self.assertLess(report["train_rmse_cells"], 1e-6)

    def test_predict_reads_the_two_cell_correction_from_a_coefficient_matrix(self):
        import numpy as np
        weight = np.zeros((11, 2))
        weight[0, 0], weight[1, 1] = 3.0, -2.0
        correction = instrument().predict(weight, [1.0, 4.0]+[0.0]*9)
        self.assertAlmostEqual(float(correction[0]), 3.0, places=9)
        self.assertAlmostEqual(float(correction[1]), -8.0, places=9)

    def test_a_refined_read_under_the_bar_fails_with_its_margin(self):
        decide = instrument().decide
        decision = decide(0.847703, 0.860000)
        self.assertEqual(decision["verdict"], "refined-fails")
        self.assertAlmostEqual(decision["margin"], 0.007703)

    def test_a_refined_read_over_the_bar_wins(self):
        decide = instrument().decide
        decision = decide(0.847703, 0.867703)
        self.assertEqual(decision["verdict"], "refined-beats")
        self.assertAlmostEqual(decision["gain"], 0.02)

    def test_the_identity_arm_is_the_standing_read(self):
        decide = instrument().decide
        decision = decide(0.847703, 0.847703)
        self.assertEqual(decision["verdict"], "refined-fails")
        self.assertAlmostEqual(decision["margin"], 0.02)


if __name__ == "__main__":
    unittest.main()
