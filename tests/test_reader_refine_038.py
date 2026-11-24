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


class AggregateTests(unittest.TestCase):
    """Every cited number is rebuilt from the journals, never transcribed."""

    def aggregate(self):
        import importlib
        import sys
        sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
        module = importlib.import_module("exp038_aggregate")
        return module, module.build(json.loads((ROOT/"runs"/"exp038-read.json").read_text(encoding="utf-8")),
                                    json.loads((ROOT/"runs"/"exp038-fit.json").read_text(encoding="utf-8")),
                                    json.loads((ROOT/"docs"/"evidence"/"exp037-basis"/"result.json").read_text(encoding="utf-8")))

    def written(self):
        return json.loads((ROOT/"docs"/"evidence"/"exp038-refine"/"result.json").read_text(encoding="utf-8"))

    def test_the_aggregate_equals_its_journals_field_for_field(self):
        _module, rebuilt = self.aggregate()
        written = dict(self.written())
        written.pop("verification", None)  # added by the closing pass, checked separately
        rebuilt.pop("verification", None)
        self.assertEqual(written, rebuilt)

    def test_the_closing_verification_names_its_head(self):
        verification = self.written()["verification"]
        self.assertEqual(verification["head"], "4a9a6f6")
        self.assertFalse(verification["git_dirty"])
        self.assertIn("corpus_gate", verification)

    def test_every_arm_number_is_the_journals_own(self):
        body = self.written()
        journal = json.loads((ROOT/"runs"/"exp038-read.json").read_text(encoding="utf-8"))
        self.assertEqual(body["arms"], journal["arms"])
        self.assertEqual(body["gates"], journal["gates"])
        self.assertEqual(body["checkpoint"], journal["checkpoint"])

    def test_the_identity_cell_is_the_standing_read(self):
        body = self.written()
        self.assertEqual(body["arms"]["stage"]["f1_at_zero"], 0.847703)
        self.assertTrue(body["gates"]["identity"]["passed"])

    def test_the_negative_carries_a_measured_margin_and_one_next_hypothesis(self):
        body = self.written()
        self.assertEqual(body["decision"]["verdict"], "refined-fails")
        self.assertAlmostEqual(body["decision"]["margin"], 0.362814, places=6)
        self.assertEqual(len([key for key in body["next_hypothesis"]]), 3)
        self.assertIn("self-consistency", body["next_hypothesis"]["name"])

    def test_the_mechanism_is_measured_on_the_scored_boards(self):
        body = self.written()
        mechanism = body["mechanism"]
        self.assertEqual(len(mechanism["boards"]), 15)
        self.assertAlmostEqual(mechanism["mean_predicted_magnitude"], 3.993308, places=5)
        self.assertAlmostEqual(mechanism["mean_measured_magnitude"], 1.685133, places=5)
        self.assertGreater(mechanism["overshoot_ratio"], 2.0)
