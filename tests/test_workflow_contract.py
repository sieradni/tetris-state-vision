"""The workflow rules that keep this program synthetic-only and pre-registered.

These are documentation contracts: the prose is normative, so the suite checks that the
normative clauses and the experiment-card fields have not gone missing. They are deliberately
mechanical so a later edit cannot quietly drop a rule or a numeric kill criterion.
"""

import json
import re
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


class WorkflowContractTests(unittest.TestCase):
    def test_agents_states_the_four_binding_rules(self):
        text = " ".join(read("AGENTS.md").lower().split())
        for phrase in ("synthetic data is the only training-data source",
                       "human effort is limited to plausibility review",
                       "can be the primary path to accuracy",
                       "admission and kill criteria and its disk budget before it runs"):
            self.assertIn(phrase, text)

    def test_direction_review_has_candidates_with_numeric_kills(self):
        text = read("docs/DIRECTION_REVIEW.md")
        for candidate in ("Candidate A", "Candidate B", "Candidate C", "Candidate D"):
            self.assertIn(candidate, text)
        kills = re.findall(r"\*\*Pre-registered kill\.\*\*(.*?)(?=\n\n|\n###|\Z)", text, re.S)
        self.assertGreaterEqual(len(kills), 4)
        for block in kills:
            self.assertRegex(block, r"\d", "a kill criterion must be numeric")

    def test_every_experiment_card_is_complete(self):
        text = read("docs/EXPERIMENT_CARDS.md")
        cards = [block for block in text.split("\n## EXP-")[1:]]
        self.assertGreaterEqual(len(cards), 3)
        for card in cards:
            for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
                self.assertIn(field, card)
            kill = re.search(r"- Kill:(.*)", card)
            self.assertIsNotNone(kill)
            self.assertRegex(kill.group(1), r"\d", "a card kill must be numeric")

    def test_space_plan_records_measurement_ceiling_and_headroom(self):
        text = read("docs/SPACE_PLAN.md")
        # The ceiling value lives in COMPUTE.md section 2; this page records the measurement.
        for phrase in ("COMPUTE.md", "du -sb", "Headroom", "139,088,241"):
            self.assertIn(phrase, text)

    def test_review_figures_are_recomputed_or_labelled(self):
        rules = " ".join(read("AGENTS.md").lower().split())
        for phrase in ("exact command", "stored, not recomputable", "share a population",
                       "enumerated from the committed sampler"):
            self.assertIn(phrase, rules)
        review = read("docs/DIRECTION_REVIEW.md")
        self.assertIn("REVIEW_NUMBERS.md", review)
        self.assertIn("CORNER_AUDIT.md", review)


class ErrorTransferContractTests(unittest.TestCase):
    """AGENTS.md must carry the rule the last two refusals bought, with the aggregate's numerals.

    EXP-037 and EXP-038 are the same measurement from two sides: a correction fitted off the
    deciding population transfers its fit population's error scale, not its signal. The rule lives
    in AGENTS.md because that is the file read before work is proposed, and its numerals are read
    from the committed aggregate so the clause cannot drift from the measurement that produced it.
    """

    AGGREGATE = ROOT / "docs" / "evidence" / "exp038-refine" / "result.json"

    def test_agents_states_the_error_transfer_rule(self):
        text = " ".join(read("AGENTS.md").lower().split())
        for phrase in ("fitted on the population it decides",
                       "in-sample improvement is not evidence",
                       "no card may re-propose a cross-board regression",
                       "state the ceiling before spending"):
            self.assertIn(phrase, text, phrase)

    def test_the_clause_numerals_match_the_committed_aggregate(self):
        data = json.loads(self.AGGREGATE.read_text(encoding="utf-8"))
        text = read("AGENTS.md")
        mechanism = data["mechanism"]
        for value in (mechanism["mean_predicted_magnitude"],
                      mechanism["mean_measured_magnitude"],
                      mechanism["overshoot_ratio"],
                      data["decision"]["margin"],
                      data["arms"]["stage"]["f1_at_zero"],
                      data["arms"]["refined"]["f1_at_zero"],
                      data["fit"]["baseline_rmse_cells"],
                      data["fit"]["train_rmse_cells"]):
            self.assertIn(f"{value:.6f}", text, f"{value}")
        # The ceiling is EXP-029's oracle read minus this aggregate's stage arm, not a memory of it.
        ceiling = round(0.898894 - data["arms"]["stage"]["f1_at_zero"], 6)
        self.assertAlmostEqual(ceiling, 0.051191, places=6)
        self.assertIn(f"{ceiling:.6f}", text)

    def test_direction_retires_the_cross_board_correction(self):
        text = read("docs/DIRECTION.md")
        section = text.split("## 4. What is retired", 1)[1].split("## 5. The wall protocol", 1)[0]
        for phrase in ("EXP-035", "EXP-036", "EXP-037", "EXP-038", "cross-board"):
            self.assertIn(phrase, section, phrase)


if __name__ == "__main__":
    unittest.main()
