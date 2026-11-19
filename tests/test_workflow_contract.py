"""The workflow rules that keep this program synthetic-only and pre-registered.

These are documentation contracts: the prose is normative, so the suite checks that the
normative clauses and the experiment-card fields have not gone missing. They are deliberately
mechanical so a later edit cannot quietly drop a rule or a numeric kill criterion.
"""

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


if __name__ == "__main__":
    unittest.main()
