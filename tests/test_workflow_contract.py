"""The workflow rules that keep this program pre-registered and its supervision bounded.

These are documentation contracts: the prose is normative, so the suite checks that the
normative clauses and the experiment-card fields have not gone missing. They are deliberately
mechanical so a later edit cannot quietly drop a rule or a numeric kill criterion.
"""

import json
import re
import subprocess
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


class WorkflowContractTests(unittest.TestCase):
    def test_agents_states_the_four_binding_rules(self):
        text = " ".join(read("AGENTS.md").lower().split())
        for phrase in ("the synthetic corpus is the only corpus source",
                       "a reviewer's record is the only human supervision",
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


class OccupancyReachContractTests(unittest.TestCase):
    """EXP-040's verdict must survive future edits as a rule, not as a report.

    The card's whole point is that the existing head cannot carry the read, so the numbers that
    license that statement - the bound, the margin, the cells the head cannot order - are read
    from the committed aggregate and required to appear in the documents that steer the next
    session. If any of them drifts, the replacement-head bar drifts with it.
    """

    AGGREGATE = ROOT / "docs" / "evidence" / "exp040-occupancy" / "result.json"

    def aggregate(self):
        return json.loads(self.AGGREGATE.read_text(encoding="utf-8"))

    def test_the_aggregate_carries_the_saturated_verdict(self):
        decision = self.aggregate()["decision"]
        self.assertEqual(decision["verdict"], "readout-saturated")
        self.assertEqual(decision["margin"], 0.005066)
        self.assertEqual(decision["gap"], 0.014934)
        self.assertEqual(decision["bar"], 0.867703)
        self.assertEqual(decision["baseline"], 0.847703)
        for name, entry in decision["gates"].items():
            self.assertTrue(entry["passed"], name)

    def test_the_bound_and_the_refused_arms_are_pinned(self):
        document = self.aggregate()
        self.assertEqual(document["arms"]["ceiling"]["f1"], 0.862637)
        self.assertEqual(document["arms"]["identity"]["f1"], 0.847703)
        self.assertEqual(document["arms"]["ceiling"]["cell_error"], 0.05)
        self.assertEqual(document["threshold"], {"fn": 109, "fp": 41, "tn": 2379, "tp": 471})
        self.assertEqual(document["next_hypothesis"]["price"]["fit_seconds"], 2254.717)

    def test_agents_scores_a_replacement_head_against_the_bound(self):
        text = " ".join(read("AGENTS.md").split())
        for phrase in ("A replacement head is scored against the head it replaces",
                       "must beat `0.862637`",
                       "scored against `0.847703` is refusing to compete"):
            self.assertIn(phrase, text, phrase)

    def test_direction_and_plan_carry_the_verdict_and_its_numerals(self):
        aggregate = self.aggregate()
        direction = read("docs/DIRECTION.md").split("## 4. What is retired", 1)[1]
        direction = direction.split("## 5. The wall protocol", 1)[0]
        plan = read("docs/PLAN.md")
        for value in (aggregate["arms"]["ceiling"]["f1"], aggregate["decision"]["margin"]):
            for document, name in ((direction, "DIRECTION"), (plan, "PLAN")):
                self.assertIn(f"{value:.6f}", document, f"{name} {value}")
        self.assertIn(f"{aggregate['decision']['gap']:.6f}", direction)
        self.assertIn("109", direction)
        self.assertIn("41", direction)
        for document, name in ((direction, "DIRECTION"), (plan, "PLAN")):
            for phrase in ("EXP-040", "component_capacity > 0", "0.862637"):
                self.assertIn(phrase, document, f"{name} {phrase}")

    def test_the_handoff_checkpoint_carries_the_verdict(self):
        text = read("docs/CHECKPOINT_LOG.md")
        self.assertIn("EXP-040: the existing occupancy head's readout is saturated", text)
        for phrase in ("0.862637", "0.005066", "0.05", "readout-saturated",
                       "component_capacity > 0"):
            self.assertIn(phrase, text, phrase)

    def test_the_gate_block_names_the_receipts_the_aggregate_records(self):
        verification = self.aggregate()["verification"]
        self.assertEqual(verification["gates_head"], "1d36116")
        self.assertEqual(verification["suite"]["tests"], 2969)
        self.assertEqual(verification["suite"]["status"], "passed")
        self.assertEqual(verification["corpus"]["verdict"], "corpus-valid")
        self.assertEqual(verification["corpus"]["defects"], 0)
        self.assertEqual(verification["corpus"]["cases"], 1728)
        state = read("docs/CHECKPOINT_LOG.md")
        for name in (verification["suite"]["path"], verification["corpus"]["path"]):
            self.assertIn(f"`{name}` at `1d36116`", state)
        self.assertIn("Both are historical: EXP-041 moved `scripts/`", state)

    def test_the_card_keeps_its_pre_run_arithmetic(self):
        text = read("docs/EXPERIMENT_CARDS.md")
        card = text.split("## EXP-040 ", 1)[1]
        card = card.split("\n## EXP-", 1)[0]
        for phrase in ("predicted `[0.850, 0.880]`", "`0.051191`", "`0.918894`",
                       "`0.026%`", "Nothing is fitted", "pre-registered before any EXP-040 receipt"):
            self.assertIn(phrase, card, phrase)
        self.assertEqual(self.aggregate()["card_outcome"]["contradiction"], None)


class HandoffCurrentPageTests(unittest.TestCase):
    """The entry point stays short, its history complete, and its gate covers this head.

    The failure this replaces: a 8,883-line handoff whose newest record sat below older material
    and whose checkpoint ordinals were reused, so a reader could cite the wrong "current state".
    """

    CURRENT = ROOT / "docs" / "CONTINUATION_STATE.md"
    ARCHIVE = ROOT / "docs" / "CHECKPOINT_LOG.md"
    HEADING = re.compile(r"^\*\*Checkpoint (\d{4}-\d{2}-\d{2}) \(([^)]+)\)", re.MULTILINE)
    GATE = re.compile(r"\*\*Gate receipt:\*\* `(?P<receipt>runs/[^`]+)`")
    LIMIT = 400

    def test_the_current_page_is_bounded(self):
        lines = self.CURRENT.read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(len(lines), self.LIMIT,
                             "the entry point must stay a short checkpoint, not the whole history")

    def test_checkpoint_labels_are_unique_per_date(self):
        labels = [match.groups()
                  for text in (self.CURRENT.read_text(encoding="utf-8"),
                               self.ARCHIVE.read_text(encoding="utf-8"))
                  for match in self.HEADING.finditer(text)]
        self.assertGreaterEqual(len(labels), 48, "the archive lost checkpoint entries")
        self.assertEqual(len(labels), len(set(labels)), "a checkpoint label appears twice")

    def test_the_current_gate_receipt_covers_the_shipped_head(self):
        text = self.CURRENT.read_text(encoding="utf-8")
        citations = list(self.GATE.finditer(text))
        self.assertEqual(len(citations), 1, "the current page cites exactly one gate receipt")
        data = json.loads((ROOT / citations[0].group("receipt")).read_text(encoding="utf-8"))
        recorded = data.get("git_head") or (data.get("tree") or {}).get("head")
        self.assertTrue(recorded, "the cited gate receipt records no head")
        self.assertFalse(data.get("git_dirty", False), "the cited gate ran on a dirty tree")
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip()
        if not head:
            self.skipTest("not a git checkout")
        self.assertEqual(recorded, head,
                         "the cited gate receipt must record this exact HEAD commit")
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch",
                                  citations[0].group("receipt")],
                                 cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(tracked.returncode, 0,
                            "gate receipts are ignored artifacts and must not be tracked")
        changed = subprocess.run(["git", "diff", "--name-only", recorded, head], cwd=ROOT,
                                 capture_output=True, text=True).stdout.splitlines()
        moved = [name for name in changed if name.startswith(("src/", "scripts/"))]
        self.assertEqual(moved, [], "code changed after the cited gate ran")



class RealScreenshotPriorityTests(unittest.TestCase):
    """The owner's 2026-12-16 direction: real-screenshot accuracy is the top priority and real screenshots are test inputs."""

    def test_agents_states_the_top_priority_and_test_policy(self):
        text = " ".join(read("AGENTS.md").split())
        for phrase in ("The top priority is accuracy on real screenshots",
                       "Real screenshots may be used for testing",
                       "occupied cells, floating cells, queue, hold",
                       "2026-12-16"):
            self.assertIn(phrase, text, phrase)

    def test_the_entry_points_agree_on_the_priority(self):
        for name in ("README.md", "docs/CORE_GOALS.md", "docs/DIRECTION.md",
                     "docs/CONTINUATION_STATE.md", "docs/PLAN.md"):
            text = " ".join(read(name).split())
            self.assertIn("top priority is accuracy on real screenshots", text, name)
            self.assertIn("Real screenshots may be used for testing", text, name)


if __name__ == "__main__":
    unittest.main()
