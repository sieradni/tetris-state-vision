"""The plan's reading is the measurement's reading.

`docs/PLAN.md` governs which question is worked next and states which way the measured information
ceiling sends Steps 1-2. A plan that drifts from its own number is the failure this contract
exists for: the page must keep naming the receipt, it must name the documents it amends or
supersedes, and the reading it states must equal the receipt's verdict rather than a memory of it.
"""

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "PLAN.md"
RECEIPT = ROOT / "docs" / "registration-ceiling-r1.json"


def plan_text():
    return PLAN.read_text(encoding="utf-8")


def receipt():
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


class PlanContractTests(unittest.TestCase):
    def test_the_plan_names_the_documents_it_changes(self):
        text = plan_text()
        for phrase in ("Amends", "Supersedes", "Leaves unchanged", "DIRECTION.md",
                       "DECISION_AUDIT.md", "COMPUTE.md"):
            self.assertIn(phrase, text, phrase)

    def test_the_plan_states_the_pivot_rule_and_the_bar(self):
        text = plan_text()
        self.assertIn("0.25", text)
        self.assertIn("coverage/abstention", text)

    def test_the_stated_reading_equals_the_receipt_verdict(self):
        data, text = receipt(), plan_text()
        verdict = data["verdict"]
        self.assertIn("registration-ceiling-r1.json", text)
        # The page's sentence must carry the receipt's own number, not a rounded memory of it.
        self.assertIn(f"{data['pooled']['median']:.6f}", text)
        low, high = data["pooled"]["median_ci95"]
        self.assertIn(f"{low:.7f}", text)
        self.assertIn(f"{high:.7f}", text)
        if verdict["reading"] == "proceed":
            self.assertIn("the pivot condition does not trigger", text)
        elif verdict["reading"] == "pivot":
            self.assertIn("pivots to the coverage/abstention product", text)
        else:
            self.fail("an undecided ceiling must not publish a plan reading")

    def test_the_receipt_is_three_draws_and_names_its_head(self):
        data = receipt()
        self.assertFalse(data["tree"]["dirty"])
        self.assertEqual(data["tree"]["head"], data["tree"]["expect_head"])
        self.assertEqual(len(data["draws"]), 3)
        for draw in data["draws"]:
            self.assertEqual(draw["cases"], 32)
            self.assertEqual(len(draw["case_ceilings_cells"]), 32)
        self.assertEqual(len(data["pooled"]["median_ci95"]), 2)
        self.assertEqual(data["device"], "cpu")

    def test_the_head_named_in_the_receipt_is_reachable(self):
        head = receipt()["tree"]["head"]
        try:
            result = subprocess.run(["git", "merge-base", "--is-ancestor", head, "HEAD"],
                                    cwd=ROOT, capture_output=True)
        except OSError:
            self.skipTest("git is unavailable")
        if result.returncode == 128:
            self.skipTest("not a git checkout")
        self.assertEqual(result.returncode, 0, f"receipt head {head} is not reachable from HEAD")


if __name__ == "__main__":
    unittest.main()
