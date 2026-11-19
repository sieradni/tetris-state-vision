"""The plan's reading is the measurement's reading.

`docs/PLAN.md` governs which question is worked next and states which way the measured information
ceiling sends Steps 1-2. A plan that drifts from its own number is the failure this contract
exists for: the page must keep naming the receipt, it must name the documents it amends or
supersedes, and the reading it states must equal the receipt's verdict rather than a memory of it.
"""

import json
import os
import re
import subprocess
import tempfile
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


GATE = re.compile(r"\*\*Gate receipt:\*\* `(?P<receipt>runs/[^`]+)`"
                 r"(?: at `(?P<head>[0-9a-f]{7,40})`)?")
STATE_DOCS = ("docs/CONTINUATION_STATE.md", "docs/PLAN.md")   # PLAN is included once it cites a gate


def _git(*arguments):
    result = subprocess.run(("git", *arguments), cwd=ROOT, capture_output=True, text=True)
    return result.returncode, result.stdout.strip()


def recorded_head(data):
    """The commit a receipt says it ran at: the runner's own field, else a harness tree block."""
    if data.get("git_head"):
        return data["git_head"]
    return (data.get("tree") or {}).get("head")


def check_gate_receipts(text, root, head):
    """Refuse any gate citation a receipt cannot back.

    A run cannot observe its own completion, so a citation of the receipt being written by the run
    executing this check is validated for identity only; everywhere else the receipt must also say
    `passed`. Code must not have moved after the gate ran: a docs or test commit on top is expected,
    a `src/` or `scripts/` change is not.
    """
    citations = list(GATE.finditer(text))
    if not citations:
        raise AssertionError("no `**Gate receipt:**` citation in the state documents")
    for citation in citations:
        relative = citation.group("receipt")
        path = Path(root) / relative
        if not path.is_file():
            raise AssertionError(f"cited gate receipt does not exist: {relative}")
        data = json.loads(path.read_text(encoding="utf-8"))
        recorded = recorded_head(data)
        if not recorded:
            raise AssertionError(f"{relative} records no commit it ran at")
        cited = citation.group("head")
        if cited and not (recorded.startswith(cited) or cited.startswith(recorded)):
            raise AssertionError(f"cited head {cited} differs from {relative}'s own {recorded}")
        if _git("cat-file", "-e", recorded + "^{commit}")[0] != 0:
            raise AssertionError(f"{relative} records {recorded}, which is not a commit")
        if _git("merge-base", "--is-ancestor", recorded, head)[0] != 0:
            raise AssertionError(f"{relative} records {recorded}, not reachable from {head}")
        own_run = (data.get("job_name") is not None
                   and data.get("job_name") == os.environ.get("TETRIS_VISION_JOB_NAME"))
        # A runner receipt is authoritative about its own exit status; a harness receipt (no
        # supervisor fields) proves its run through its `tree` block instead and carries none.
        runner_receipt = "supervisor_pid" in data or "job_name" in data
        if runner_receipt and not own_run and data.get("status") != "passed":
            raise AssertionError(f"{relative} did not pass: {data.get('status')}")
        code, changed = _git("diff", "--name-only", recorded, head)
        if code != 0:
            raise AssertionError(f"cannot diff {recorded}..{head}")
        moved = [line for line in changed.splitlines()
                 if line.startswith(("src/", "scripts/"))]
        if moved:
            raise AssertionError(f"code changed after {relative} ran: {moved[:3]}")


class GateReceiptTests(unittest.TestCase):
    def test_every_documented_gate_receipt_is_backed(self):
        text = "\n".join((ROOT / name).read_text(encoding="utf-8") for name in STATE_DOCS)
        check_gate_receipts(text, ROOT, _git("rev-parse", "HEAD")[1])

    def test_a_clean_citation_is_accepted(self):
        # Positive control: the checker must accept a well-formed runner receipt, not merely raise.
        head = _git("rev-parse", "HEAD")[1]
        with tempfile.TemporaryDirectory() as scratch:
            runs = Path(scratch) / "runs"
            runs.mkdir()
            (runs / "gate.json").write_text(json.dumps(
                {"git_head": head, "git_dirty": False, "status": "passed",
                 "job_name": "Local\\fixture", "supervisor_pid": 1}), encoding="utf-8")
            check_gate_receipts("**Gate receipt:** `runs/gate.json`", scratch, head)

    def test_a_missing_receipt_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            text = "**Gate receipt:** `runs/absent.json`"
            with self.assertRaises(AssertionError):
                check_gate_receipts(text, scratch, _git("rev-parse", "HEAD")[1])

    def test_a_receipt_without_a_head_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            runs = Path(scratch) / "runs"
            runs.mkdir()
            (runs / "gate.json").write_text(json.dumps({"status": "passed"}), encoding="utf-8")
            text = "**Gate receipt:** `runs/gate.json`"
            with self.assertRaises(AssertionError):
                check_gate_receipts(text, scratch, _git("rev-parse", "HEAD")[1])

    def test_a_failed_runner_receipt_is_refused(self):
        head = _git("rev-parse", "HEAD")[1]
        with tempfile.TemporaryDirectory() as scratch:
            runs = Path(scratch) / "runs"
            runs.mkdir()
            (runs / "gate.json").write_text(json.dumps(
                {"git_head": head, "status": "failed", "job_name": "Local\\fixture",
                 "supervisor_pid": 1}), encoding="utf-8")
            with self.assertRaises(AssertionError):
                check_gate_receipts("**Gate receipt:** `runs/gate.json`", scratch, head)

    def test_a_disagreeing_cited_head_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            runs = Path(scratch) / "runs"
            runs.mkdir()
            (runs / "gate.json").write_text(RECEIPT.read_text(encoding="utf-8"), encoding="utf-8")
            text = "**Gate receipt:** `runs/gate.json` at `0000000`"
            with self.assertRaises(AssertionError):
                check_gate_receipts(text, scratch, _git("rev-parse", "HEAD")[1])


if __name__ == "__main__":
    unittest.main()
