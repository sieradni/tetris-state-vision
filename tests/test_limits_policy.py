"""The policy is stated once, enforced by one number, and costs what it says.

`docs/COMPUTE.md` is the single canonical page: the limits in its table and the change-cost
model in section 4. Two devices already failed by restating a number: V-217 had the worker
enforcing a `2 GiB` literal while the policy said `8 GiB`, and V-218 showed an accelerator
ceiling that ignored the CUDA context. The quieter failure is a page that repeats a limit and
drifts, or a workflow that charges every edit for gates it does not need. These contracts pin the
engine number, the harnesses' acceptance of it, the fact that only the canonical page states a
figure, and the existence of a cost model the other pages point at.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

GIB = 1024**3

POLICY_PAGE = ROOT / "docs" / "COMPUTE.md"
DEFERRING_PAGES = ("AGENTS.md", "README.md", "CONTRIBUTING.md", "docs/RESOURCE_GUARD.md",
                   "docs/SPACE_PLAN.md", "docs/DECISION_AUDIT.md", "docs/PLAN.md")
# Append-only history keeps its dated numbers: an entry that explains a past decision must not be
# rewritten to agree with today's policy.
HISTORY_PAGES = ("docs/BUG_LOG.md", "docs/CONTINUATION_STATE.md", "docs/ROADMAP.md")
# A figure from section 2 that a deferring page repeats has started to own a number it does not
# enforce. Frozen experiment cards are exempt: a cost line is a record of what that run declared.
POLICY_FIGURES = ("min(physical/3, 8 GiB)", "min(physical RAM/3, 8 GiB)", "wall `<= 6 h`",
                  "6 h maximum", "90% of the OS commit limit", "min(2 GiB, physical/8)",
                  "36 GiB")


class EngineLimitTests(unittest.TestCase):
    def test_the_engine_cap_is_the_policy_ceiling_and_six_hours(self):
        import run_bounded

        self.assertEqual(run_bounded.MAX_WALL_SECONDS, 6*3600)
        self.assertEqual(run_bounded.policy_ceiling_bytes(12*GIB), 4*GIB)
        self.assertEqual(run_bounded.policy_ceiling_bytes(30*GIB), 8*GIB)
        self.assertEqual(run_bounded.policy_ceiling_bytes(60*GIB), 8*GIB)

    def test_the_training_harnesses_accept_the_full_policy_wall(self):
        # The 3,500 s bound these two harnesses carried was an artefact of the one-hour cap and
        # refused a legitimate six-hour run; they now take the engine's own constant.
        import run_bounded
        import exp001_corner_probe
        import exp001b_render_compare

        for module in (exp001_corner_probe, exp001b_render_compare):
            self.assertEqual(module.MAX_WALL_SECONDS, run_bounded.MAX_WALL_SECONDS,
                             module.__name__)


class StatedOnceTests(unittest.TestCase):
    def test_the_policy_page_states_the_numbers(self):
        text = POLICY_PAGE.read_text(encoding="utf-8")
        for figure in ("min(physical/3, 8 GiB)", "6 h", "--threads", "--gpu-mib",
                       "min(2 GiB, physical/8)", "90%", "Heavy jobs in flight", "36 GiB"):
            self.assertIn(figure, text, figure)

    def test_the_policy_page_states_the_change_cost_model(self):
        # The missing half of the policy: which change needs which gate. V-221 records that the
        # repository had the limits but not this, so every edit paid for the milestone gates.
        text = POLICY_PAGE.read_text(encoding="utf-8")
        for phrase in ("What a change costs", "Docs or prose only", "Local code",
                       "Shared machinery", "Evidence, claim or training run", "Milestone",
                       "not a per-change toll", "**Short run.**", "**Clean tree.**"):
            self.assertIn(phrase, text, phrase)

    def test_the_frozen_source_rule_is_a_stated_guideline(self):
        # The re-issue procedure was practised twice (V-217, V-219) before it was written down.
        text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("re-issue the evidence as a new revision", text)
        self.assertIn("never hand-edit a digest", text)

    def test_every_other_page_defers_to_the_policy_page(self):
        for name in DEFERRING_PAGES:
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("COMPUTE.md", text, f"{name} does not point at the source of truth")

    def test_no_deferring_page_restates_a_policy_figure(self):
        for name in DEFERRING_PAGES:
            text = (ROOT / name).read_text(encoding="utf-8")
            for figure in POLICY_FIGURES:
                self.assertNotIn(figure, text, f"{name} restates the policy figure {figure!r}")

    def test_no_page_makes_the_full_suite_a_per_change_requirement(self):
        for name in (POLICY_PAGE, *(ROOT / page for page in DEFERRING_PAGES)):
            text = " ".join(name.read_text(encoding="utf-8").lower().split())
            for mandate in ("full suite for every change", "every commit needs the full suite",
                            "run the full suite before every commit"):
                self.assertNotIn(mandate, text, f"{name} re-imposes the per-change suite")

    def test_no_policy_page_restates_the_retired_two_gib_cap(self):
        # Historical wording is fine when it says it is historical; a present-tense claim that the
        # engine caps a job at 2 GiB is the V-217 defect restated in prose.
        for name in DEFERRING_PAGES + tuple(
                str(path.relative_to(ROOT)) for path in sorted(POLICY_PAGE.parent.glob("M3_*.md"))):
            text = (ROOT / name).read_text(encoding="utf-8")
            if "then-current" in text:
                text = text.replace("then-current", "")
            for claim in ("caps a bounded job at 2 GiB", "2 GiB bounded-job cap."):
                self.assertNotIn(claim, text, f"{name} still states the retired cap as current")


class GateInventoryTests(unittest.TestCase):
    """No automation may re-impose the regime V-221 removed.

    The repository had no CI, hooks or task runner when the cost model landed, so its only gates
    are the test suite, `tools/check_frozen_evidence.py` and the opt-in evidence recorders. That
    is exactly what COMPUTE.md section 4 describes, so it is pinned: a per-change gate cannot
    appear as a side effect of an ordinary edit. Adding automation is a policy change - it names
    its tier in COMPUTE.md section 4 and updates this contract deliberately.
    """

    AUTOMATION = (".github/workflows/", ".gitlab-ci.yml", ".pre-commit-config.yaml",
                  "Makefile", "makefile", "justfile", "Justfile", "Taskfile.yml",
                  "tox.ini", "noxfile.py")

    def test_no_per_change_gate_is_wired_into_the_repository(self):
        tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                                 text=True).stdout.split()
        for surface in self.AUTOMATION:
            offenders = ([name for name in tracked if name.startswith(surface)]
                         if surface.endswith("/") else
                         [name for name in tracked if name == surface])
            self.assertEqual(offenders, [],
                             f"{surface} would re-impose a gate on every change; wire it to a "
                             "COMPUTE.md section 4 tier before adding it")

    def test_the_frozen_evidence_gate_stays_in_the_evidence_tier(self):
        # The one standalone gate reads committed bytes and runs no suite, no child process and
        # no run directory, so it costs a docs-only change nothing.
        text = (ROOT / "tools" / "check_frozen_evidence.py").read_text(encoding="utf-8")
        for forbidden in ("unittest", "pytest", "discover", "subprocess", "runs/"):
            self.assertNotIn(forbidden, text,
                             f"the frozen-evidence gate gained {forbidden!r}, which makes it "
                             "more than an evidence-tier check")
        self.assertIn("no test suite", text)


if __name__ == "__main__":
    unittest.main()
