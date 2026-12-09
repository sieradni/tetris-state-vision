"""Research decisions are the agent's; only product and release scope is the owner's.

The failure this guards is not a wrong number. It is a page telling the next agent
to stop and wait for a signature that AGENTS.md does not require: a fork "left with
the owner", a plan that "defers" a lever because funding is the owner's, a corpus
decision converted into a request. Each of those costs a day and answers nothing.

AGENTS.md is the normative page. The live pages below are the ones an agent reads
before proposing work, so a blocking sentence there is a blocker whatever AGENTS.md
says. History is exempt: BUG_LOG, CHECKPOINT_LOG and ROADMAP keep their dated wording.
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The entry points an agent reads before it proposes work. Historical pages are exempt.
LIVE_PAGES = ("README.md", "docs/PLAN.md", "docs/CONTINUATION_STATE.md",
              "docs/CORE_GOALS.md")

# A sentence that tells a reader to wait for a signature, or that reserves a decision.
# Phrases that reserve a pending decision. A reference to a decision the owner already made
# ("the owner's decision of 2026-12-04 amends rule 1") is history, not a blocker, so the scan
# matches the reserving forms only.
BLOCKING = (
    "is an owner decision",
    "awaits the owner",
    "owner's word",
    "stays the owner's",
    "still the owner's",
    "the fork is the owner's",
    "the owner's to make",
    "left to the owner",
    "left with the owner",
    "needs the owner",
    "requires the owner",
    "owner approval",
    "owner's approval",
    "waiting on the owner",
)

RESERVED = (
    "a product claim or a release statement",
    "real captures (permission, review, and the declaration of a",
    "any push, deployment or publishing",
    "any change to this list",
)


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def reserved_block():
    text = read("AGENTS.md")
    start = text.index("## Decision rights")
    return text[start:text.index("\n## ", start)]


class DecisionRightsTests(unittest.TestCase):
    def test_agents_states_a_reserved_list_and_only_that(self):
        block = reserved_block()
        for phrase in RESERVED:
            self.assertIn(phrase, block, phrase)

    def test_thresholds_and_bars_are_not_reserved(self):
        block = reserved_block()
        self.assertIn("thresholds and bars", block)
        # The card list, not the reservation list, is where they sit.
        reserved = block.split("**Reserved to the owner, and nothing else:**", 1)[1]
        reserved = reserved.split("**Ordinary research parameters", 1)[0]
        self.assertNotIn("thresholds and bars", reserved)

    def test_the_policy_tells_the_agent_to_decide(self):
        text = " ".join(read("AGENTS.md").split())
        for phrase in ("is the agent's to make",
                       "decide it: take the decision the committed evidence supports",
                       "Integrity is not ownership",
                       "A page that reserves a research decision is stale",
                       "Do not ask twice"):
            self.assertIn(phrase, text, phrase)

    def test_pre_registration_survives_the_grant(self):
        # Free decision rights must not become freedom to move a bar after its run.
        text = " ".join(read("AGENTS.md").split())
        self.assertIn("is fixed before its run and is never edited after it", text)
        self.assertIn("never licenses moving a bar after seeing its result", text)

    def test_the_direction_record_carries_the_amendment(self):
        text = read("docs/DIRECTION.md")
        self.assertIn("## Addendum eighty-two", text)
        addendum = text.split("## Addendum eighty-two", 1)[1]
        self.assertIn("reserved", addendum)
        for phrase in ("a product claim", "real captures", "push, deployment or publishing"):
            self.assertIn(phrase, addendum, phrase)


class NoBlockingSentenceTests(unittest.TestCase):
    def test_no_live_page_waits_for_a_signature(self):
        offenders = []
        for name in LIVE_PAGES:
            text = " ".join(read(name).lower().split())
            for phrase in BLOCKING:
                if phrase in text:
                    offenders.append(f"{name}: {phrase!r}")
        self.assertEqual(offenders, [],
                         "a live page reserves a research decision:\n" + "\n".join(offenders))

    def test_the_scan_can_see_a_blocker(self):
        # Positive control: the guard must fail on the sentence it forbids.
        page = "The fork is the owner's and stays open: fund it."
        self.assertIn("the fork is the owner's", page.lower())
        self.assertTrue(any(phrase in page.lower() for phrase in BLOCKING))

    def test_the_checkpoint_log_keeps_its_history(self):
        # History is exempt, and it must stay exempt: the record is not rewritten.
        archive = read("docs/CHECKPOINT_LOG.md")
        self.assertGreater(len(archive.splitlines()), 1000)


class PowerInstrumentTests(unittest.TestCase):
    def test_the_policy_names_the_instrument_that_precedes_a_card(self):
        text = " ".join(read("AGENTS.md").split())
        self.assertIn("tools/power_check.py", text)
        self.assertIn("smallest effect its population can resolve", text)
        self.assertTrue((ROOT / "tools" / "power_check.py").is_file())

    def test_the_instrument_is_not_a_priced_source(self):
        # It measures a card's resolvability; it is not on the read's path, so it must not
        # join the frozen source catalogue every appearance receipt pins.
        catalogue = (ROOT / "scripts" / "source_snapshot.py").read_text(encoding="utf-8")
        self.assertNotIn("power_check.py", catalogue)


if __name__ == "__main__":
    unittest.main()
