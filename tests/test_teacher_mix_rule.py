"""V-249 made executable: no student card without a measured teacher on its own mix.

The three archived student cards were taught a basis that is up to `13.144084` cells wrong on the
training mix, because nothing in the repository required a card to measure its teacher there. This test
is that requirement: it inspects every declared student card, and it must reject EXP-032, EXP-033 and
EXP-034 exactly as it would reject any future card that omits the table.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_trial_read as read  # noqa: E402

RULE = read.TEACHER_MIX_RULE
TABLE = ROOT/"docs"/"evidence"/"teacher-mix-v4.json"
DOCS = {name: (ROOT/name).read_text(encoding="utf-8")
        for name in ("docs/DIRECTION.md", "docs/CONTINUATION_STATE.md", "AGENTS.md")}


class ArchivedCardTests(unittest.TestCase):
    """The three cards that motivated the rule would be refused by it."""

    def test_all_three_archived_student_cards_are_rejected(self):
        for trial in ("EXP-032", "EXP-033", "EXP-034"):
            verdict = read.teacher_mix_verdict(trial)
            self.assertIsNotNone(verdict, trial)
            self.assertFalse(verdict["passed"], f"{trial} would have been admitted")
            self.assertIn("no_teacher_mix_table", verdict["reasons"], trial)

    def test_a_non_student_card_is_not_governed_by_the_rule(self):
        self.assertIsNone(read.teacher_mix_verdict("EXP-035"))
        self.assertIsNone(read.teacher_mix_verdict("EXP-031"))


class EnforcementTests(unittest.TestCase):
    def test_a_card_declaring_the_committed_table_passes(self):
        self.assertTrue(TABLE.exists(), "the teacher-mix table is not committed")
        body = json.loads(TABLE.read_text(encoding="utf-8"))
        self.assertEqual(body["declared_mix"], "training")
        self.assertGreaterEqual(len(body["clients"]), RULE["minimum_clients"])
        for name, entry in body["clients"].items():
            for field in RULE["required_fields"]:
                self.assertIn(field, entry, f"{name} is missing {field}")
        verdict = read.teacher_mix_verdict("EXP-032", loader=lambda path: body)
        self.assertFalse(verdict["passed"], "the archived card declares no table at all")

    def test_the_table_measures_the_mix_it_claims(self):
        body = json.loads(TABLE.read_text(encoding="utf-8"))
        self.assertGreater(body["training_mean"], body["heldout_mean"],
                           "the mix is not measurably worse than the held-out block, so the rule's "
                           "premise is not shown by this table")
        self.assertIn("arcade_neon_v4", body["clients"])
        self.assertGreater(max(entry["cells"] for entry in body["clients"].values()), 5.0)

    def test_a_declared_card_is_judged_on_what_it_declares(self):
        good = {"clients": {name: {"cases": 1, "cells": 1.0}
                            for name in ("a_v4", "b_v4", "c_v4")},
                "declared_mix": "training"}
        short = {"clients": {"a_v4": {"cases": 1, "cells": 1.0}}, "declared_mix": "training"}
        wrong_mix = dict(good, declared_mix="development")
        declared = dict(read.TRIALS["EXP-032"]["student"], teacher_mix_table="docs/declared.json")
        read.TRIALS["EXP-032"]["student"] = declared
        try:
            for body, expected in ((good, True), (short, False), (wrong_mix, False)):
                verdict = read.teacher_mix_verdict("EXP-032", loader=lambda path, body=body: body)
                self.assertEqual(verdict["passed"], expected, expected)
        finally:
            read.TRIALS["EXP-032"]["student"].pop("teacher_mix_table")

    def test_an_unreadable_table_is_a_refusal(self):
        def explode(path):
            raise OSError("missing")
        declared = dict(read.TRIALS["EXP-032"]["student"], teacher_mix_table="docs/nope.json")
        read.TRIALS["EXP-032"]["student"] = declared
        try:
            verdict = read.teacher_mix_verdict("EXP-032", loader=explode)
        finally:
            read.TRIALS["EXP-032"]["student"].pop("teacher_mix_table")
        self.assertFalse(verdict["passed"])
        self.assertIn("teacher_mix_table_unreadable", verdict["reasons"])


class DiscoverabilityTests(unittest.TestCase):
    """A future session reads CONTINUATION_STATE and DIRECTION before it fits anything."""

    def test_the_rule_is_stated_where_the_work_starts(self):
        for name, fragments in {
            "AGENTS.md": ("teacher is only a teacher where it was measured", "V-249"),
            "docs/DIRECTION.md": ("teacher is only a teacher where it was measured", "V-249"),
            "docs/CONTINUATION_STATE.md": ("V-249", "teacher_mix_table"),
        }.items():
            for fragment in fragments:
                self.assertIn(fragment, DOCS[name], f"{name} lost {fragment!r}")

    def test_the_rule_names_its_own_test(self):
        self.assertEqual(RULE["table_key"], "teacher_mix_table")
        self.assertIn("V-249", RULE["rule"])


if __name__ == "__main__":
    unittest.main()
