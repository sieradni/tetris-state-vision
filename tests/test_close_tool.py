"""The closing tool's registry and block discipline, pinned without touching a receipt."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts")]

import exp042_close as close  # noqa: E402


class RegistryTests(unittest.TestCase):
    def test_every_trial_names_its_own_header_aggregate_and_suite(self):
        headers = {spec["header"] for spec in close.TRIALS.values()}
        self.assertEqual(len(headers), len(close.TRIALS))
        self.assertEqual({spec["suite_glob"] for spec in close.TRIALS.values()}, {close.SUITE_GLOB})
        aggregates = {spec["aggregate"] for spec in close.TRIALS.values()}
        self.assertEqual(len(aggregates), len(close.TRIALS))
        for trial, spec in close.TRIALS.items():
            self.assertTrue(spec["aggregate"].startswith("docs/evidence/"), trial)
            self.assertTrue(spec["aggregate"].endswith("/result.json"), trial)
            self.assertIn("EXP-", spec["header"])
        self.assertTrue((ROOT/close.TRIALS["EXP-042"]["aggregate"]).is_file())

    def test_the_corpus_gate_is_shared_because_it_belongs_to_the_corpus(self):
        self.assertEqual(close.TRIALS["EXP-043"]["corpus_glob"],
                         close.TRIALS["EXP-042"]["corpus_glob"])

    def test_the_suite_is_repo_wide_and_shared(self):
        # The suite proves the repository, not one trial: every block cites the same run at one head.
        globs = {spec["suite_glob"] for spec in close.TRIALS.values()}
        self.assertEqual(globs, {close.SUITE_GLOB})
        self.assertEqual(close.SUITE_GLOB, "runs/exp0[0-9][0-9]-suite-r*-job.json")


class BlockTests(unittest.TestCase):
    def document(self):
        return ("# Handoff\n\n"
                "**Verification of the EXP-043 head (2026-11-24).** old\n"
                "- EXP-043 body\n\n"
                "**Verification of the EXP-042 head (2026-11-24).** old\n"
                "- EXP-042 body\n\n"
                "**Checkpoint 2026-11-24 - x.** tail\n")

    def test_a_block_ends_at_the_next_verification_header(self):
        document = self.document()
        start, end = close.block_bounds(document, close.TRIALS["EXP-043"]["header"])
        self.assertIn("EXP-043 body", document[start:end])
        self.assertNotIn("EXP-042 body", document[start:end])

    def test_the_last_block_ends_at_the_checkpoint(self):
        document = self.document()
        start, end = close.block_bounds(document, close.TRIALS["EXP-042"]["header"])
        self.assertIn("EXP-042 body", document[start:end])
        self.assertNotIn("tail", document[start:end])

    def test_writing_is_idempotent(self):
        document = self.document()
        text = ("**Verification of the EXP-043 head (2026-11-24).** new\n- one line\n")
        once, changed = close.write_state(document, close.TRIALS["EXP-043"]["header"], text)
        self.assertTrue(changed)
        twice, changed_again = close.write_state(once, close.TRIALS["EXP-043"]["header"], text)
        self.assertFalse(changed_again)
        self.assertEqual(once, twice)

    def test_a_missing_block_is_inserted_after_the_title(self):
        document = "# Handoff\n\nbody\n"
        text = "**Verification of the EXP-043 head (2026-11-24).** new\n"
        written, changed = close.write_state(document, close.TRIALS["EXP-043"]["header"], text)
        self.assertTrue(changed)
        self.assertTrue(written.startswith("# Handoff\n\n**Verification of the EXP-043 head"))


if __name__ == "__main__":
    unittest.main()
