"""The review's headline numbers must stay reproducible from committed bytes.

The instrument is read-only: no training, no model forward, no threshold. It fails if a
re-derived value disagrees with the committed aggregate it supports, and it labels the two
figures whose per-cell or per-board inputs are not committed as stored-only.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReviewNumbersTests(unittest.TestCase):
    def test_recomputation_script_matches_committed_aggregates(self):
        completed = subprocess.run(
            [sys.executable, "scripts/review_numbers.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        output = completed.stdout + completed.stderr
        self.assertEqual(completed.returncode, 0, output)
        for line in (
            "recomputed development: 2/9 exact; 0/7 non-empty exact",
            "F1@0 0.439024390244",
            "F1@0 0.974763406940",
            "F1@0 0.037151702786",
            "status: STORED, NOT RECOMPUTABLE",
            "per-board displacements in the committed scope: no",
        ):
            self.assertIn(line, completed.stdout)


if __name__ == "__main__":
    unittest.main()
