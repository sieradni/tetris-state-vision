"""EXP-055's repaired gates: what the zero-noise assertion must and must not require.

V-287 is the defect these tests exist for. EXP-054 asserted that every arm reproduced the truth at
zero noise; the three control arms did and the `lambda`-weighted prior arm read `0.6`, because at
zero noise the margins are only `+-1` per cell and prior confidence of the same order decides a cell
legitimately. A gate that fails a correct instrument is as expensive as one that passes a broken one,
so the repaired assertion is tested on both sides: controls at `1.0` pass, a control that corrupts a
clean board is refused, and the prior arm's rate never enters the verdict.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp055_validity_prior as prior  # noqa: E402


def zero_row(identity=1.0, support=1.0, shuffled=1.0, trained=0.6):
    return {"exact_rate": {"identity": identity, "support": support,
                           "prior": trained, "shuffled_prior": shuffled}}


class NoiseIdentityGateTests(unittest.TestCase):
    def test_the_measured_attempt_passes_with_the_prior_at_six_tenths(self):
        block = prior.noise_identity_gate(zero_row())
        self.assertTrue(block["passed"])
        self.assertIn("0.6", block["detail"])

    def test_a_control_that_corrupts_a_clean_board_is_refused(self):
        self.assertFalse(prior.noise_identity_gate(zero_row(identity=0.9))["passed"])
        self.assertFalse(prior.noise_identity_gate(zero_row(support=0.9))["passed"])
        self.assertFalse(prior.noise_identity_gate(zero_row(shuffled=0.9))["passed"])

    def test_the_prior_arms_own_rate_never_decides_the_gate(self):
        self.assertTrue(prior.noise_identity_gate(zero_row(trained=0.0))["passed"])
        self.assertTrue(prior.noise_identity_gate(zero_row(trained=1.0))["passed"])


class ReproductionGateTests(unittest.TestCase):
    def setUp(self):
        self.crossings = {arm: {"reaches": True, "per_cell_error": 0.001*(index+1)}
                          for index, arm in enumerate(prior.ARMS)}
        self.separation = {"flips": 0.96, "floating": 0.98, "cluster": 0.93}
        self.earlier = {"crossings": {arm: {"per_cell_error": 0.001*(index+1)}
                                      for index, arm in enumerate(prior.ARMS)},
                        "prior": {"lambda": 0.2,
                                  "validation_auc": {"flips": 0.96, "floating": 0.98,
                                                     "cluster": 0.93}}}
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name)/"exp054-prior.json"
        self.path.write_text(json.dumps(self.earlier), encoding="utf-8")
        self.original = prior.PREVIOUS
        prior.PREVIOUS = self.path

    def tearDown(self):
        prior.PREVIOUS = self.original
        self.temporary.cleanup()

    def test_identical_measurements_pass(self):
        self.assertTrue(prior.reproduction_of_the_attempt(self.crossings, 0.2,
                                                          self.separation)["passed"])

    def test_a_moved_crossing_is_refused(self):
        moved = {arm: dict(block) for arm, block in self.crossings.items()}
        moved["prior"]["per_cell_error"] = 0.002
        self.assertFalse(prior.reproduction_of_the_attempt(moved, 0.2,
                                                           self.separation)["passed"])

    def test_a_moved_lambda_or_auc_is_refused(self):
        self.assertFalse(prior.reproduction_of_the_attempt(self.crossings, 0.05,
                                                           self.separation)["passed"])
        worse = {"flips": 0.96, "floating": 0.98, "cluster": 0.80}
        self.assertFalse(prior.reproduction_of_the_attempt(self.crossings, 0.2, worse)["passed"])

    def test_a_missing_previous_report_is_refused(self):
        prior.PREVIOUS = Path(self.temporary.name)/"absent.json"
        self.assertFalse(prior.reproduction_of_the_attempt(self.crossings, 0.2,
                                                           self.separation)["passed"])


if __name__ == "__main__":
    unittest.main()
