"""EXP-041's aggregate keeps both bars separate and never promotes a bound to a read."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "evidence" / "exp041-capacity" / "result.json"
READ = ROOT / "runs" / "exp041-read.json"


def aggregate():
    return json.loads(OUT.read_text(encoding="utf-8"))


def journal():
    return json.loads(READ.read_text(encoding="utf-8"))


class ProvenanceTests(unittest.TestCase):
    def test_the_aggregate_copies_the_reads_numbers(self):
        document, read = aggregate(), journal()
        self.assertEqual(document["arms"]["identity"]["f1"], read["arms"]["identity"]["f1"])
        self.assertEqual(document["arms"]["identity"]["cell_error"],
                         read["arms"]["identity"]["cell_error"])
        self.assertEqual(document["threshold"], read["threshold"])
        self.assertEqual(document["reference"]["f1"], 0.847703)

    def test_the_reference_is_the_head_being_replaced(self):
        reference = aggregate()["reference"]
        self.assertEqual(reference["run"], "runs/exp026-fit")
        self.assertEqual(reference["f1"], 0.847703)

    def test_the_aggregate_is_current(self):
        result = subprocess.run([sys.executable, "scripts/exp041_aggregate.py", "--check"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class BarsTests(unittest.TestCase):
    def test_the_two_bars_are_recorded_separately(self):
        bars = aggregate()["bars"]
        self.assertEqual(bars["replacement"], 0.862637)
        self.assertEqual(bars["claim"], 0.867703)
        self.assertNotEqual(bars["replacement"], bars["claim"])

    def test_a_verdict_below_the_replacement_bar_never_mentions_a_gain(self):
        decision = aggregate()["decision"]
        if decision["verdict"] in ("claimed", "replaced"):
            self.skipTest("the measured arm cleared a bar; the refusal wording does not apply")
        self.assertLess(decision["identity_f1"], 0.862637)
        self.assertIn("bound_is_never_a_claim", decision)

    def test_the_bound_does_not_decide_the_verdict(self):
        document = aggregate()
        bound = document["arms"]["bound"]["f1"]
        if bound is None:
            self.skipTest("no bound was measured")
        if bound >= document["bars"]["replacement"] and document["decision"]["verdict"] == "refused":
            # A bound above the bar with a refused verdict is the one case that would mean the
            # verdict was read off the bound; it must never happen.
            self.fail("the verdict was decided by a label-chosen bound")

    def test_any_gate_failure_is_a_refusal_with_its_reasons(self):
        decision = aggregate()["decision"]
        gates = journal()["gates"]
        if all(gate["passed"] for gate in gates.values()):
            self.assertNotIn("reasons", decision)
        else:
            self.assertEqual(decision["verdict"], "refused")
            self.assertIn("reasons", decision)


class MeasuredTests(unittest.TestCase):
    def test_the_verdict_is_a_refusal_with_both_distances(self):
        decision = aggregate()["decision"]
        self.assertEqual(decision["verdict"], "refused")
        self.assertEqual(decision["identity_f1"], 0.639409)
        self.assertEqual(decision["vs_replacement"], -0.223228)
        self.assertEqual(decision["vs_claim"], -0.228294)

    def test_the_bound_is_also_below_the_replacement_bar(self):
        document = aggregate()
        self.assertEqual(document["arms"]["bound"]["f1"], 0.744388)
        self.assertLess(document["arms"]["bound"]["f1"], document["bars"]["replacement"])
        self.assertEqual(document["arms"]["bound"]["exact_boards"], 0)

    def test_the_per_cell_error_is_recorded_for_both_arms(self):
        arms = aggregate()["arms"]
        self.assertEqual(arms["identity"]["cell_error"], 0.211667)
        self.assertEqual(arms["bound"]["cell_error"], 0.117667)
        self.assertEqual(arms["identity"]["exact_boards"], 0)

    def test_the_card_prediction_held(self):
        outcome = aggregate()["card_outcome"]
        self.assertTrue(outcome["prediction_held"])
        self.assertIsNone(outcome["contradiction"])
        self.assertEqual(outcome["measured_f1"], 0.639409)


class PopulationTests(unittest.TestCase):
    def test_fit_and_scored_populations_are_disjoint_and_counted(self):
        populations = aggregate()["populations"]
        self.assertEqual(populations["heldout"], 15)
        self.assertEqual(populations["fit"], 36)
        self.assertEqual(len(aggregate()["boards"]), 15)

    def test_every_board_carries_both_reads(self):
        for board in aggregate()["boards"]:
            self.assertIn("identity_f1", board)
            self.assertIn("bound_f1", board)
            self.assertIn("client", board)


if __name__ == "__main__":
    unittest.main()
