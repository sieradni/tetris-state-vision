"""EXP-040's aggregate is pinned to the journal it copies, number for number."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "evidence" / "exp040-occupancy" / "result.json"
READ = ROOT / "runs" / "exp040-read-r2.json"


def aggregate():
    return json.loads(OUT.read_text(encoding="utf-8"))


def journal():
    return json.loads(READ.read_text(encoding="utf-8"))


class ProvenanceTests(unittest.TestCase):
    def test_the_aggregate_copies_the_reads_numbers(self):
        document, read = aggregate(), journal()
        self.assertEqual(document["arms"]["identity"]["f1"], read["arms"]["identity"]["f1_at_zero"])
        self.assertEqual(document["arms"]["ceiling"]["f1"], read["arms"]["ceiling"]["f1"])
        self.assertEqual(document["arms"]["identity"]["cell_error"],
                         read["arms"]["identity"]["cell_error"])
        self.assertEqual(document["arms"]["ceiling"]["cell_error"],
                         read["arms"]["ceiling"]["cell_error"])
        self.assertEqual(document["threshold"], read["threshold"]["counts"])

    def test_the_source_read_is_the_clean_run_that_passed(self):
        source = aggregate()["source_read"]
        self.assertEqual(source["status"], "passed")
        self.assertEqual(source["exit_code"], 0)
        self.assertFalse(source["git_dirty"])
        self.assertEqual(source["head"], "cc11a62b100c18687b3fdaa934831055db84f7fb")

    def test_the_aggregate_is_current(self):
        result = subprocess.run([sys.executable, "scripts/exp040_aggregate.py", "--check"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class VerdictTests(unittest.TestCase):
    def test_the_verdict_is_saturation_and_the_margin_is_the_bars_remainder(self):
        decision = aggregate()["decision"]
        self.assertEqual(decision["verdict"], "readout-saturated")
        self.assertEqual(decision["baseline"], 0.847703)
        self.assertEqual(decision["bar"], 0.867703)
        self.assertEqual(decision["margin"], round(decision["bar"] - 0.862637, 6))
        self.assertEqual(decision["gap"], round(0.862637 - decision["baseline"], 6))

    def test_every_gate_passed(self):
        gates = aggregate()["decision"]["gates"]
        self.assertEqual(sorted(gates), ["bound", "identity", "population"])
        for name, entry in gates.items():
            self.assertTrue(entry["passed"], name)

    def test_the_bound_is_never_reported_as_a_gain(self):
        decision = aggregate()["decision"]
        text = json.dumps(decision) + aggregate()["answer"]
        self.assertIn("never", text)
        self.assertIn("oracle_bound_is_never_a_claim", decision)
        self.assertNotIn("improv", aggregate()["answer"].lower())

    def test_the_card_prediction_held(self):
        outcome = aggregate()["card_outcome"]
        self.assertTrue(outcome["prediction_held"])
        self.assertIsNone(outcome["contradiction"])
        self.assertEqual(outcome["measured_verdict"], outcome["predicted_verdict"])
        low, high = outcome["predicted_range"]
        self.assertLessEqual(low, outcome["measured_bound"])
        self.assertLessEqual(outcome["measured_bound"], high)


class MechanismTests(unittest.TestCase):
    def test_the_confidence_buckets_cover_every_cell_and_error(self):
        rows = aggregate()["confidence"]
        self.assertEqual(sum(row["cells"] for row in rows), 3000)
        self.assertEqual(sum(row["errors"] for row in rows), 189)
        for row in rows:
            self.assertAlmostEqual(row["error_rate"], row["errors"] / row["cells"], places=6)

    def test_the_errors_are_bunched_at_the_decision_point(self):
        rows = aggregate()["confidence"]
        inner = [row for row in rows if (row["high"] or 99) <= 1.0]
        outer = [row for row in rows if (row["low"] or 0) >= 2.0]
        self.assertGreater(sum(row["errors"] for row in inner), 100)
        self.assertLess(outer[0]["error_rate"], 0.03)

    def test_the_exact_board_is_not_claimed_as_delivered(self):
        document = aggregate()
        self.assertEqual(document["arms"]["ceiling"]["exact_boards"], 1)
        self.assertLess(document["exact_board_probability_at_ceiling"], 1e-4)
        self.assertTrue(any("dev-6914-v2" in text for text in document["limitations"]))

    def test_the_global_bound_can_destroy_a_board(self):
        boards = {board["case"]: board for board in aggregate()["boards"]}
        self.assertLess(boards["dev-6912-v1"]["ceiling_f1"],
                        boards["dev-6912-v1"]["identity_f1"] - 0.5)


class NextObjectTests(unittest.TestCase):
    def test_the_next_object_is_priced_at_the_measured_fit(self):
        price = aggregate()["next_hypothesis"]["price"]
        self.assertEqual(price["fit_steps"], 1024)
        self.assertEqual(price["fit_seconds"], 2254.717)
        self.assertEqual(price["fit_receipt"], "runs/exp026-fit-job.json")
        self.assertEqual(price["population"].split(";")[0], "the training mix")

    def test_the_population_is_the_heldout_set_and_nothing_was_fitted(self):
        populations = aggregate()["populations"]
        self.assertEqual(populations["heldout"], 15)
        self.assertEqual(populations["fit"], 0)
        self.assertEqual(len(populations["heldout_clients"]), 3)
        self.assertEqual(aggregate()["head"]["fit"].split(";")[-1].strip(),
                         "nothing fitted here")


if __name__ == "__main__":
    unittest.main()
