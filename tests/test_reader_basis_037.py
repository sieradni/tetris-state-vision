"""EXP-037's decomposition is executable before its receipt exists."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"


def card():
    text = CARDS.read_text(encoding="utf-8")
    head = "## EXP-037 "
    assert head in text, "EXP-037 card is missing"
    start = text.index(head)
    following = re.search(r"\n## EXP-", text[start+len(head):])
    return text[start:start+len(head)+(following.start() if following else len(text))]


def declared():
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_trial_read
    return reader_trial_read.TRIALS["EXP-037"]


def instrument():
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]
    import reader_basis_read
    return reader_basis_read


class CardTests(unittest.TestCase):
    def test_the_card_fills_every_required_section(self):
        text = card()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)

    def test_the_kill_is_numeric_and_names_both_floors(self):
        kill = re.search(r"- Kill:(.*\n(?:  .*\n)*)", card()).group(1)
        self.assertIn("0.50", kill)
        self.assertIn("1.0", kill)
        self.assertIn("basis-shared", kill)
        self.assertIn("basis-per-board", kill)

    def test_the_card_names_the_committed_teacher_table(self):
        self.assertIn("docs/evidence/teacher-mix-v4.json", card())
        self.assertIn("pre-registered before any EXP-037 receipt exists", card())


class RegistryTests(unittest.TestCase):
    def test_the_registry_carries_the_cards_numbers(self):
        block = declared()["decomposition"]
        self.assertEqual(block["baseline_f1"], 0.847703)
        self.assertEqual(block["share_floor"], 0.50)
        self.assertEqual(block["offset_floor_cells"], 1.0)
        self.assertEqual(block["condition"], "stage")
        self.assertEqual(block["teacher_mix_table"], "docs/evidence/teacher-mix-v4.json")
        self.assertEqual(block["source_weights_sha256"][:8], "a9fcba2c")


class DecompositionTests(unittest.TestCase):
    def test_a_shared_offset_is_fully_between_clients(self):
        rows = [{"client": "a", "offset": [1.0, 0.0]}, {"client": "a", "offset": [1.0, 0.0]},
                {"client": "b", "offset": [-2.0, 0.0]}, {"client": "b", "offset": [-2.0, 0.0]}]
        result = instrument().decompose(rows)
        self.assertEqual(result["between_client_share"], 1.0)
        self.assertEqual(result["max_client_offset_cells"], 2.0)

    def test_a_per_board_error_has_no_between_client_share(self):
        rows = [{"client": "a", "offset": [1.0, 0.0]}, {"client": "a", "offset": [-1.0, 0.0]},
                {"client": "b", "offset": [0.0, 1.0]}, {"client": "b", "offset": [0.0, -1.0]}]
        result = instrument().decompose(rows)
        self.assertEqual(result["between_client_share"], 0.0)

    def test_the_decider_needs_both_floors(self):
        decide = instrument().decide
        self.assertEqual(decide({"between_client_share": 0.9,
                                 "max_client_offset_cells": 0.5})["verdict"], "basis-per-board")
        self.assertEqual(decide({"between_client_share": 0.3,
                                 "max_client_offset_cells": 2.0})["verdict"], "basis-per-board")
        self.assertEqual(decide({"between_client_share": 0.9,
                                 "max_client_offset_cells": 2.0})["verdict"], "basis-shared")

    def test_the_decision_records_the_declared_floors(self):
        decision = instrument().decide({"between_client_share": 0.1,
                                        "max_client_offset_cells": 0.1})
        self.assertEqual(decision["share_floor"], 0.50)
        self.assertEqual(decision["offset_floor_cells"], 1.0)


class AggregateTests(unittest.TestCase):
    """The committed aggregate is the receipt, dict by dict."""

    def setUp(self):
        self.body = json.loads((ROOT/"docs/evidence/exp037-basis/result.json").read_text(
            encoding="utf-8"))
        self.read = json.loads((ROOT/"runs/exp037-read-r3.json").read_text(encoding="utf-8"))
        self.job = json.loads((ROOT/"runs/exp037-read-r3-job.json").read_text(encoding="utf-8"))

    def test_the_decision_and_decomposition_match_the_read(self):
        self.assertEqual(self.body["decision"], self.read["decision"])
        self.assertEqual(self.body["decomposition"], self.read["decomposition"])
        self.assertEqual(self.body["boards"], self.read["boards"])

    def test_the_verdict_is_the_measured_negative(self):
        decision = self.body["decision"]
        self.assertEqual(decision["verdict"], "basis-per-board")
        self.assertEqual(decision["share"], 0.386758)
        self.assertEqual(decision["max_client_offset_cells"], 3.846658)
        self.assertEqual(decision["share_floor"], 0.5)
        self.assertEqual(decision["offset_floor_cells"], 1.0)

    def test_the_identity_cell_is_the_standing_read(self):
        self.assertEqual(self.body["f1_at_zero"], 0.847703)

    def test_the_receipt_block_matches_the_job_json(self):
        block = self.body["receipts"]["read"]
        for field in ("status", "exit_code", "git_head", "git_dirty"):
            self.assertEqual(block[field], self.job[field], field)
        self.assertFalse(block["git_dirty"])
        self.assertEqual(block["status"], "passed")

    def test_the_per_client_shape_supports_the_verdict(self):
        clients = self.body["decomposition"]["clients"]
        self.assertEqual(set(clients), {"console_tv_v4", "mobile_dark_v4", "mobile_light_v4"})
        self.assertEqual(clients["mobile_light_v4"]["mean_offset_cells"], 3.846658)
        self.assertEqual(clients["mobile_light_v4"]["within_spread_cells"], 4.803253)
        within = sum(c["cases"]*c["within_spread_cells"]**2 for c in clients.values())
        total = self.body["decomposition"]["total_squared_cells"]
        self.assertAlmostEqual(within/total, 1-0.386758, places=5)


if __name__ == "__main__":
    unittest.main()
