"""Pin EXP-023's pre-registration, its adaptation contract and its decision rule."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import reader_trial_read as read
from m2_curriculum import (ADAPT_CORPUS, ADAPT_GROUP_OFFSET, sample_for,
                           training_case)
from percell_gate import CELL_F1_THRESHOLD
from tetris_vision.holdout_v4 import split_groups

CARDS = (ROOT / "docs" / "EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
SEED = 20261026
SOURCE = ("b1233bca1476aa431666d48d3888286d23213f56fab54548d30a87d6412ccd34")
CLIENTS = ("console_tv_v4", "mobile_dark_v4", "mobile_light_v4")


def card_text():
    start = CARDS.index("## EXP-023 ")
    rest = CARDS[start:]
    return rest.split("\n## EXP-", 1)[0]


class Expo23CardTests(unittest.TestCase):
    def test_the_card_is_pre_registered_with_the_arm_and_the_upper_bound(self):
        text = card_text()
        for fragment in ("upper bound", "adaptation", "`256`", "`0.70`", "`v4a`", "`64`",
                         "adaptation_identity", "EXP-023E"):
            self.assertIn(fragment, text)

    def test_the_card_states_the_expected_outcome_before_the_run(self):
        text = card_text()
        self.assertIn("Expected outcome", text)
        self.assertIn("adaptable", text)
        self.assertIn("not-adaptable", text)
        self.assertIn("0.086448", text)

    def test_the_card_declares_the_non_comparability_of_an_upper_bound(self):
        text = card_text()
        self.assertIn("not comparable", text)
        self.assertIn("0.637138", text)


class Expo23RegistryTests(unittest.TestCase):
    def test_the_registry_pins_the_declared_numbers(self):
        trial = read.TRIALS["EXP-023"]
        self.assertEqual(trial["steps"], 256)
        self.assertEqual(trial["verdict_rule"], "adaptation")
        self.assertEqual(trial["adaptation"]["corpus"], ADAPT_CORPUS)
        self.assertEqual(trial["adaptation"]["group_offset"], ADAPT_GROUP_OFFSET)
        self.assertEqual(trial["adaptation"]["source_run"], "runs/exp022-fit-4")
        self.assertEqual(trial["adaptation"]["source_weights_sha256"], SOURCE)
        self.assertEqual(trial["budgets"]["fit"], {"memory_mib": 4096, "wall_seconds": 1600,
                                                   "work_items": 256, "threads": 1})
        self.assertEqual(trial["budgets"]["read"]["work_items"], 66)

    def test_the_extension_is_declared_before_either_run_exists(self):
        trial = read.TRIALS["EXP-023E"]
        self.assertEqual(trial["steps"], 256)
        self.assertEqual(trial["adaptation"]["primary_of"], "EXP-023")
        self.assertEqual(trial["adaptation"]["source_run"], "runs/exp023-fit")
        self.assertIsNone(trial["adaptation"]["source_weights_sha256"])

    def test_the_bar_is_imported_from_the_repository_gate(self):
        self.assertEqual(read.CELL_BAR, CELL_F1_THRESHOLD)
        self.assertEqual(read.RETENTION_FLOOR, 0.60)
        plan = read.plan(SEED, "EXP-023")
        self.assertEqual(plan["verdict_rule"], "adaptation")
        self.assertEqual(plan["fit"]["corpus"], "v4a")
        self.assertEqual(len(plan["populations"]["heldout_cases"]), 15)


class Expo23StreamTests(unittest.TestCase):
    def test_the_training_stream_draws_the_offset_development_block(self):
        dev_start = split_groups("development")[0]
        case = training_case(1, SEED, corpus=ADAPT_CORPUS)
        record = case.record
        self.assertEqual(record["split"], "development")
        self.assertEqual(record["group_index"], dev_start + ADAPT_GROUP_OFFSET)
        self.assertEqual(record["corpus"], ADAPT_CORPUS)
        self.assertEqual(record["adaptation"], {"source_split": "development",
                                                "group_offset": ADAPT_GROUP_OFFSET})
        self.assertIn(record["client"], CLIENTS)
        self.assertGreaterEqual(record["appearance"]["effective_cell"], 10)

    def test_the_probe_and_the_read_keep_the_unshifted_development_groups(self):
        probe = sample_for(0, 0, "development", SEED, corpus=ADAPT_CORPUS)
        self.assertEqual(probe.record["group_index"], split_groups("development")[0])
        self.assertEqual(probe.record["adaptation"]["group_offset"], 0)
        heldout_groups = {row["group_index"] for row in read.heldout_population(trial="EXP-023")}
        trained_groups = {training_case(step, SEED, corpus=ADAPT_CORPUS).record["group_index"]
                          for step in (1, 2, 3)}
        self.assertFalse(heldout_groups & trained_groups)

    def test_no_scored_board_is_in_the_adaptation_stream(self):
        heldout = read.heldout_population(trial="EXP-023")
        read_hashes = {sample_for(row["group_index"] - split_groups("development")[0],
                                  row["view"], "development", SEED,
                                  corpus=ADAPT_CORPUS).record["image_pixels_sha256"]
                       for row in heldout}
        trained = {training_case(step, SEED, corpus=ADAPT_CORPUS).record["image_pixels_sha256"]
                   for step in (1, 64, 128, 192, 256)}
        self.assertFalse(read_hashes & trained)


class Expo23DecisionTests(unittest.TestCase):
    def _gates(self, passed=True):
        names = ("corpus_valid", "run_complete", "label_integrity", "population_identity",
                 "exclusion_budget", "adaptation_identity")
        return {name: {"passed": passed, "detail": ""} for name in names}

    def _population(self, value):
        return {"f1_at_zero": value, "true_positive": 1, "false_positive": 0, "false_negative": 0}

    def test_a_reader_above_the_bar_is_adaptable_and_reports_retention(self):
        decision = read.decide(self._population(0.777), self._population(0.72),
                               self._gates(), "EXP-023")
        self.assertEqual(decision["verdict"], "adaptable")
        self.assertEqual(decision["retention"]["value"], 0.777)
        self.assertTrue(decision["retention"]["pass"])
        self.assertIn("appearance transfer", decision["rule"])

    def test_a_reader_below_the_bar_is_not_adaptable(self):
        decision = read.decide(self._population(0.55), self._population(0.68),
                               self._gates(), "EXP-023")
        self.assertEqual(decision["verdict"], "not-adaptable")
        self.assertFalse(decision["retention"]["pass"])
        self.assertIn("capacity or objective", decision["rule"])

    def test_a_failed_gate_refuses_the_adaptation_verdict(self):
        decision = read.decide(self._population(0.70), self._population(0.72),
                               self._gates(passed=False), "EXP-023")
        self.assertEqual(decision["verdict"], "refused")

    def test_the_transfer_rule_is_unchanged_for_the_earlier_trials(self):
        decision = read.decide(self._population(0.777), self._population(0.637),
                               self._gates(), "EXP-022")
        self.assertEqual(decision["verdict"], "no-transfer")


class Expo23GateTests(unittest.TestCase):
    def _run(self, ledger_rows, summary=None):
        directory = Path(tempfile.mkdtemp())
        base = {"arguments": {"corpus": "v4a"}, "recovery_contract": {"corpus": "v4a"},
                "initial_weights_from": {"run": "C:/x/runs/exp022-fit-4",
                                         "weights_sha256": SOURCE}, "steps": 256}
        base.update(summary or {})
        (directory / "summary.json").write_text(json.dumps(base), encoding="utf-8")
        (directory / "training.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in ledger_rows), encoding="utf-8")
        return directory

    def _rows(self, extra=None):
        rows = [{"client": client, "image_pixels_sha256": "trained-%d" % index}
                for index, client in enumerate(CLIENTS)]
        return rows + (extra or [])

    def test_the_gate_accepts_an_untrained_read_population(self):
        gate = read.adaptation_gate(self._run(self._rows()), {"arguments": {"corpus": "v4a"},
                                                               "recovery_contract": {"corpus": "v4a"},
                                                               "initial_weights_from": {
                                                                   "run": "C:/x/runs/exp022-fit-4",
                                                                   "weights_sha256": SOURCE},
                                                               "steps": 256},
                                    "EXP-023", [{"pixels_sha256": "read-board"}])
        self.assertTrue(gate["passed"], gate)

    def test_the_gate_refuses_a_read_board_that_was_trained_on(self):
        gate = read.adaptation_gate(self._run(self._rows([{"client": CLIENTS[0],
                                                            "image_pixels_sha256": "read-board"}])),
                                    {"arguments": {"corpus": "v4a"},
                                     "recovery_contract": {"corpus": "v4a"},
                                     "initial_weights_from": {
                                         "run": "C:/x/runs/exp022-fit-4",
                                         "weights_sha256": SOURCE},
                                     "steps": 256},
                                    "EXP-023", [{"pixels_sha256": "read-board"}])
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["read_boards_unseen"])


if __name__ == "__main__":
    unittest.main()
