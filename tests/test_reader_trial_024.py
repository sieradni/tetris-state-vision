"""Pin EXP-024's pre-registration, its appearance axis and its both-populations rule."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import reader_trial_read as read
from m2_curriculum import RANDOM_INK_CORPUS, replay_case, sample_for, training_case
from m2_stream_v4 import admitted_ink_pool
from percell_gate import CELL_F1_THRESHOLD
from tetris_vision.clients_v4 import (CLIENTS_BY_NAME_V4B, DEV_CLIENTS_V4B, TRAIN_CLIENTS_V4B,
                                      palette_v4)

CARDS = (ROOT / "docs" / "EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
SEED = 20261026
TRAINED = sorted(client.name for client in TRAIN_CLIENTS_V4B)


def card_text():
    start = CARDS.index("## EXP-024 ")
    return CARDS[start:].split("\n## EXP-", 1)[0]


class Expo24CardTests(unittest.TestCase):
    def test_the_card_is_pre_registered_with_the_axis_and_the_rule(self):
        text = card_text()
        for fragment in ("appearance-randomized", "transfer", "`v4r`", "`256`", "`0.70`",
                         "`appearance_identity`", "`retention`", "both hold", "0.35` GiB"):
            self.assertIn(fragment, text)

    def test_the_card_states_both_expected_populations_before_the_run(self):
        text = card_text()
        self.assertIn("Expected outcome", text)
        self.assertIn("held-out `0.71`", text)
        self.assertIn("mix `0.70`", text)
        self.assertIn("`fit-only`", text)
        self.assertIn("`transfer-only`", text)
        self.assertIn("`neither`", text)

    def test_the_card_fills_all_seven_direction_answers(self):
        text = card_text()
        for answer in ("**mechanism**", "**information**", "**generalization**", "**population**",
                       "**kill criterion**", "**cost**", "**learning-path check**"):
            self.assertIn(answer, text)

    def test_the_card_declares_its_own_step_budget_because_023_pins_1024(self):
        text = card_text()
        self.assertIn("Read-gate handling", text)
        self.assertIn("`1,024`", text)
        self.assertNotIn("status: complete` at `256", text)


class Expo24RegistryTests(unittest.TestCase):
    def test_the_registry_pins_the_declared_numbers(self):
        trial = read.TRIALS["EXP-024"]
        self.assertEqual(trial["steps"], 256)
        self.assertEqual(trial["verdict_rule"], "retention")
        self.assertEqual(trial["appearance"]["corpus"], RANDOM_INK_CORPUS)
        self.assertEqual(trial["appearance"]["piece_inks"], 7)
        self.assertEqual(trial["appearance"]["min_randomized_fraction"], 0.5)
        self.assertEqual(trial["budgets"]["fit"], {"memory_mib": 4096, "wall_seconds": 1600,
                                                   "work_items": 256, "threads": 1})
        self.assertEqual(trial["budgets"]["read"]["work_items"], 66)

    def test_the_plan_exposes_the_rule_and_the_axis(self):
        self.assertEqual(read.CELL_BAR, CELL_F1_THRESHOLD)
        plan = read.plan(SEED, "EXP-024")
        self.assertEqual(plan["verdict_rule"], "retention")
        self.assertEqual(plan["fit"]["corpus"], "v4r")
        self.assertEqual(plan["appearance"]["corpus"], "v4r")
        self.assertEqual(len(plan["populations"]["heldout_cases"]), 15)


class Expo24StreamTests(unittest.TestCase):
    def _ink(self, group, view):
        return sample_for(group, view, "training", SEED, corpus=RANDOM_INK_CORPUS).record

    def test_every_ink_comes_from_the_admitted_pool_and_differs_from_the_client(self):
        pool = admitted_ink_pool()
        pieces, garbage = set(pool["pieces"]), set(pool["garbage"])
        for group in range(6):
            record = self._ink(group, group % 3)
            ink = record["ink_draw"]
            self.assertEqual(record["corpus"], RANDOM_INK_CORPUS)
            self.assertEqual(record["split"], "training")
            self.assertEqual(ink["pool_sha256"], pool["sha256"])
            self.assertTrue(set(ink["pieces"]) <= pieces)
            self.assertIn(ink["garbage"], garbage)
            own = palette_v4(CLIENTS_BY_NAME_V4B[record["client"]])["pieces"]
            self.assertNotEqual(tuple(ink["pieces"]), tuple(own))

    def test_the_axis_is_seeded_and_replayable(self):
        first = self._ink(4, 2)
        again = self._ink(4, 2)
        self.assertEqual(first["ink_draw"], again["ink_draw"])
        self.assertEqual(first["image_pixels_sha256"], again["image_pixels_sha256"])
        self.assertNotEqual(self._ink(4, 1)["ink_draw"], first["ink_draw"])
        replay = replay_case(first, split="training", corpus=RANDOM_INK_CORPUS, max_side=512)
        self.assertEqual(replay.record["image_pixels_sha256"], first["image_pixels_sha256"])

    def test_the_stream_uses_only_training_clients(self):
        clients = {training_case(step, SEED, corpus=RANDOM_INK_CORPUS).record["client"]
                   for step in (1, 64, 128, 192, 256)}
        self.assertTrue(clients <= set(TRAINED))
        self.assertFalse(clients & {client.name for client in DEV_CLIENTS_V4B})

    def test_the_pool_adds_no_development_colour(self):
        training_pool = set()
        for client in TRAIN_CLIENTS_V4B:
            training_pool.update(palette_v4(client)["pieces"])
        development_only = set()
        for client in DEV_CLIENTS_V4B:
            development_only.update(palette_v4(client)["pieces"])
        self.assertEqual(development_only - training_pool, set())
        self.assertEqual(len(admitted_ink_pool()["pieces"]), len(training_pool))

    def test_v4b_keeps_the_client_palette(self):
        record = sample_for(0, 0, "development", SEED, corpus="v4b").record
        self.assertIsNone(record["ink_draw"])
        self.assertEqual(len(record["appearance_draw"]["palette_pieces"]), 7)
        self.assertEqual(record["appearance"]["palette"],
                         CLIENTS_BY_NAME_V4B[record["client"]].palette)


class Expo24DecisionTests(unittest.TestCase):
    def _gates(self, passed=True):
        names = ("corpus_valid", "run_complete", "label_integrity", "population_identity",
                 "exclusion_budget", "appearance_identity")
        return {name: {"passed": passed, "detail": ""} for name in names}

    def _population(self, value):
        return {"f1_at_zero": value, "true_positive": 1, "false_positive": 0, "false_negative": 0}

    def test_both_populations_above_the_bar_pass(self):
        decision = read.decide(self._population(0.71), self._population(0.72),
                               self._gates(), "EXP-024")
        self.assertEqual(decision["verdict"], "pass")
        self.assertEqual(decision["reasons"], [])

    def test_a_held_out_shortfall_with_a_held_mix_is_fit_only(self):
        decision = read.decide(self._population(0.72), self._population(0.66),
                               self._gates(), "EXP-024")
        self.assertEqual(decision["verdict"], "fit-only")

    def test_a_mix_shortfall_with_a_held_out_pass_is_transfer_only(self):
        decision = read.decide(self._population(0.64), self._population(0.73),
                               self._gates(), "EXP-024")
        self.assertEqual(decision["verdict"], "transfer-only")

    def test_both_below_the_bar_is_neither(self):
        decision = read.decide(self._population(0.61), self._population(0.66),
                               self._gates(), "EXP-024")
        self.assertEqual(decision["verdict"], "neither")

    def test_a_failed_gate_refuses_the_verdict(self):
        decision = read.decide(self._population(0.72), self._population(0.72),
                               self._gates(passed=False), "EXP-024")
        self.assertEqual(decision["verdict"], "refused")


class Expo24GateTests(unittest.TestCase):
    def _run(self, rows, corpus="v4r", steps=256):
        directory = Path(tempfile.mkdtemp())
        summary = {"arguments": {"corpus": corpus}, "recovery_contract": {"corpus": corpus},
                   "steps": steps}
        (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (directory / "training.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return directory

    def _rows(self):
        draws = [sample_for(group, 0, "training", SEED,
                            corpus=RANDOM_INK_CORPUS).record["ink_draw"] for group in (0, 5)]
        return [{"client": client, "ink_draw": draws[index % 2],
                 "image_pixels_sha256": "trained-%d" % index}
                for index, client in enumerate(TRAINED)]

    def _summary(self, corpus="v4r", steps=256):
        return {"arguments": {"corpus": corpus}, "recovery_contract": {"corpus": corpus},
                "steps": steps}

    def test_the_gate_accepts_a_randomized_training_stream(self):
        gate = read.appearance_gate(self._run(self._rows()), self._summary(), "EXP-024")
        self.assertTrue(gate["passed"], gate)
        self.assertEqual(len(gate["checks"]), 6)

    def test_the_gate_refuses_an_ink_outside_the_pool(self):
        rows = self._rows()
        rows[0]["ink_draw"] = dict(rows[0]["ink_draw"],
                                   pieces=["#000000"] + rows[0]["ink_draw"]["pieces"][1:])
        gate = read.appearance_gate(self._run(rows), self._summary(), "EXP-024")
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["pool_membership"])

    def test_the_gate_refuses_a_development_client(self):
        rows = self._rows()
        rows[0]["client"] = DEV_CLIENTS_V4B[0].name
        gate = read.appearance_gate(self._run(rows), self._summary(), "EXP-024")
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["trained_clients"])

    def test_the_gate_refuses_the_wrong_corpus_or_budget(self):
        self.assertFalse(read.appearance_gate(self._run(self._rows(), corpus="v4b"),
                                              self._summary(corpus="v4b"),
                                              "EXP-024")["checks"]["corpus"])
        self.assertFalse(read.appearance_gate(self._run(self._rows(), steps=1024),
                                              self._summary(steps=1024),
                                              "EXP-024")["checks"]["step_budget"])


if __name__ == "__main__":
    unittest.main()
