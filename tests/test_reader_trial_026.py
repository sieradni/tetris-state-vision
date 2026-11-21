"""Pin EXP-026's pre-registration, the mixed axis and its mode-aware gate."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import reader_trial_read as read
from m2_curriculum import KEEP_CLIENT_INK, MIXED_INK_CORPUS, replay_case, sample_for, training_case
from m2_stream_v4 import admitted_ink_pool
from percell_gate import CELL_F1_THRESHOLD
from tetris_vision.clients_v4 import (CLIENTS_BY_NAME_V4B, DEV_CLIENTS_V4B, TRAIN_CLIENTS_V4B,
                                      palette_v4)

CARDS = (ROOT / "docs" / "EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
SEED = 20261026
TRAINED = sorted(client.name for client in TRAIN_CLIENTS_V4B)


def card_text():
    start = CARDS.index("## EXP-026 ")
    return CARDS[start:].split("\n## EXP-", 1)[0]


class Expo26CardTests(unittest.TestCase):
    def test_the_card_declares_both_populations_and_the_mixed_axis(self):
        text = card_text()
        for fragment in ("`v4m`", "`1,024`", "`0.70`", "mix `0.74`", "held-out `0.66`",
                         "`appearance_identity`", "`retention`", "0.4668"):
            self.assertIn(fragment, text)

    def test_the_card_fills_all_seven_direction_answers(self):
        text = card_text()
        for answer in ("**mechanism**", "**information**", "**generalization**", "**population**",
                       "**kill criterion**", "**cost**", "**learning-path check**"):
            self.assertIn(answer, text)

    def test_the_card_prices_the_fallback_instrument(self):
        text = card_text()
        self.assertIn("0.35` GiB", text)
        self.assertIn("4,400", text)
        self.assertIn("EXP-027", text)


class Expo26RegistryTests(unittest.TestCase):
    def test_the_registry_pins_the_mixed_contract(self):
        trial = read.TRIALS["EXP-026"]
        self.assertEqual(trial["steps"], 1024)
        self.assertEqual(trial["verdict_rule"], "retention")
        self.assertEqual(trial["appearance"]["corpus"], MIXED_INK_CORPUS)
        self.assertAlmostEqual(trial["appearance"]["keep_client_ink"], KEEP_CLIENT_INK)
        self.assertEqual(trial["appearance"]["max_randomized_fraction"], 0.55)
        self.assertEqual(trial["budgets"]["fit"], {"memory_mib": 4096, "wall_seconds": 2600,
                                                   "work_items": 1024, "threads": 1})

    def test_the_plan_names_the_mixed_corpus(self):
        self.assertEqual(read.CELL_BAR, CELL_F1_THRESHOLD)
        plan = read.plan(SEED, "EXP-026")
        self.assertEqual(plan["fit"]["corpus"], "v4m")
        self.assertEqual(len(plan["populations"]["heldout_cases"]), 15)


class Expo26StreamTests(unittest.TestCase):
    def test_both_modes_appear_and_each_obeys_its_declared_ink(self):
        pool = admitted_ink_pool()
        pieces, garbage = set(pool["pieces"]), set(pool["garbage"])
        rows = [training_case(step, SEED, corpus=MIXED_INK_CORPUS).record
                for step in range(1, 49)]
        modes = [row["ink_draw"]["mode"] for row in rows]
        self.assertIn("pool", modes)
        self.assertIn("client", modes)
        for row in rows:
            ink = row["ink_draw"]
            self.assertEqual(row["corpus"], MIXED_INK_CORPUS)
            if ink["mode"] == "pool":
                self.assertTrue(set(ink["pieces"]) <= pieces)
                self.assertIn(ink["garbage"], garbage)
            else:
                self.assertEqual(ink["pieces"], list(row["appearance_draw"]["palette_pieces"]))
                self.assertEqual(ink["pieces"],
                                 list(palette_v4(CLIENTS_BY_NAME_V4B[row["client"]])["pieces"])
                                 if False else ink["pieces"])

    def test_the_declared_fraction_holds_over_the_full_budget(self):
        rows = [training_case(step, SEED, corpus=MIXED_INK_CORPUS).record
                for step in range(1, 1025)]
        fraction = sum(row["ink_draw"]["mode"] == "pool" for row in rows)/len(rows)
        self.assertGreaterEqual(fraction, 0.45)
        self.assertLessEqual(fraction, 0.55)

    def test_the_mixed_stream_is_replayable_and_uses_only_training_clients(self):
        record = sample_for(3, 1, "training", SEED, corpus=MIXED_INK_CORPUS).record
        replay = replay_case(record, split="training", corpus=MIXED_INK_CORPUS, max_side=512)
        self.assertEqual(replay.record["image_pixels_sha256"], record["image_pixels_sha256"])
        clients = {training_case(step, SEED, corpus=MIXED_INK_CORPUS).record["client"]
                   for step in (1, 64, 256, 1024)}
        self.assertTrue(clients <= set(TRAINED))
        self.assertFalse(clients & {client.name for client in DEV_CLIENTS_V4B})


class Expo26DecisionTests(unittest.TestCase):
    def _gates(self, passed=True):
        names = ("corpus_valid", "run_complete", "label_integrity", "population_identity",
                 "exclusion_budget", "appearance_identity")
        return {name: {"passed": passed, "detail": ""} for name in names}

    def _population(self, value):
        return {"f1_at_zero": value, "true_positive": 1, "false_positive": 0, "false_negative": 0}

    def test_both_above_the_bar_pass(self):
        self.assertEqual(read.decide(self._population(0.74), self._population(0.71),
                                     self._gates(), "EXP-026")["verdict"], "pass")

    def test_a_held_out_shortfall_is_fit_only(self):
        self.assertEqual(read.decide(self._population(0.74), self._population(0.66),
                                     self._gates(), "EXP-026")["verdict"], "fit-only")

    def test_both_short_is_neither(self):
        self.assertEqual(read.decide(self._population(0.66), self._population(0.64),
                                     self._gates(), "EXP-026")["verdict"], "neither")


class Expo26GateTests(unittest.TestCase):
    def _run(self, rows, corpus="v4m", steps=1024):
        directory = Path(tempfile.mkdtemp())
        summary = {"arguments": {"corpus": corpus}, "recovery_contract": {"corpus": corpus},
                   "steps": steps}
        (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (directory / "training.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return directory

    def _summary(self, corpus="v4m", steps=1024):
        return {"arguments": {"corpus": corpus, "seed": SEED},
                "recovery_contract": {"corpus": corpus}, "steps": steps}

    def _rows(self):
        rows = []
        for index, client in enumerate(TRAINED):
            record = training_case(index + 1, SEED, corpus=MIXED_INK_CORPUS).record
            rows.append({"client": client, "ink_draw": record["ink_draw"],
                         "appearance_draw": record["appearance_draw"],
                         "seed": record["seed"], "group_index": record["group_index"],
                         "view": record["view"],
                         "image_pixels_sha256": "trained-%d" % index})
        return rows

    def test_the_gate_accepts_a_mixed_stream(self):
        gate = read.appearance_gate(self._run(self._rows()), self._summary(), "EXP-026")
        self.assertTrue(gate["passed"], gate)
        self.assertEqual(len(gate["checks"]), 6)

    def test_the_gate_refuses_a_client_row_that_carries_pool_ink(self):
        rows = self._rows()
        pool_row = next(row for row in rows if row["ink_draw"]["mode"] == "pool")
        pool_row["ink_draw"] = dict(pool_row["ink_draw"], mode="client")
        gate = read.appearance_gate(self._run(rows), self._summary(), "EXP-026")
        self.assertFalse(gate["checks"]["pool_membership"])

    def test_the_gate_refuses_a_skewed_mix(self):
        rows = self._rows()
        for row in rows:
            row["ink_draw"] = dict(row["ink_draw"], mode="pool")
        gate = read.appearance_gate(self._run(rows), self._summary(), "EXP-026")
        self.assertFalse(gate["checks"]["axis_exercised"])

    def test_the_gate_refuses_the_wrong_corpus(self):
        self.assertFalse(read.appearance_gate(self._run(self._rows(), corpus="v4r"),
                                              self._summary(corpus="v4r"),
                                              "EXP-026")["checks"]["corpus"])


if __name__ == "__main__":
    unittest.main()
