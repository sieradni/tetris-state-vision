"""Pin EXP-027's pre-registration, its paired ink intervention and the 0.02 decision rule."""
import copy
import io
import contextlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import m2_stream_v4 as stream  # noqa: E402
import reader_paired_read as paired  # noqa: E402
import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
SEED = 20261026
DECLARED = read.TRIALS["EXP-027"]["paired"]
IDENT = {"weights_sha256": DECLARED["source_weights_sha256"]}
SOURCE = {"heldout_f1": 0.656766, "weights_sha256": DECLARED["source_weights_sha256"]}
OWN = {"f1_at_zero": 0.656766}


def card_text():
    start = CARDS.index("## EXP-027 ")
    return CARDS[start:].split("\n## EXP-", 1)[0]


class CardTests(unittest.TestCase):
    def test_the_card_declares_the_paired_design_and_its_rule(self):
        text = card_text()
        for fragment in ("`0.02`", "`appearance-information`", "`appearance-information-refuted`",
                         "`paired_identity`", "`15`", "`1,800`", "`<= 0.02` GiB", "a9fcba2c",
                         "access_hc_v4", "stream_dark_v4"):
            self.assertIn(fragment, text)

    def test_the_card_fills_all_seven_direction_answers(self):
        text = card_text()
        for answer in ("**mechanism**", "**information**", "**generalization**",
                       "**population**", "**kill criterion**", "**cost**",
                       "**learning-path check**"):
            self.assertIn(answer, text)

    def test_the_card_carries_the_workflow_fields(self):
        text = card_text()
        for field in ("Population:", "Admission:", "Kill:", "Cost:", "Disk:"):
            self.assertIn(field, text)

    def test_the_card_states_a_numeric_kill_and_the_declared_expectation(self):
        text = card_text()
        self.assertIn("Kill: **numeric**", text)
        self.assertIn("`0.035`", text)


class RegistryTests(unittest.TestCase):
    def test_the_registry_pins_the_frozen_source_and_budgets(self):
        trial = read.TRIALS["EXP-027"]
        self.assertEqual(trial["steps"], 1024)
        self.assertEqual(trial["verdict_rule"], "paired")
        self.assertEqual(trial["paired"]["jump_floor"], 0.02)
        self.assertEqual(trial["paired"]["source_weights_sha256"],
                         "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450")
        self.assertEqual(trial["budgets"]["profile"]["work_items"], 3)
        self.assertEqual(trial["budgets"]["read"]["work_items"], 45)
        self.assertEqual(trial["budgets"]["read"]["wall_seconds"], 1200)

    def test_the_read_only_trial_declares_no_training_stop(self):
        trial = read.TRIALS["EXP-027"]
        self.assertNotIn("fit", trial["budgets"])
        self.assertEqual(set(trial["budgets"]), {"profile", "read"})
        self.assertEqual(trial["budgets"]["read"]["work_items"], 45)

    def test_the_plan_scores_exp026s_exact_heldout_boards(self):
        contract = paired.plan(SEED)
        exp026 = read.TRIALS["EXP-026"]
        self.assertEqual(contract["pairs"], 15)
        self.assertEqual(contract["conditions"], ["own", "training_palette", "unseen_palette"])
        self.assertEqual(contract["heldout_clients"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])
        self.assertEqual(contract["populations"]["heldout_cases"],
                         read.plan(SEED, "EXP-026")["populations"]["heldout_cases"])
        self.assertEqual(read.plan(SEED, "EXP-026")["populations"]["heldout_cases"],
                         read.plan(SEED, "EXP-027")["populations"]["heldout_cases"])
        self.assertEqual(exp026["cell_floor_px"], read.TRIALS["EXP-027"]["cell_floor_px"])

    def test_the_plan_mode_runs_without_torch_being_loaded(self):
        before = "torch" in sys.modules
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(paired.main(["--plan"]), 0)
        if not before:
            self.assertNotIn("torch", sys.modules)

    def test_the_declared_palettes_are_alias_free_and_distinct(self):
        from tetris_vision.clients_v4 import CLIENTS_BY_NAME_V4B, ink_aliases_v4
        declared = paired.palettes()
        for block in declared.values():
            client = CLIENTS_BY_NAME_V4B[block["source"]]
            self.assertEqual(ink_aliases_v4(client), ())
            self.assertEqual(len(set(block["pieces"])), 7)
        self.assertNotEqual(declared["training_palette"]["sha256"],
                            declared["unseen_palette"]["sha256"])
        self.assertEqual(declared["training_palette"]["sha256"],
                         "53dac41084c9a0433a8cb3c6f3dbb96d21e9f33a0ddd124022e255697b228a40")
        self.assertEqual(declared["unseen_palette"]["sha256"],
                         "6ceeaaa43218b86bc0d23a659c8a21fc3ada3eefc09873fbfae84a6b749ae366")


class PairRenderTests(unittest.TestCase):
    def setUp(self):
        rows = list(read.heldout_population(trial="EXP-027"))
        self.entry = paired.build_entries(rows[:1], SEED)[0]

    def test_the_pair_is_one_board_with_three_inks(self):
        facts = paired.pair_facts(self.entry, paired.palettes())
        self.assertTrue(facts["geometry"])
        self.assertTrue(facts["appearance"])
        self.assertTrue(facts["palette_exact"])
        self.assertTrue(facts["pixels_differ"])
        records = {name: self.entry["cases"][name].record for name in paired.CONDITIONS}
        self.assertEqual(records["own"]["ink_override"], None)
        self.assertEqual(records["training_palette"]["ink_override"]["source"], "access_hc_v4")
        self.assertEqual(records["unseen_palette"]["ink_override"]["source"], "stream_dark_v4")
        self.assertEqual(len({record["state_sha256"] for record in records.values()}), 1)

    def test_the_own_ink_render_is_reproducible(self):
        row = self.entry["row"]
        first = paired.case_for(row, SEED).record
        second = paired.case_for(row, SEED).record
        self.assertEqual(first["image_pixels_sha256"], second["image_pixels_sha256"])
        self.assertEqual(first["state_sha256"], second["state_sha256"])

    def test_the_override_is_refused_outside_the_declared_contract(self):
        row = self.entry["row"]
        block = paired.palettes()["training_palette"]
        override = {"source": block["source"], "pieces": block["pieces"],
                    "garbage": block["garbage"]}
        with self.assertRaises(ValueError):
            stream.sample_case_v4(0, 0, "training", SEED, space="v4", ink_override=override)
        with self.assertRaises(ValueError):
            stream.sample_case_v4(0, 0, "training", SEED, space="v4b",
                                  ink_pool=stream.admitted_ink_pool(), ink_override=override)
        with self.assertRaises(ValueError):
            stream.sample_case_v4(row["group_index"], row["view"], row["split"], SEED,
                                  space="v4b", ink_override={"source": "x"})
        with self.assertRaises(ValueError):
            stream.sample_case_v4(row["group_index"], row["view"], row["split"], SEED,
                                  space="v4b",
                                  ink_override={"source": "x", "pieces": block["pieces"][:6],
                                                "garbage": block["garbage"]})
        with self.assertRaises(ValueError):
            stream.sample_case_v4(row["group_index"], row["view"], row["split"], SEED,
                                  space="v4b",
                                  ink_override={"source": "x", "pieces": ["red"]*7,
                                                "garbage": block["garbage"]})
        with self.assertRaises(ValueError):
            stream.sample_case_v4(row["group_index"], row["view"], row["split"], SEED,
                                  space="v4b",
                                  ink_override={"source": "", "pieces": block["pieces"],
                                                "garbage": block["garbage"]})


class _Case:
    def __init__(self, record):
        self.record = record


def _entry(index):
    declared = paired.palettes()

    def record(condition, block):
        override = None if block is None else {"source": block["source"],
                                               "pieces": list(block["pieces"]),
                                               "garbage": block["garbage"]}
        return {"state_sha256": f"state-{index}", "world": {"locked": []},
                "layout": {"canvas": [448, 465]}, "capture_side": 448,
                "image_size": [448, 465],
                "appearance_draw": {"gamma": 1.0, "capture": 448,
                                    "palette_pieces": (list(block["pieces"]) if block
                                                       else ["#123456"]*7),
                                    "palette_garbage": (block["garbage"] if block
                                                        else "#654321")},
                "ink_override": override,
                "image_pixels_sha256": f"{condition}-{index}"}

    cases = {"own": _Case(record("own", None)),
             "training_palette": _Case(record("training_palette",
                                              declared["training_palette"])),
             "unseen_palette": _Case(record("unseen_palette", declared["unseen_palette"]))}
    boards = {condition: {"labels": [True, False], "known_cells": 2,
                          "pixels_sha256": cases[condition].record["image_pixels_sha256"]}
              for condition in paired.CONDITIONS}
    return {"row": {"name": f"dev-{index}", "client": "mobile_dark_v4"},
            "cases": cases, "boards": boards}


class PopulationGateTests(unittest.TestCase):
    def test_the_declared_population_is_the_three_admitted_clients(self):
        from tetris_vision.clients_v4 import TRAIN_CLIENTS_V4B
        rows = list(read.heldout_population(trial="EXP-027"))
        population = read.read_population_rule("EXP-027")
        trained = {client.name for client in TRAIN_CLIENTS_V4B}
        gate = paired.population_gate(rows, population, trained)
        self.assertTrue(gate["passed"], gate)
        self.assertEqual(sorted({row["client"] for row in rows}),
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])

    def test_an_unadmitted_development_client_is_refused(self):
        from tetris_vision.clients_v4 import TRAIN_CLIENTS_V4B
        rows = list(read.heldout_population(trial="EXP-027"))
        population = read.read_population_rule("EXP-027")
        trained = {client.name for client in TRAIN_CLIENTS_V4B}
        rows.append({"split": "development", "group_index": 6912, "view": 0,
                     "client": "console_tiny_v4", "held_out": True, "name": "dev-x"})
        self.assertFalse(paired.population_gate(rows, population, trained)["passed"])

    def test_a_missing_declared_client_is_refused(self):
        from tetris_vision.clients_v4 import TRAIN_CLIENTS_V4B
        rows = [row for row in read.heldout_population(trial="EXP-027")
                if row["client"] != "console_tv_v4"]
        population = read.read_population_rule("EXP-027")
        trained = {client.name for client in TRAIN_CLIENTS_V4B}
        self.assertFalse(paired.population_gate(rows, population, trained)["passed"])


class GateTests(unittest.TestCase):
    def test_the_gate_accepts_a_complete_paired_read(self):
        entries = [_entry(index) for index in range(15)]
        gate = paired.paired_identity(entries, IDENT, SOURCE, OWN)
        self.assertTrue(gate["passed"], gate)
        self.assertEqual(set(gate["checks"]),
                         {"pairs", "geometry", "labels", "appearance", "palette_exact",
                          "pixels_differ", "distinct_boards", "checkpoint", "baseline"})

    def test_the_gate_refuses_a_moved_geometry(self):
        entries = [_entry(index) for index in range(15)]
        entries[3]["cases"]["training_palette"].record["state_sha256"] = "other"
        self.assertFalse(paired.paired_identity(entries, IDENT, SOURCE, OWN)["checks"]["geometry"])

    def test_the_gate_refuses_a_wrong_palette(self):
        entries = [_entry(index) for index in range(15)]
        entries[0]["cases"]["unseen_palette"].record["ink_override"]["pieces"][0] = "#000000"
        self.assertFalse(
            paired.paired_identity(entries, IDENT, SOURCE, OWN)["checks"]["palette_exact"])

    def test_the_gate_refuses_a_duplicate_pair_render(self):
        entries = [_entry(index) for index in range(15)]
        entries[2]["cases"]["unseen_palette"].record["image_pixels_sha256"] = "own-2"
        self.assertFalse(
            paired.paired_identity(entries, IDENT, SOURCE, OWN)["checks"]["pixels_differ"])

    def test_the_gate_refuses_a_repeated_board(self):
        entries = [_entry(index) for index in range(15)]
        entries[4]["cases"]["own"].record["image_pixels_sha256"] = "own-3"
        self.assertFalse(
            paired.paired_identity(entries, IDENT, SOURCE, OWN)["checks"]["distinct_boards"])

    def test_the_gate_refuses_a_baseline_that_does_not_reproduce(self):
        entries = [_entry(index) for index in range(15)]
        gate = paired.paired_identity(entries, IDENT, SOURCE, {"f1_at_zero": 0.5})
        self.assertFalse(gate["checks"]["baseline"])

    def test_the_gate_refuses_a_different_checkpoint(self):
        entries = [_entry(index) for index in range(15)]
        gate = paired.paired_identity(entries, {"weights_sha256": "nope"}, SOURCE, OWN)
        self.assertFalse(gate["checks"]["checkpoint"])


class DecisionTests(unittest.TestCase):
    def _gates(self, passed=True):
        return {"paired_identity": {"passed": passed}, "corpus_valid": {"passed": True}}

    def test_a_jump_at_the_floor_keeps_the_appearance_channel(self):
        decision = paired.decide_paired({"f1_at_zero": 0.656766},
                                        {"f1_at_zero": 0.676766},
                                        {"f1_at_zero": 0.65}, self._gates())
        self.assertEqual(decision["verdict"], "appearance-information")
        self.assertAlmostEqual(decision["delta"], 0.02)

    def test_a_smaller_jump_refutes_it(self):
        decision = paired.decide_paired({"f1_at_zero": 0.656766},
                                        {"f1_at_zero": 0.671766},
                                        {"f1_at_zero": 0.65}, self._gates())
        self.assertEqual(decision["verdict"], "appearance-information-refuted")
        self.assertAlmostEqual(decision["delta"], 0.015)

    def test_a_failed_gate_is_refused(self):
        decision = paired.decide_paired({"f1_at_zero": 0.656766},
                                        {"f1_at_zero": 0.75},
                                        {"f1_at_zero": 0.65}, self._gates(passed=False))
        self.assertEqual(decision["verdict"], "refused")

    def test_a_matching_unseen_palette_is_named_as_contrast(self):
        decision = paired.decide_paired({"f1_at_zero": 0.656766},
                                        {"f1_at_zero": 0.70},
                                        {"f1_at_zero": 0.70}, self._gates())
        self.assertIn("contrast", decision["diagnostic_rule"])


if __name__ == "__main__":
    unittest.main()
