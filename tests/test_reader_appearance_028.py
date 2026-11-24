"""Pin EXP-028's pre-registration, its non-ink appearance substitution and the 0.02 rule."""
import io
import contextlib
import sys
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import m2_stream_v4 as stream  # noqa: E402
import reader_appearance_read as shown  # noqa: E402
import reader_trial_read as read  # noqa: E402

CARDS = (ROOT/"docs"/"EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
SEED = 20261026
DECLARED = read.TRIALS["EXP-028"]["appearance"]
IDENT = {"weights_sha256": DECLARED["source_weights_sha256"]}
SOURCE = {"heldout_f1": 0.656766, "weights_sha256": DECLARED["source_weights_sha256"]}
OWN = {"f1_at_zero": 0.656766}
FLOOR = DECLARED["jump_floor"]


def card_text():
    start = CARDS.index("## EXP-028 ")
    return CARDS[start:].split("\n## EXP-", 1)[0]


def live_catalogue():
    import source_snapshot
    root = ROOT.resolve()
    source = root/"src/tetris_vision"
    paths = {("tetris_vision/"+path.relative_to(source).as_posix()): path
             for path in source.rglob("*.py") if "__pycache__" not in path.parts}
    for name in source_snapshot.SCRIPTS:
        paths["scripts/"+name] = root/"scripts"/name
    for name in ("pyproject.toml", "uv.lock"):
        paths[name] = root/name
    return source_snapshot.catalogue_digest({key: source_snapshot.sha(path)
                                             for key, path in paths.items()})


class CardTests(unittest.TestCase):
    def test_the_card_declares_the_nonink_design_and_its_rule(self):
        text = card_text()
        for fragment in ("`0.02`", "`nonink-appearance-information`",
                         "`nonink-appearance-refuted`", "`appearance_identity`", "`15`",
                         "`1,800`", "`<= 0.02` GiB", "a9fcba2c", "access_hc_v4",
                         "stream_dark_v4", "non-ink"):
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
        self.assertIn("`0.010`", text)
        self.assertIn("-0.005`-`0.025", text)

    def test_the_card_records_the_deviation_from_the_priced_wording(self):
        text = card_text()
        self.assertIn("**Deviation, recorded.**", text)
        self.assertIn("keeps the eight piece/garbage inks", text)

    def test_the_card_pins_the_live_catalogue(self):
        # The card keeps the catalogue EXP-028 ran under; the live digest is recorded once, with its
        # reason, in docs/catalogue-allowances.json (V-265), so a future move still fails here.
        self.assertIn("2521938ae0fcb127b29c075774852ff5c1d67c87e7030be1199e9889fa2242aa", card_text())
        self.assertEqual(live_catalogue(), shown.instrument_catalogue())
        allowance = json.loads((ROOT/"docs"/"catalogue-allowances.json").read_text(encoding="utf-8"))
        self.assertEqual(live_catalogue(), allowance["live"], allowance["reason"])


class RegistryTests(unittest.TestCase):
    def test_the_registry_pins_the_frozen_source_and_budgets(self):
        trial = read.TRIALS["EXP-028"]
        self.assertEqual(trial["steps"], 1024)
        self.assertEqual(trial["verdict_rule"], "appearance")
        self.assertEqual(trial["appearance"]["jump_floor"], 0.02)
        self.assertEqual(trial["appearance"]["source_weights_sha256"],
                         "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450")
        self.assertEqual(trial["appearance"]["source_read"], "runs/exp026-read.json")
        self.assertEqual(trial["budgets"]["profile"]["work_items"], 3)
        self.assertEqual(trial["budgets"]["read"]["work_items"], 45)
        self.assertEqual(trial["budgets"]["read"]["wall_seconds"], 1200)

    def test_the_read_only_trial_declares_no_training_stop(self):
        trial = read.TRIALS["EXP-028"]
        self.assertNotIn("fit", trial["budgets"])
        self.assertEqual(set(trial["budgets"]), {"profile", "read"})

    def test_the_declared_appearances_are_the_pinned_client_fields(self):
        declared = shown.appearances()
        self.assertEqual(declared["training_appearance"]["source"], "access_hc_v4")
        self.assertEqual(declared["training_appearance"]["palette"], "colorblind")
        self.assertEqual(declared["training_appearance"]["background"], "solid")
        self.assertEqual(declared["training_appearance"]["effects"], [])
        self.assertEqual(declared["unseen_appearance"]["source"], "stream_dark_v4")
        self.assertEqual(declared["unseen_appearance"]["effects"], ["grain"])
        self.assertNotEqual(declared["training_appearance"]["sha256"],
                            declared["unseen_appearance"]["sha256"])
        for block in declared.values():
            self.assertEqual(set(block), {"source", *shown.APPEARANCE_KEYS, "sha256"})

    def test_the_plan_scores_exp026s_exact_heldout_boards(self):
        contract = shown.plan(SEED)
        self.assertEqual(contract["triples"], 15)
        self.assertEqual(contract["conditions"],
                         ["own", "training_appearance", "unseen_appearance"])
        self.assertEqual(contract["heldout_clients"],
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])
        self.assertEqual(contract["populations"]["heldout_cases"],
                         read.plan(SEED, "EXP-026")["populations"]["heldout_cases"])
        self.assertEqual(read.TRIALS["EXP-026"]["cell_floor_px"],
                         read.TRIALS["EXP-028"]["cell_floor_px"])

    def test_the_plan_mode_runs_without_torch_being_loaded(self):
        before = "torch" in sys.modules
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(shown.main(["--plan"]), 0)
        if not before:
            self.assertNotIn("torch", sys.modules)


class TripleRenderTests(unittest.TestCase):
    def setUp(self):
        rows = list(read.heldout_population(trial="EXP-028"))
        self.entry = shown.build_entries(rows[:1], SEED)[0]

    def test_the_triple_is_one_board_with_one_substituted_appearance(self):
        facts = shown.triple_facts(self.entry, shown.appearances())
        self.assertTrue(facts["geometry"])
        self.assertTrue(facts["ink_identical"])
        self.assertTrue(facts["appearance_substituted"])
        self.assertTrue(facts["appearance_differs"])
        self.assertTrue(facts["only_appearance"])
        self.assertTrue(facts["pixels_differ"])
        records = {name: self.entry["cases"][name].record for name in shown.CONDITIONS}
        self.assertEqual(records["own"]["appearance_override"], None)
        self.assertEqual(records["training_appearance"]["appearance_override"]["source"],
                         "access_hc_v4")
        self.assertEqual(records["unseen_appearance"]["appearance_override"]["source"],
                         "stream_dark_v4")
        self.assertEqual(len({record["state_sha256"] for record in records.values()}), 1)
        self.assertEqual(len({record["capture_side"] for record in records.values()}), 1)

    def test_the_own_render_is_reproducible(self):
        row = self.entry["row"]
        first = shown.case_for(row, SEED).record
        second = shown.case_for(row, SEED).record
        self.assertEqual(first["image_pixels_sha256"], second["image_pixels_sha256"])
        self.assertEqual(first["state_sha256"], second["state_sha256"])

    def test_the_override_is_refused_outside_the_declared_contract(self):
        row = self.entry["row"]
        block = shown._override(shown.appearances()["training_appearance"])
        with self.assertRaises(ValueError):
            stream.sample_case_v4(0, 0, "training", SEED, space="v4",
                                  appearance_override=block)
        with self.assertRaises(ValueError):
            stream.sample_case_v4(0, 0, "training", SEED, space="v4b",
                                  ink_pool=stream.admitted_ink_pool(), appearance_override=block)
        ink = {"source": "access_hc_v4", "pieces": ["#56b4e9"]*7, "garbage": "#999999"}
        with self.assertRaises(ValueError):
            stream.sample_case_v4(row["group_index"], row["view"], row["split"], SEED,
                                  space="v4b", ink_override=ink, appearance_override=block)
        with self.assertRaises(ValueError):
            stream.sample_case_v4(row["group_index"], row["view"], row["split"], SEED,
                                  space="v4b", appearance_override={"source": "x"})
        bad_palette = dict(block, palette="not-a-palette")
        with self.assertRaises(ValueError):
            stream.sample_case_v4(row["group_index"], row["view"], row["split"], SEED,
                                  space="v4b", appearance_override=bad_palette)
        dup_effects = dict(block, effects=["grain", "grain"])
        with self.assertRaises(ValueError):
            stream.sample_case_v4(row["group_index"], row["view"], row["split"], SEED,
                                  space="v4b", appearance_override=dup_effects)
        bad_source = dict(block, source="")
        with self.assertRaises(ValueError):
            stream.sample_case_v4(row["group_index"], row["view"], row["split"], SEED,
                                  space="v4b", appearance_override=bad_source)


class _Case:
    def __init__(self, record):
        self.record = record


def _entry(index):
    declared = shown.appearances()

    def record(condition, block):
        draw = {"gamma": 1.0, "contrast": 1.0, "capture": 448, "noise": 0.0, "blur": 0.0,
                "crop_fraction": 0.0, "palette_pieces": ["#123456"]*7,
                "palette_garbage": "#654321"}
        meta = {"client": "mobile_dark_v4", "ui": "mobile", "queue_count": 4,
                "layout": {"canvas": [448, 465]}, "palette": "hue_rotated", "piece": "glossy",
                "ghost": "alpha", "grid": "dots", "frame": "thin", "panel": "rounded",
                "background": "gradient", "font": "sans", "effects": []}
        override = None
        if block is not None:
            override = {"source": block["source"],
                        **{key: block[key] for key in shown.APPEARANCE_KEYS}}
            for key in shown.APPEARANCE_KEYS:
                meta[key] = list(block[key]) if key == "effects" else block[key]
        return {"state_sha256": f"state-{index}", "world": {"locked": []},
                "layout": {"canvas": [448, 465]}, "capture_side": 448,
                "image_size": [448, 465], "appearance_draw": draw, "appearance": meta,
                "appearance_override": override,
                "image_pixels_sha256": f"{condition}-{index}"}

    cases = {"own": _Case(record("own", None)),
             "training_appearance": _Case(record("training_appearance",
                                                 declared["training_appearance"])),
             "unseen_appearance": _Case(record("unseen_appearance",
                                               declared["unseen_appearance"]))}
    boards = {condition: {"labels": [True, False], "known_cells": 2,
                          "pixels_sha256": cases[condition].record["image_pixels_sha256"]}
              for condition in shown.CONDITIONS}
    return {"row": {"name": f"dev-{index}", "client": "mobile_dark_v4"},
            "cases": cases, "boards": boards}


class PopulationGateTests(unittest.TestCase):
    def test_the_declared_population_is_the_three_admitted_clients(self):
        from tetris_vision.clients_v4 import TRAIN_CLIENTS_V4B
        rows = list(read.heldout_population(trial="EXP-028"))
        population = read.read_population_rule("EXP-028")
        trained = {client.name for client in TRAIN_CLIENTS_V4B}
        gate = shown.population_gate(rows, population, trained)
        self.assertTrue(gate["passed"], gate)
        self.assertEqual(sorted({row["client"] for row in rows}),
                         ["console_tv_v4", "mobile_dark_v4", "mobile_light_v4"])

    def test_an_unadmitted_development_client_is_refused(self):
        from tetris_vision.clients_v4 import TRAIN_CLIENTS_V4B
        rows = list(read.heldout_population(trial="EXP-028"))
        population = read.read_population_rule("EXP-028")
        trained = {client.name for client in TRAIN_CLIENTS_V4B}
        rows.append({"split": "development", "group_index": 6912, "view": 0,
                     "client": "console_tiny_v4", "held_out": True, "name": "dev-x"})
        self.assertFalse(shown.population_gate(rows, population, trained)["passed"])


class GateTests(unittest.TestCase):
    def test_the_gate_accepts_a_complete_triple_read(self):
        entries = [_entry(index) for index in range(15)]
        gate = shown.appearance_identity(entries, IDENT, SOURCE, OWN)
        self.assertTrue(gate["passed"], gate)
        self.assertEqual(set(gate["checks"]),
                         {"triples", "geometry", "labels", "ink_identical",
                          "appearance_substituted", "appearance_differs", "only_appearance",
                          "pixels_differ", "distinct_boards", "checkpoint", "baseline"})

    def test_the_gate_refuses_a_moved_geometry(self):
        entries = [_entry(index) for index in range(15)]
        entries[3]["cases"]["training_appearance"].record["state_sha256"] = "other"
        gate = shown.appearance_identity(entries, IDENT, SOURCE, OWN)
        self.assertFalse(gate["checks"]["geometry"])
        self.assertFalse(gate["passed"])

    def test_the_gate_refuses_a_changed_ink(self):
        entries = [_entry(index) for index in range(15)]
        entries[5]["cases"]["unseen_appearance"].record["appearance_draw"]["palette_garbage"] = \
            "#000000"
        self.assertFalse(
            shown.appearance_identity(entries, IDENT, SOURCE, OWN)["checks"]["ink_identical"])

    def test_the_gate_refuses_a_missing_substitution(self):
        entries = [_entry(index) for index in range(15)]
        entries[7]["cases"]["training_appearance"].record["appearance_override"] = None
        self.assertFalse(
            shown.appearance_identity(entries, IDENT, SOURCE, OWN)["checks"]
            ["appearance_substituted"])

    def test_the_gate_refuses_an_unsubstituted_render(self):
        entries = [_entry(index) for index in range(15)]
        record = entries[2]["cases"]["training_appearance"].record
        own = entries[2]["cases"]["own"].record
        for key in shown.APPEARANCE_KEYS:
            record["appearance"][key] = own["appearance"][key]
        self.assertFalse(
            shown.appearance_identity(entries, IDENT, SOURCE, OWN)["checks"]
            ["appearance_differs"])

    def test_the_gate_refuses_a_second_render_identical_to_the_first(self):
        entries = [_entry(index) for index in range(15)]
        entries[4]["cases"]["unseen_appearance"].record["image_pixels_sha256"] = \
            entries[4]["cases"]["own"].record["image_pixels_sha256"]
        self.assertFalse(
            shown.appearance_identity(entries, IDENT, SOURCE, OWN)["checks"]["pixels_differ"])

    def test_the_gate_refuses_a_wrong_checkpoint_or_baseline(self):
        entries = [_entry(index) for index in range(15)]
        wrong = shown.appearance_identity(entries, {"weights_sha256": "0"*64}, SOURCE, OWN)
        self.assertFalse(wrong["checks"]["checkpoint"])
        moved = shown.appearance_identity(entries, IDENT, SOURCE, {"f1_at_zero": 0.66})
        self.assertFalse(moved["checks"]["baseline"])

    def test_the_gate_refuses_a_short_or_duplicated_population(self):
        entries = [_entry(index) for index in range(14)]
        self.assertFalse(shown.appearance_identity(entries, IDENT, SOURCE, OWN)["checks"]["triples"])
        entries = [_entry(index) for index in range(15)]
        for entry in entries:
            entry["cases"]["own"].record["image_pixels_sha256"] = "same"
        self.assertFalse(
            shown.appearance_identity(entries, IDENT, SOURCE, OWN)["checks"]["distinct_boards"])


class DecisionTests(unittest.TestCase):
    GATES = {"corpus_valid": {"passed": True}, "appearance_identity": {"passed": True}}

    def test_a_jump_at_the_floor_is_information(self):
        decision = shown.decide_appearance({"f1_at_zero": 0.650000},
                                           {"f1_at_zero": 0.670000},
                                           {"f1_at_zero": 0.640000}, self.GATES)
        self.assertEqual(decision["verdict"], "nonink-appearance-information")
        self.assertEqual(decision["delta"], 0.02)

    def test_a_flat_result_refutes_the_reading(self):
        decision = shown.decide_appearance({"f1_at_zero": 0.656766},
                                           {"f1_at_zero": 0.655602},
                                           {"f1_at_zero": 0.666667}, self.GATES)
        self.assertEqual(decision["verdict"], "nonink-appearance-refuted")
        self.assertEqual(decision["delta"], -0.001164)
        self.assertEqual(decision["diagnostic_delta"], 0.009901)
        self.assertIn("below the 0.02 F1 floor", decision["rule"])
        self.assertEqual(decision["scope"],
                         "the nine non-ink appearance fields, with the board's own inks held fixed")

    def test_the_diagnostic_wording_follows_its_own_value(self):
        decision = shown.decide_appearance({"f1_at_zero": 0.60}, {"f1_at_zero": 0.61},
                                           {"f1_at_zero": 0.70}, self.GATES)
        self.assertIn("generic appearance contrast", decision["diagnostic_rule"])

    def test_a_failed_gate_or_a_missing_condition_is_refused(self):
        failed = {"appearance_identity": {"passed": False}}
        decision = shown.decide_appearance({"f1_at_zero": 0.6}, {"f1_at_zero": 0.7},
                                           {"f1_at_zero": 0.6}, failed)
        self.assertEqual(decision["verdict"], "refused")
        self.assertEqual(decision["reasons"], ["appearance_identity"])
        missing = shown.decide_appearance({"f1_at_zero": None}, {"f1_at_zero": 0.7},
                                          {"f1_at_zero": 0.6}, self.GATES)
        self.assertEqual(missing["verdict"], "refused")
        self.assertEqual(missing["reasons"], ["no_scored_cells"])


if __name__ == "__main__":
    unittest.main()
