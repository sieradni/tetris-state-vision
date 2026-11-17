"""Corpus v3: played boards, the client zoo, identifiability and the training path.

These tests are deliberately about contracts, not about pixels looking nice:
world validity is a property of the simulator, labels are a property of the palette, and the
streaming sampler is a pure function of (group, view, split, seed).
"""

import json
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tetris_vision.clients import (ALL_CLIENTS, DEV_CLIENTS, TRAIN_CLIENTS, identifiability,
                                   ink_aliases, sample_client)
from tetris_vision.corpus_validity import (bag_prefix_valid, ghost_is_hard_drop, support_stats)
from tetris_vision.play import ARCHETYPES, PIECES, simulate

SEED = 20261026


class SimulatorTests(unittest.TestCase):
    def test_every_archetype_emits_only_supported_boards(self):
        for archetype in ARCHETYPES:
            for offset in range(6):
                world = simulate(SEED + offset * 97 + len(archetype), archetype)
                stats = support_stats(world.locked)
                self.assertEqual(stats["unsupported_components"], 0, archetype)
                self.assertEqual(stats["floating_cells"], 0, archetype)

    def test_ghost_is_the_hard_drop(self):
        for archetype in ARCHETYPES:
            for offset in range(4):
                world = simulate(SEED + offset * 31, archetype)
                self.assertTrue(ghost_is_hard_drop(world.locked, world.active, world.ghost),
                                archetype)

    def test_queues_are_bag_prefixes(self):
        for archetype in ARCHETYPES:
            for offset in range(4):
                world = simulate(SEED + offset * 13, archetype)
                self.assertTrue(bag_prefix_valid(world.queue), (archetype, world.queue))
                self.assertEqual(len(set(world.queue)), len(world.queue))

    def test_tspins_and_combos_occur(self):
        tspins = combos = 0
        for offset in range(30):
            world = simulate(SEED + offset, "tspin")
            tspins += world.stats["tspins"]
            combos += world.stats["max_combo"]
        self.assertGreater(tspins, 0)
        self.assertGreater(combos, 0)

    def test_garbage_and_hold_are_real_mechanics(self):
        world = simulate(SEED, "garbage")
        self.assertTrue(any(cell == "G" for row in world.locked for cell in row))
        self.assertGreater(world.stats["garbage"], 0)
        if world.hold is not None:
            self.assertIn(world.hold, PIECES)

    def test_simulation_is_deterministic(self):
        first, second = simulate(SEED, "dense"), simulate(SEED, "dense")
        self.assertEqual(first.locked, second.locked)
        self.assertEqual(first.queue, second.queue)
        self.assertEqual(first.active, second.active)


class ClientZooTests(unittest.TestCase):
    def test_at_least_eight_archetypes(self):
        families = {client.family for client in TRAIN_CLIENTS}
        self.assertGreaterEqual(len(TRAIN_CLIENTS), 8)
        for family in ("monochrome handheld", "custom skin", "mobile portrait",
                       "official console", "accessibility high contrast", "modified client"):
            self.assertIn(family, families)

    def test_identifiability_is_palette_derived(self):
        for client in ALL_CLIENTS:
            aliases = ink_aliases(client)
            report = identifiability(client)
            self.assertEqual(set(report["known_types"]),
                             {piece for piece in PIECES if len(aliases[piece]) == 1})
            for piece, group in aliases.items():
                self.assertEqual(len(group), len(set(group)))

    def test_monochrome_never_claims_a_type(self):
        for client in ALL_CLIENTS:
            if client.palette == "one_bit":
                self.assertEqual(identifiability(client)["known_types"], [])

    def test_held_out_clients_are_distinct_configs(self):
        train_names = {client.name for client in TRAIN_CLIENTS}
        self.assertTrue(DEV_CLIENTS)
        for client in DEV_CLIENTS:
            self.assertTrue(client.held_out)
            self.assertNotIn(client.name, train_names)


class StreamTests(unittest.TestCase):
    def setUp(self):
        from m2_stream_v3 import sample_case_v3
        self.sample = sample_case_v3

    def test_case_is_deterministic(self):
        first = self.sample(3, 1, "training", SEED)
        second = self.sample(3, 1, "training", SEED)
        self.assertEqual(first.record, second.record)
        self.assertEqual(first.frame.image.tobytes(), second.frame.image.tobytes())
        self.assertEqual(first.frame.state.to_json(), second.frame.state.to_json())

    def test_views_and_groups_differ(self):
        hashes = {self.sample(group, view, "training", SEED).record["image_pixels_sha256"]
                  for group in range(4) for view in range(3)}
        self.assertGreater(len(hashes), 6)

    def test_admitted_cases_are_fully_readable(self):
        from tetris_vision.losses import targets_for
        from tetris_vision.preprocess import prepare_image
        for group, view in ((0, 0), (1, 0), (2, 2), (4, 1)):
            case = self.sample(group, view, "training", SEED)
            prepared = prepare_image(case.frame.image, max_side=512)
            target = targets_for(case.frame.state, prepared)
            self.assertEqual(int(target["known"].sum()), 200)
            self.assertTrue(case.record["appearance"]["admitted"])

    def test_identifiability_labels_reach_the_state(self):
        client = next(client for client in TRAIN_CLIENTS if client.palette == "one_bit")
        group = next(group for group in range(80)
                     if sample_client(group, 0, "training").name == client.name)
        case = self.sample(group, 0, "training", SEED)
        aliases = ink_aliases(client)
        for row in case.frame.state.board.rows:
            for cell in row:
                if cell.semantic is not None and cell.semantic != "G":
                    self.assertEqual(len(aliases[cell.semantic]), 1)
        self.assertEqual(case.record["appearance"]["type_known_cells"], 0)

    def test_held_out_client_runs_through_development(self):
        case = self.sample(0, 0, "development", SEED)
        self.assertTrue(case.record["appearance"]["held_out"])
        self.assertNotIn(case.record["client"],
                         {client.name for client in TRAIN_CLIENTS})

    def test_review_perspective_declines_geometry(self):
        group = next(group for group in range(40)
                     if sample_client(group, 0, "audit").perspective)
        case = self.sample(group, 0, "audit", SEED)
        self.assertIsNone(case.frame.state.board)
        self.assertEqual(case.frame.state.decision, "needs_review")

    def test_decisions_do_not_claim_unseen_components(self):
        for group in range(6):
            for view in range(3):
                state = self.sample(group, view, "training", SEED).frame.state
                if state.decision == "accepted":
                    self.assertTrue(all(cell.occupied is not None
                                        for row in state.board.rows for cell in row))
                    self.assertEqual(state.queue.visibility, "visible")

    def test_training_route_streams_v3(self):
        from m2_curriculum import training_case
        case = training_case(1, SEED, corpus="v3")
        self.assertEqual(case.record["corpus"], "v3")
        self.assertEqual(case.record["client"], "web_clean")
        self.assertEqual(training_case(1, SEED).record.get("corpus"), None)

    def test_replay_round_trips(self):
        from m2_curriculum import replay_case
        case = self.sample(2, 0, "training", SEED)
        record = json.loads(json.dumps(case.record))
        replay = replay_case(record, split="training", corpus="v3")
        self.assertEqual(record, json.loads(json.dumps(replay.record)))


class CoverageTests(unittest.TestCase):
    def test_sampler_covers_the_declared_axes(self):
        from m2_stream_v3 import sample_case_v3
        cases = [sample_case_v3(group, view, "training", SEED)
                 for group in range(24) for view in range(3)]
        appearance = [case.record["appearance"] for case in cases]
        self.assertGreaterEqual(len({a["palette"] for a in appearance}), 8)
        self.assertGreaterEqual(len({a["skin"] for a in appearance}), 6)
        self.assertGreaterEqual(len({a["layout"]["queue_flow"] for a in appearance}), 3)
        self.assertGreaterEqual(len({(a["layout"]["queue_flow"], a["layout"]["queue_side"])
                                     for a in appearance}), 12)
        self.assertTrue(any(a["crop"] for a in appearance))
        self.assertTrue(any(a["blur"] for a in appearance))
        self.assertTrue(any(a["occluders"] for a in appearance))
        self.assertTrue(any(a["palette"] in {"one_bit", "mono4"} for a in appearance))
        self.assertGreaterEqual(len({case.record["archetype"] for case in cases}), 10)


if __name__ == "__main__":
    unittest.main()
