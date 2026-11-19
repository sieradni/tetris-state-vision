"""PLAN Step 1a: the declared split holdouts are enumerable, isolated and honest.

The v3 split holds out clients only. `docs/HOLDOUT_DESIGN.md` declares three axes - board,
archetype, resolution. These tests recompute every figure that page states from the committed
declaration, walk the committed sampler under the policy, and refuse a sampler that drifts from
what the declaration says it does.
"""

import json
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from tetris_vision import holdout
from tetris_vision.clients import AUDIT_CLIENTS, DEV_CLIENTS, TRAIN_CLIENTS
from m2_stream_v3 import ARCHETYPE_ORDER, sample_case_v3

SEED = 20261026
POLICY = holdout.HOLDOUT
PROBE_GROUPS = 24


def probe(split, groups=PROBE_GROUPS, policy=POLICY):
    """Cases a split actually emits over its first ``groups`` local groups."""
    start, _ = holdout.board_block(split)
    return [sample_case_v3(start + local, view, split, SEED, holdout_policy=policy)
            for local in range(groups) for view in holdout.VIEWS]


class DeclarationTests(unittest.TestCase):
    def test_the_board_blocks_partition_the_group_space_exactly_once(self):
        spans = sorted(holdout.board_block(split) for split in holdout.SPLITS)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], holdout.GROUP_SPACE)
        for (_, stop), (start, _) in zip(spans, spans[1:]):
            self.assertEqual(stop, start)
        total = sum(stop - start for start, stop in spans)
        self.assertEqual(total, holdout.GROUP_SPACE)

    def test_the_population_is_enumerated_from_the_declaration(self):
        expected = {"training": 3072 * 3, "development": 768 * 3, "audit": 256 * 3}
        self.assertEqual({split: holdout.population(split) for split in expected}, expected)
        self.assertEqual(holdout.total_population(), 12_288)
        # The Step-1b target is 20,000 training cases: 6,667 groups at three views.
        self.assertLess(holdout.population("training"), 20_000)

    def test_the_declaration_is_unambiguous(self):
        holdout.validate_declaration(ARCHETYPE_ORDER)
        for split in holdout.SPLITS:
            owned = holdout.archetypes_for(split, ARCHETYPE_ORDER)
            self.assertTrue(owned, split)
            self.assertEqual(len(set(owned)), len(owned))
        training = set(holdout.archetypes_for("training", ARCHETYPE_ORDER))
        reserved = set(holdout.RESERVED_ARCHETYPES["development"]) | set(
            holdout.RESERVED_ARCHETYPES["audit"])
        self.assertEqual(training & reserved, set())
        self.assertEqual(len(training), len(ARCHETYPE_ORDER) - len(reserved))

    def test_training_keeps_every_mechanics_archetype(self):
        training = holdout.archetypes_for("training", ARCHETYPE_ORDER)
        for archetype in ("garbage", "cheese", "combo", "overhang", "messy", "well"):
            self.assertIn(archetype, training)

    def test_a_reserved_archetype_absent_from_the_universe_is_refused(self):
        without_tspin = tuple(name for name in ARCHETYPE_ORDER if name != "tspin")
        with self.assertRaises(ValueError):
            holdout.validate_declaration(without_tspin)

    def test_board_and_archetype_axes_are_held_and_resolution_is_not(self):
        declaration = holdout.axes(ARCHETYPE_ORDER, holdout.cell_bands(TRAIN_CLIENTS),
                                   holdout.cell_bands(DEV_CLIENTS))
        self.assertEqual(declaration["board"]["status"], "held")
        self.assertEqual(declaration["archetype"]["status"], "held")
        self.assertEqual(declaration["resolution"]["status"], "unheld")

    def test_the_resolution_band_is_measured_not_assumed(self):
        train = holdout.cell_bands(TRAIN_CLIENTS)
        self.assertEqual((min(band[0] for band in train), max(band[1] for band in train)),
                         (10, 32))
        axis = holdout.resolution_axis(train, holdout.cell_bands(DEV_CLIENTS))
        self.assertIn("10-32", axis.detail)
        # A held-out band below the training floor would close the axis; the committed pool has none.
        closed = holdout.resolution_axis(train, ((8, 8),))
        self.assertEqual(closed.status, "held")
        self.assertEqual(axis.status, "unheld")


class SamplerTests(unittest.TestCase):
    def test_every_split_draws_only_its_own_archetypes(self):
        observed = {}
        rows = []
        for split in holdout.SPLITS:
            cases = probe(split)
            observed[split] = {case.record["archetype"] for case in cases}
            rows.extend((split, case.record["group_index"], case.record["archetype"],
                         case.record["client"]) for case in cases)
        self.assertEqual(observed["development"], set(holdout.RESERVED_ARCHETYPES["development"]))
        self.assertEqual(observed["audit"], set(holdout.RESERVED_ARCHETYPES["audit"]))
        self.assertEqual(observed["training"],
                         set(holdout.archetypes_for("training", ARCHETYPE_ORDER)))
        self.assertEqual(holdout.leakage(rows), [])

    def test_the_v3_policy_shares_the_axes_and_is_named_as_shared(self):
        rows = []
        for split in holdout.SPLITS:
            start = 0   # v3 draws the same group range in every split
            for local in range(6):
                for view in holdout.VIEWS:
                    case = sample_case_v3(start + local, view, split, SEED)
                    rows.append((split, case.record["group_index"], case.record["archetype"],
                                 case.record["client"]))
        self.assertTrue(holdout.leakage(rows))

    def test_a_split_may_not_draw_outside_its_block(self):
        with self.assertRaises(ValueError):
            sample_case_v3(0, 0, "development", SEED, holdout_policy=POLICY)
        with self.assertRaises(ValueError):
            sample_case_v3(3072, 0, "training", SEED, holdout_policy=POLICY)
        with self.assertRaises(ValueError):
            sample_case_v3(0, 0, "training", SEED, holdout_policy="unknown")

    def test_the_policy_record_names_itself(self):
        case = sample_case_v3(3072, 0, "development", SEED, holdout_policy=POLICY)
        self.assertEqual(case.record["holdout_policy"], POLICY)

    def test_the_policy_recipe_replays_through_the_curriculum(self):
        from m2_curriculum import replay_case, sample_for
        case = sample_for(3072, 1, "development", SEED, corpus="v3", holdout_policy=POLICY)
        record = json.loads(json.dumps(case.record))
        replay = replay_case(record, split="development", corpus="v3")
        self.assertEqual(record, json.loads(json.dumps(replay.record)))

    def test_the_v3_default_is_byte_identical_to_the_explicit_v3_policy(self):
        default = sample_case_v3(3, 1, "training", SEED)
        explicit = sample_case_v3(3, 1, "training", SEED, holdout_policy=holdout.V3)
        self.assertEqual(default.record, explicit.record)
        self.assertEqual(default.frame.image.tobytes(), explicit.frame.image.tobytes())
        # The historical record shape is unchanged: no policy key is added by the default.
        self.assertNotIn("holdout_policy", default.record)


if __name__ == "__main__":
    unittest.main()
