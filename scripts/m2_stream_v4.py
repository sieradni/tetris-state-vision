"""Corpus v4 streaming sampler: structural client screenshots from a seed.

A case is a seed plus a deterministic pipeline; nothing is materialised.  The v4 path is
additive: it imports the v4 clients and renderer and never touches the v3 sampler or its
receipts.  Splits use the declared ``holdout-v1`` policy, so groups and archetypes are disjoint
across training, development and audit; the *clients* are additionally split by unseen UI family.
"""

from dataclasses import dataclass, replace
import hashlib
import struct
from collections import Counter

from tetris_vision.clients_v4 import sample_client_v4
from tetris_vision.corpus_validity import support_stats
from tetris_vision.holdout import (
    HOLDOUT, archetypes_for, local_group, split_groups, validate_policy,
)
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4

ARCHETYPE_ORDER = (
    "empty", "sparse", "flat", "dense", "tower", "well", "four_wide", "parity",
    "cheese", "garbage", "combo", "overhang", "tspin", "messy",
)
SPLIT_OFFSET = {"training": 0, "development": 10_000_000, "audit": 20_000_000}

# Weights are only a shape prior inside the split's allowed pool; the holdout policy still owns
# which archetypes a split may play.  Training deliberately spends most of its mass on boards
# where a reader has something to read.
_WEIGHTS = {
    "empty": 4, "sparse": 8, "flat": 18, "dense": 15, "tower": 9, "well": 9,
    "four_wide": 8, "parity": 6, "cheese": 8, "garbage": 6, "combo": 6,
    "overhang": 5, "tspin": 4, "messy": 4,
}

# Sparse, declared parameter variants for effects that no client configuration otherwise emits.
# They reuse existing cases rather than adding clients or bulk cases: one case for each missing
# declared filter and one for crop.  The key is (split, group_index, view, client); a variant keeps
# the client identity and the world seed, so only the capture layer changes.
EFFECT_VARIANTS = (
    ("training", 3, 0, "custom_glass_v4", {"effects": ("aberration",)}),
    ("training", 10, 0, "minimal_light_v4", {"effects": ("vignette",)}),
    ("training", 1, 1, "minimal_light_v4", {"crop": True}),
)


@dataclass
class Frame:
    image: object
    state: object
    meta: dict


_WORLD_ATTEMPTS = 8
_WORLD_STEP = 104_729


def _simulate_supported(scene_seed, archetype, queue_length):
    """Play the declared world, moving the seed only if the stack has floating material.

    v3's ``play.py`` is pinned byte-for-byte, so its garbage insertion cannot move here. The
    full-scale v4 admission run exposed a garbage hole pattern that can strand a cell; rather
    than emit that world, v4 re-plays the same archetype with a declared derived seed and
    records the seed it actually used. The streamed audit still checks every emitted board, so
    this guard cannot hide an unsupported component.
    """
    for attempt in range(_WORLD_ATTEMPTS):
        world_seed = scene_seed + attempt * _WORLD_STEP
        world = simulate(world_seed, archetype, queue_length=queue_length)
        support = support_stats(tuple(tuple(row) for row in world.locked))
        if support["unsupported_components"] == 0 and support["floating_cells"] == 0:
            return world, world_seed, attempt
    raise ValueError("v4 world did not produce a supported stack in 8 attempts")


def _archetype(split: str, group_index: int, view: int) -> str:
    pool = archetypes_for(split, ARCHETYPE_ORDER)
    weights = [_WEIGHTS[name] for name in pool]
    total = sum(weights)
    pick = (group_index * 17 + view * 29 + 7) % total
    for name, weight in zip(pool, weights):
        if pick < weight:
            return name
        pick -= weight
    return pool[-1]


def _effect_variant(client, group_index, view, split):
    """Apply at most one declared effect-parameter variant to an existing case."""
    for variant_split, variant_group, variant_view, client_name, overrides in EFFECT_VARIANTS:
        if (split, group_index, view, client.name) != (
                variant_split, variant_group, variant_view, client_name):
            continue
        changed = replace(client, **overrides)
        public = {
            "split": split, "group_index": group_index, "view": view,
            "client": client.name,
            "overrides": {key: list(value) if isinstance(value, tuple) else value
                          for key, value in overrides.items()},
        }
        return changed, public
    return client, None


def sample_case_v4(group_index, view, split, seed, *, holdout_policy=HOLDOUT):
    if (type(group_index) is not int or not 0 <= group_index < 4096 or
            type(view) is not int or view not in (0, 1, 2)):
        raise ValueError("group 0..4095 and view 0/1/2 required")
    if split not in SPLIT_OFFSET:
        raise ValueError("explicit corpus v4 split required")
    validate_policy(holdout_policy)
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("finite seed required")
    # v4 uses the declared structural policy.  The split-local group indexes the client pool and
    # the world; the global group keeps split blocks disjoint.
    index = local_group(split, group_index)
    scene_seed = seed + group_index + SPLIT_OFFSET[split]
    client = sample_client_v4(index, view, split)
    client, effect_variant = _effect_variant(client, group_index, view, split)
    archetype = _archetype(split, index, view)
    base_world_seed = scene_seed * 3 + view + len(archetype)
    world, world_seed, world_attempt = _simulate_supported(
        base_world_seed, archetype, client.queue_count)
    rendered = render_case_v4(world, client, world_seed ^ 0x5EED)
    image, state = rendered.image, rendered.state

    pixel_hash = hashlib.sha256(struct.pack("<II", *image.size) + image.mode.encode() +
                                image.tobytes()).hexdigest()
    record = {
        "sample_id": f"{split}-{scene_seed}-v{view}-{client.name}-v4",
        "group_id": f"corpus4-{split}-{scene_seed}",
        "split": split, "group_index": group_index, "local_group": index,
        "view": view, "seed": scene_seed, "base_seed": seed, "corpus": "v4",
        "world_seed": world_seed, "world_attempt": world_attempt,
        "client": client.name, "client_family": client.family, "held_out": client.held_out,
        "ui": client.ui, "archetype": archetype, "queue_length": client.queue_count,
        "effect_variant": effect_variant,
        "decision": state.decision,
        "world": {
            "locked": [list(row) for row in world.locked],
            "active": [world.active.piece, world.active.column, world.active.row,
                       world.active.rotation],
            "ghost": [world.ghost.piece, world.ghost.column, world.ghost.row,
                      world.ghost.rotation],
            "queue": list(world.queue), "hold": world.hold, "stats": world.stats,
        },
        "layout": rendered.meta["layout"], "appearance": rendered.meta,
        "capture_side": rendered.meta["capture"],
        "image_size": list(image.size), "image_pixels_sha256": pixel_hash,
        "state_sha256": hashlib.sha256(state.to_json().encode()).hexdigest(),
        "holdout_policy": holdout_policy,
        "policy": ("corpus-v4: play simulator (7-bag, hold, clears, garbage, T-spin, combo) "
                   "through structural client UI families, with per-cell identifiability; "
                   "no human annotation."),
    }
    return type("V4Case", (), {"frame": Frame(image, state, rendered.meta), "record": record})()


EVAL_SEED = 20261119
EVAL_CASES_PER_CLIENT = 25


def evaluation_cases_v4(seed: int = EVAL_SEED, per_client: int = EVAL_CASES_PER_CLIENT):
    """The fixed v4 measuring stick: ``per_client`` cases for every client, split-local.

    The list is a pure function of the client pool and split blocks; it never consults a model,
    a score or an earlier run.  Training, development and audit cases keep their own split.
    """
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("finite seed required")
    if type(per_client) is not int or not 1 <= per_client <= 256:
        raise ValueError("per_client must be in 1..256")
    counts = Counter()
    rows = []
    for split in ("training", "development", "audit"):
        for group_index in split_groups(split):
            for view in (0, 1, 2):
                client = sample_client_v4(local_group(split, group_index), view, split)
                key = (split, client.name)
                if counts[key] >= per_client:
                    continue
                counts[key] += 1
                rows.append({"split": split, "group_index": group_index, "view": view,
                             "client": client.name, "seed": seed})
    missing = {key: per_client - value for key, value in counts.items() if value < per_client}
    if missing:
        raise ValueError(f"evaluation slice is short: {missing}")
    return tuple(rows)
