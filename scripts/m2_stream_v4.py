"""Corpus v4 streaming sampler: structural client screenshots from a seed.

A case is a seed plus a deterministic pipeline; nothing is materialised.  The v4 path is
additive: it imports the v4 clients and renderer and never touches the v3 sampler or its
receipts.  Splits use the declared ``holdout-v1`` policy, so groups and archetypes are disjoint
across training, development and audit; the *clients* are additionally split by unseen UI family.
"""

from dataclasses import dataclass
import hashlib
import struct
from collections import Counter

from tetris_vision.clients_v4 import sample_client_v4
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


@dataclass
class Frame:
    image: object
    state: object
    meta: dict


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
    archetype = _archetype(split, index, view)
    world = simulate(scene_seed * 3 + view + len(archetype), archetype,
                     queue_length=client.queue_count)
    rendered = render_case_v4(world, client, scene_seed ^ 0x5EED)
    image, state = rendered.image, rendered.state

    pixel_hash = hashlib.sha256(struct.pack("<II", *image.size) + image.mode.encode() +
                                image.tobytes()).hexdigest()
    record = {
        "sample_id": f"{split}-{scene_seed}-v{view}-{client.name}-v4",
        "group_id": f"corpus4-{split}-{scene_seed}",
        "split": split, "group_index": group_index, "local_group": index,
        "view": view, "seed": scene_seed, "base_seed": seed, "corpus": "v4",
        "client": client.name, "client_family": client.family, "held_out": client.held_out,
        "ui": client.ui, "archetype": archetype, "queue_length": client.queue_count,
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
