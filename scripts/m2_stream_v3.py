"""Corpus v3 streaming sampler: played boards through the client zoo, generated from a seed.

The trainer consumes this through ``m2_curriculum.sample_for``. Nothing is materialised: a
case is a seed plus a deterministic pipeline, so the same ``(group, view, split, seed)``
reproduces the same pixels, labels and record. The record carries the generation provenance
(client, archetype, world) so an audit can check the world independently of the labels.
"""

from dataclasses import dataclass, replace
import hashlib
import struct

from PIL import Image

from tetris_vision.clients import sample_client
from tetris_vision.holdout import V3, archetype_for, local_group, validate_policy
from tetris_vision.play import simulate
from tetris_vision.render_v3 import render_case

ARCHETYPE_ORDER = ("empty", "sparse", "flat", "dense", "tower", "well", "four_wide", "parity",
                   "cheese", "garbage", "combo", "overhang", "tspin", "messy")
SPLIT_OFFSET = {"training": 0, "development": 10_000_000, "audit": 20_000_000}


@dataclass
class Frame:
    image: object
    state: object
    meta: dict


def _archetype(group_index, view):
    return ARCHETYPE_ORDER[(group_index * 3 + view) % len(ARCHETYPE_ORDER)]


def _square_capture(image, state, side=512):
    """Centre the render on a square canvas so the resource profile is exactly side**2."""
    from PIL import Image
    scale = min(1.0, side / image.size[0], side / image.size[1])
    size = (max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale)))
    resized = image.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (side, side), (16, 16, 22))
    left, top = (side - size[0]) // 2, (side - size[1]) // 2
    canvas.paste(resized, (left, top))
    lattice = state.board.lattice.transformed(size[0] / image.size[0], size[1] / image.size[1],
                                              left, top)
    board = type(state.board)(state.board.rows, lattice)
    state = type(state)(board=board, active=state.active, ghost=state.ghost,
                        queue=state.queue, hold=state.hold, decision=state.decision,
                        producer=state.producer)
    return canvas, state


def sample_case_v3(group_index, view, split, seed, *, profile_square=False,
                   final_capture=False, max_side=512, queue_length=5,
                   holdout_policy=V3):
    if (type(group_index) is not int or not 0 <= group_index < 4096 or
            type(view) is not int or view not in (0, 1, 2)):
        raise ValueError("group 0..4095 and view 0/1/2 required")
    if split not in SPLIT_OFFSET:
        raise ValueError("explicit corpus v3 split required")
    validate_policy(holdout_policy)
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("finite seed required")
    if type(profile_square) is not bool or type(final_capture) is not bool:
        raise ValueError("explicit resource and capture policy required")
    if type(max_side) is not int or not 64 <= max_side <= 1536:
        raise ValueError("model capture side must be 64..1536")
    # The holdout policy indexes the generator split-locally: a split may only draw groups
    # inside its own board block, so no group (and therefore no board) is shared. The v3 policy
    # keeps the historical shared index so existing receipts stay reproducible.
    index = group_index if holdout_policy == V3 else local_group(split, group_index)
    scene_seed = seed + group_index + SPLIT_OFFSET[split]
    client = sample_client(index, view, split)
    archetype = (_archetype(group_index, view) if holdout_policy == V3
                 else archetype_for(split, ARCHETYPE_ORDER, group_index, view))
    # Panel layout is a generator axis, not a client constant: every flow x side combination
    # and several queue lengths are reachable. Development keeps the held-out client's own
    # layout so the holdout is a genuinely different generator config.
    variant = (index + view) % 12
    if split != "development":
        client = replace(client,
                         queue_flow=("vertical", "horizontal", "wrapped")[variant % 3],
                         queue_side=("left", "right", "top", "bottom")[variant // 3])
    queue_length = (0, 1, 2, 3, 5)[(index * 2 + view) % 5]
    world = simulate(scene_seed * 3 + view + len(archetype), archetype, queue_length=queue_length)
    rendered = render_case(world, client, scene_seed ^ 0x5EED, queue_length=queue_length)
    image, state = rendered.image, rendered.state
    if profile_square:
        if (group_index, view, split) != (0, 0, "training"):
            raise ValueError("square resource profile is the first training sample only")
        image, state = _square_capture(image, state, max_side)
    source_size = image.size
    if final_capture:
        scale = min(1.0, max_side / max(image.size))
        if scale < 1.0:
            size = (max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale)))
            image = image.resize(size, Image.Resampling.LANCZOS)
            if state.board is not None and state.board.lattice is not None:
                lattice = state.board.lattice.transformed(size[0] / rendered.image.size[0],
                                                          size[1] / rendered.image.size[1])
                state = type(state)(board=type(state.board)(state.board.rows, lattice),
                                    active=state.active, ghost=state.ghost, queue=state.queue,
                                    hold=state.hold, decision=state.decision,
                                    producer=state.producer)
    # prepare_image caps the source at ``max_side``, so this is the cell size the model sees.
    rendered.meta["effective_cell"] = rendered.meta["source_cell"] * min(
        1.0, max_side / max(source_size))
    rendered.meta["capture_side"] = max_side
    if client.admitted and (state.board is None or state.board.lattice is None):
        raise ValueError("corpus v3 training cases require board geometry")
    pixel_hash = hashlib.sha256(struct.pack("<II", *image.size) + image.mode.encode() +
                                image.tobytes()).hexdigest()
    record = {
        "sample_id": f"{split}-{scene_seed}-v{view}-{client.name}",
        "group_id": f"corpus3-{split}-{scene_seed}",
        "split": split, "group_index": group_index, "view": view, "seed": scene_seed,
        "base_seed": seed, "corpus": "v3", "profile_square": profile_square,
        "client": client.name, "client_family": client.family, "held_out": client.held_out,
        "archetype": archetype, "queue_length": queue_length,
        "layout_variant": variant,
        "world": {"locked": [list(row) for row in world.locked],
                  "active": [world.active.piece, world.active.column, world.active.row,
                             world.active.rotation],
                  "ghost": [world.ghost.piece, world.ghost.column, world.ghost.row,
                            world.ghost.rotation],
                  "queue": list(world.queue), "hold": world.hold, "stats": world.stats},
        "layout": rendered.meta["layout"], "appearance": rendered.meta,
        "capture_side": rendered.meta["capture_side"],
        "image_size": list(image.size), "image_pixels_sha256": pixel_hash,
        "state_sha256": hashlib.sha256(state.to_json().encode()).hexdigest(),
        "policy": ("corpus-v3: play simulator (7-bag, hold, clears, garbage, T-spin, combo), "
                   "client zoo with per-cell identifiability; no human annotation."),
    }
    if holdout_policy != V3:
        record["holdout_policy"] = holdout_policy
    if final_capture:
        record.update(final_capture=True, capture_max_side=max_side,
                      policy=record["policy"] + " Resized to the model capture side.")
    return type("V3Case", (), {"frame": Frame(image, state, rendered.meta), "record": record})()
