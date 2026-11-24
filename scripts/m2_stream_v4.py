"""Corpus v4 streaming sampler: structural client screenshots from a seed.

A case is a seed plus a deterministic pipeline; nothing is materialised.  The v4 path is
additive: it imports the v4 clients and renderer and never touches the v3 sampler or its
receipts.  Splits use the declared ``holdout-v1`` policy, so groups and archetypes are disjoint
across training, development and audit; the *clients* are additionally split by unseen UI family.
"""

from dataclasses import dataclass, replace
import hashlib
import json
import random
import struct
from collections import Counter

from tetris_vision import holdout_v4
from tetris_vision.clients_v4 import palette_v4, sample_client_v4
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
# The admitted space declares its own variants **by slot**, not by client identity: the client a
# slot draws differs between the two pools, and a dimension no client emits natively (`aberration`)
# or only the boolean edge crop emits (`crop`) would otherwise be declared but never exercised -
# which is a `corpus-v4-refused` defect, not a cosmetic mismatch.
EFFECT_VARIANTS_V4B = (
    ("training", 3, 0, {"effects": ("aberration",)}),
    ("training", 1, 1, {"crop": True}),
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


SPACES = ("v4", "v4b")
BASELINE_GROUP_SPACE = 4096

# Declared continuous appearance ranges for the admitted population (EXP-015).  Every draw is a
# pure function of (seed, group, view), so a case is still a seed plus a deterministic pipeline
# and nothing is materialised.
APPEARANCE_RANGES = {
    "gamma": (0.86, 1.16),
    "contrast": (0.86, 1.14),
    "capture": (360, 1024),
    "noise": (0.0, 0.05),
    "blur": (0.0, 0.6),
    "crop_fraction": (0.01, 0.06),
}
CROP_RATE = 0.5
BLUR_RATE = 0.25
INK_JITTER = (0.93, 1.07)
_APPEARANCE_FIELDS = ("gamma", "contrast", "capture", "noise", "blur", "crop_fraction",
                      "palette_pieces", "palette_garbage")

# EXP-028's read-side intervention: the nine non-ink appearance fields a training client can lend
# a held-out board.  `effects` is normalised to a tuple; everything else is a declared scalar.
APPEARANCE_OVERRIDE_FIELDS = ("palette", "piece", "ghost", "grid", "frame", "panel", "background",
                              "font")


def _jitter_ink(colour, rng):
    """One resolved piece ink: a bounded per-channel gain, declared and reproducible."""
    value = colour.lstrip("#")
    channels = [int(value[index:index + 2], 16) for index in (0, 2, 4)]
    gains = [rng.uniform(*INK_JITTER) for _ in range(3)]
    return "#" + "".join(f"{max(0, min(255, int(round(channel * gain)))):02x}"
                         for channel, gain in zip(channels, gains))


def _appearance_draw(seed, group_index, view, client):
    """The declared continuous appearance draw for one admitted case.

    ``capture`` is the continuous effective-cell scale: the board is drawn at the client's own
    cell and the saved side decides the final cell size, so drawing the side from a range makes
    the effective cell a continuous axis without a second resampling stage.  ``crop_fraction``
    cuts the right margin; the renderer degrades every component it removes to ``unknown``.
    """
    rng = random.Random((seed * 1_000_003) ^ (group_index * 7_919) ^ (view * 104_729))
    ink = random.Random((seed * 31) ^ (group_index * 1_048_573) ^ (view * 15_485_863))
    palette = palette_v4(client)
    draw = {
        "gamma": round(rng.uniform(*APPEARANCE_RANGES["gamma"]), 4),
        "contrast": round(rng.uniform(*APPEARANCE_RANGES["contrast"]), 4),
        "capture": rng.randrange(*APPEARANCE_RANGES["capture"]),
        "noise": round(rng.uniform(*APPEARANCE_RANGES["noise"]), 4),
        "blur": 0.0,
        "crop_fraction": 0.0,
        "palette_pieces": tuple(_jitter_ink(colour, ink) for colour in palette["pieces"]),
        "palette_garbage": _jitter_ink(palette["garbage"], ink),
    }
    if rng.random() < CROP_RATE:
        draw["crop_fraction"] = round(rng.uniform(*APPEARANCE_RANGES["crop_fraction"]), 4)
    if rng.random() < BLUR_RATE:
        draw["blur"] = round(rng.uniform(APPEARANCE_RANGES["blur"][0],
                                         APPEARANCE_RANGES["blur"][1]), 3)
    return draw


def _effect_variant(client, group_index, view, split, space="v4"):
    """Apply at most one declared effect-parameter variant to an existing case.

    The baseline space keys its variants by client identity so its committed pixels stay identical;
    the admitted space keys them by slot because its client draw differs.
    """
    if space == "v4":
        candidates = ((variant[0], variant[1], variant[2], variant[3], variant[4])
                      for variant in EFFECT_VARIANTS)
    else:
        candidates = ((variant[0], variant[1], variant[2], client.name, variant[3])
                      for variant in EFFECT_VARIANTS_V4B)
    for variant_split, variant_group, variant_view, client_name, overrides in candidates:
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


def sample_case_v4(group_index, view, split, seed, *, holdout_policy=HOLDOUT, space="v4",
                   profile_square=False, square_side=512, ink_pool=None,
                   keep_client_ink=0.0, ink_override=None, appearance_override=None,
                   native_capture=False):
    """One case: a seed plus a deterministic pipeline.

    ``space="v4"`` is the committed baseline (4,096-group block space, 14/3/3 clients) and keeps
    its exact behaviour.  ``space="v4b"`` is the admitted population of EXP-015: a 9,216-group
    block space, 20 training configurations, one out-of-band development client, and the declared
    continuous appearance draws.
    """
    if space not in SPACES:
        raise ValueError("explicit corpus space required")
    limit = BASELINE_GROUP_SPACE if space == "v4" else holdout_v4.GROUP_SPACE
    if (type(group_index) is not int or not 0 <= group_index < limit or
            type(view) is not int or view not in (0, 1, 2)):
        raise ValueError(f"group 0..{limit - 1} and view 0/1/2 required for {space}")
    if split not in SPLIT_OFFSET:
        raise ValueError("explicit corpus v4 split required")
    validate_policy(holdout_policy)
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("finite seed required")
    if ink_pool is not None and (space != "v4b" or type(ink_pool) is not dict
                                 or set(ink_pool) != {"pieces", "garbage", "sha256"}):
        raise ValueError("ink randomization needs the admitted pool and the v4b space")
    if type(keep_client_ink) not in (int, float) or not 0.0 <= keep_client_ink <= 1.0:
        raise ValueError("keep_client_ink must be a declared fraction in [0, 1]")
    if ink_override is not None:
        # EXP-027's read-side intervention: the eight piece/garbage inks are replaced and every
        # other appearance field stays the drawing client's.  It is refused outside the admitted
        # space and never combines with the training-stream pool axis, so one record describes one
        # ink recipe.
        def _ink(value):
            return (type(value) is str and len(value) == 7 and value[0] == "#"
                    and all(character in "0123456789abcdef" for character in value[1:].lower()))
        if space != "v4b" or ink_pool is not None:
            raise ValueError("an ink override is the v4b read-side intervention only")
        if type(ink_override) is not dict or set(ink_override) != {"source", "pieces", "garbage"}:
            raise ValueError("ink_override needs exactly source, pieces and garbage")
        if type(ink_override["source"]) is not str or not ink_override["source"]:
            raise ValueError("ink_override source must name the palette's client")
        if (type(ink_override["pieces"]) not in (list, tuple)
                or len(ink_override["pieces"]) != INK_PIECES
                or any(not _ink(colour) for colour in ink_override["pieces"])
                or not _ink(ink_override["garbage"])):
            raise ValueError("ink_override needs seven #rrggbb piece inks and one garbage ink")
    if appearance_override is not None:
        # EXP-028's read-side intervention: a training client's entire non-ink appearance is lent
        # to a held-out board.  The eight inks, the continuous draw and every geometric field stay
        # the drawing client's, and the hook is refused outside the admitted space or together
        # with either ink axis, so one record describes one appearance recipe.
        from tetris_vision.clients_v4 import (
            BACKGROUND_STYLES, EFFECT_STYLES, FONT_STYLES, FRAME_STYLES, GHOST_STYLES,
            GRID_STYLES, PALETTES_V4, PANEL_STYLES, PIECE_STYLES,
        )
        if space != "v4b" or ink_pool is not None or ink_override is not None:
            raise ValueError("an appearance override is the v4b read-side intervention only")
        if (type(appearance_override) is not dict
                or set(appearance_override) != {"source", "effects", *APPEARANCE_OVERRIDE_FIELDS}):
            raise ValueError("appearance_override needs exactly the declared appearance fields")
        if type(appearance_override["source"]) is not str or not appearance_override["source"]:
            raise ValueError("appearance_override source must name the appearance's client")
        for key, allowed in (("palette", PALETTES_V4), ("piece", PIECE_STYLES),
                             ("ghost", GHOST_STYLES), ("grid", GRID_STYLES),
                             ("frame", FRAME_STYLES), ("panel", PANEL_STYLES),
                             ("background", BACKGROUND_STYLES), ("font", FONT_STYLES)):
            if appearance_override[key] not in allowed:
                raise ValueError(f"appearance_override {key} is not a declared value")
        effects = appearance_override["effects"]
        if (type(effects) not in (list, tuple) or len(set(effects)) != len(effects)
                or any(effect not in EFFECT_STYLES for effect in effects)):
            raise ValueError("appearance_override effects must be unique declared effects")
    if type(profile_square) is not bool or type(square_side) is not int or not 64 <= square_side <= 1536:
        raise ValueError("explicit square resource profile and side64..1536 required")
    # v4 uses the declared structural policy.  The split-local group indexes the client pool and
    # the world; the global group keeps split blocks disjoint.
    index = local_group(split, group_index) if space == "v4" else \
        holdout_v4.local_group(split, group_index)
    scene_seed = seed + group_index + SPLIT_OFFSET[split]
    client = sample_client_v4(index, view, split, space=space)
    client, effect_variant = _effect_variant(client, group_index, view, split, space)
    draw = None
    if space == "v4b":
        draw = _appearance_draw(seed, group_index, view, client)
        client = replace(client, **{key: draw[key] for key in _APPEARANCE_FIELDS})
    ink = None
    if ink_pool is not None:
        # EXP-024/025's declared axis: the inks come from the admitted pool, not the client, and
        # the record's appearance draw is rewritten so the recipe describes the pixels that exist.
        # EXP-026 adds the mixed form: a declared fraction of drawings keeps the client's own
        # (already jittered) ink instead, chosen by a seeded coin so the split is reproducible
        # and the ledger can prove both modes were exercised.
        mode = ink_mode_for(seed, group_index, view, keep_client_ink)
        if mode == "pool":
            pieces, garbage = _ink_draw(seed, group_index, view, ink_pool)
            client = replace(client, palette_pieces=pieces, palette_garbage=garbage)
            draw["palette_pieces"] = pieces
            draw["palette_garbage"] = garbage
        else:
            pieces, garbage = client.palette_pieces, client.palette_garbage
        ink = {"mode": mode, "pieces": list(pieces), "garbage": garbage,
               "pool_sha256": ink_pool["sha256"]}
    override = None
    if ink_override is not None:
        pieces, garbage = tuple(ink_override["pieces"]), ink_override["garbage"]
        client = replace(client, palette_pieces=pieces, palette_garbage=garbage)
        draw["palette_pieces"] = pieces
        draw["palette_garbage"] = garbage
        override = {"source": ink_override["source"], "pieces": list(pieces),
                    "garbage": garbage}
    appearance = None
    if appearance_override is not None:
        lent = {key: appearance_override[key] for key in APPEARANCE_OVERRIDE_FIELDS}
        lent["effects"] = tuple(appearance_override["effects"])
        client = replace(client, **lent)
        appearance = {"source": appearance_override["source"],
                      **{key: appearance_override[key]
                         for key in APPEARANCE_OVERRIDE_FIELDS},
                      "effects": list(lent["effects"])}
    archetype = _archetype(split, index, view)
    base_world_seed = scene_seed * 3 + view + len(archetype)
    world, world_seed, world_attempt = _simulate_supported(
        base_world_seed, archetype, client.queue_count)
    native = None
    if native_capture:
        # V-261: the component targets require the prepared pixels to be the drawn pixels, so a
        # client whose saved capture is larger than the model side cannot be trained on the capacity
        # lever.  This declared policy redraws that client natively at the model side - its playfield
        # cell and its saved side are scaled together - instead of resizing the finished raster, so
        # no pixel is resampled by the preparation stage and every pixel is opaque.
        if type(square_side) is not int or not 64 <= square_side <= 1536:
            raise ValueError("native capture side must be 64..1536")
        source_capture, source_cell = client.capture, client.cell
        cell = max(10, round(source_cell * min(1.0, square_side / source_capture)))
        attempts = 0
        while True:
            attempts += 1
            trial = replace(client, capture=min(source_capture, square_side), cell=cell)
            rendered = render_case_v4(world, trial, world_seed ^ 0x5EED)
            if max(rendered.image.size) <= square_side or cell <= 10 or attempts >= 32:
                break
            cell -= 1
        if max(rendered.image.size) > square_side:
            raise ValueError("native capture cannot fit the declared side")
        native = {"mode": "v4-native-redraw", "side": square_side,
                  "source_capture": source_capture, "source_cell": source_cell,
                  "capture": trial.capture, "cell": trial.cell, "attempts": attempts,
                  "image_size": list(rendered.image.size)}
        client = trial
    else:
        rendered = render_case_v4(world, client, world_seed ^ 0x5EED)
    image, state = rendered.image, rendered.state
    if profile_square:
        # The square resource profile means the same thing here as in v3: one drawing is centred on a
        # square canvas so the characterized optimizer step sees exactly ``square_side**2`` input
        # pixels.  The admitted population's clients render at their own capture sides (512x465 for
        # the first training slot), so without this the warm step could never match the declared
        # 512-square budget and the resource admission would refuse every v4 profile.
        if (split, group_index, view) != ("training", 0, 0):
            raise ValueError("square resource profile is the first training sample only")
        from m2_stream_v3 import _square_capture
        image, state = _square_capture(image, state, square_side)

    pixel_hash = hashlib.sha256(struct.pack("<II", *image.size) + image.mode.encode() +
                                image.tobytes()).hexdigest()
    record = {
        "sample_id": f"{split}-{scene_seed}-v{view}-{client.name}-v4",
        "group_id": f"corpus4-{split}-{scene_seed}",
        "split": split, "group_index": group_index, "local_group": index,
        "view": view, "seed": scene_seed, "base_seed": seed,
        "corpus": "v4b" if space == "v4b" else "v4",
        "space": space, "profile_square": profile_square, "native_capture": native,
        "world_seed": world_seed, "world_attempt": world_attempt,
        "client": client.name, "client_family": client.family, "held_out": client.held_out,
        "ui": client.ui, "archetype": archetype, "queue_length": client.queue_count,
        "effect_variant": effect_variant,
        "ink_override": override,
        "appearance_override": appearance,
        "ink_draw": ink,
        "appearance_draw": (None if draw is None else {
            key: (list(draw[key]) if isinstance(draw[key], tuple) else draw[key])
            for key in _APPEARANCE_FIELDS}),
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


INK_SALT = 1_598_732_974
INK_MODE_SALT = 2_246_822_519
INK_PIECES = 7


def admitted_ink_pool():
    """Every exact ink colour the admitted population can draw, sorted and digested.

    EXP-024's generator axis: a drawing's seven piece inks and its garbage ink are drawn from this
    pool instead of the drawing client's own palette, so the read cannot key occupancy on a client's
    colours.  The pool is every ``palette_v4`` piece and garbage colour of ``ALL_CLIENTS_V4B`` -
    which already includes the per-drawing jitter overrides - so membership is exact and the digest
    travels in the recipe.
    """
    from tetris_vision.clients_v4 import ALL_CLIENTS_V4B

    pieces, garbage = set(), set()
    for client in ALL_CLIENTS_V4B:
        palette = palette_v4(client)
        pieces.update(palette["pieces"])
        garbage.add(palette["garbage"])
    payload = {"pieces": sorted(pieces), "garbage": sorted(garbage)}
    payload["sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return payload


def ink_mode_for(seed, group_index, view, keep_client_ink):
    """The declared mixed-axis coin: one mode per drawing, reproducible from the ledger."""
    if keep_client_ink <= 0.0:
        return "pool"
    coin = random.Random((seed * 2_246_822_519) ^ (group_index * 40_503_271)
                         ^ (view * 1_000_003) ^ INK_MODE_SALT).random()
    return "client" if coin < keep_client_ink else "pool"


def _ink_draw(seed, group_index, view, pool):
    """One declared ink draw: seven distinct piece inks and one garbage ink, seeded by the slot."""
    rng = random.Random((seed * 2_654_435_761) ^ (group_index * 40_503_271)
                        ^ (view * 1_000_003) ^ INK_SALT)
    return tuple(rng.sample(pool["pieces"], INK_PIECES)), rng.choice(pool["garbage"])


EVAL_SEED = 20261119
EVAL_CASES_PER_CLIENT = 25


def evaluation_cases_v4(seed: int = EVAL_SEED, per_client: int = EVAL_CASES_PER_CLIENT,
                        space: str = "v4"):
    """The fixed v4 measuring stick: ``per_client`` cases for every client, split-local.

    The list is a pure function of the client pool and split blocks; it never consults a model,
    a score or an earlier run.  Training, development and audit cases keep their own split.

    ``space="v4b"`` enumerates the admitted population's own pools and blocks (EXP-018 reads its
    held-out split through this); the default keeps the committed baseline slice byte-identical.
    """
    if space not in SPACES:
        raise ValueError("explicit corpus space required")
    index_of = local_group if space == "v4" else holdout_v4.local_group
    groups_of = split_groups if space == "v4" else holdout_v4.split_groups
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("finite seed required")
    if type(per_client) is not int or not 1 <= per_client <= 256:
        raise ValueError("per_client must be in 1..256")
    counts = Counter()
    rows = []
    for split in ("training", "development", "audit"):
        for group_index in groups_of(split):
            for view in (0, 1, 2):
                client = sample_client_v4(index_of(split, group_index), view, split, space=space)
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
