"""Declared split holdouts: which generator axes a split may not share.

``docs/PLAN.md`` Step 1a. The v3 split holds out *clients* only. Every split draws the same
``group_index`` range, so each group carries the same stack archetype, queue length and layout
variant in every split, and the training clients' cell bands cover every admitted client's band.
A held-out client therefore differs in appearance, not in the structure a reader must recover.

This module declares the three axes the release claim needs and reports each one as ``held`` or
``unheld`` from committed constants rather than by assertion:

- **board** - each split owns a disjoint block of the group space, so no case in one split is
  another split's board with a different noise draw. This is case-level disjointness, not a
  distributional holdout: all blocks are drawn from the same play simulator.
- **archetype** - each split owns a disjoint set of stack archetypes, so the training mix never
  plays the reserved structural policies. This is the distributional holdout.
- **resolution** - no held-out client's cell band may overlap the training band. It is reported,
  measured, and on the committed pool it is **unheld**: the training clients span ``10``-``32`` px
  contiguously, so no admitted client reaches a cell size the training mix cannot produce.

No generator is imported here. The archetype universe and the cell bands are arguments, which
keeps this a policy layer: ``tests/test_corpus_audit.py`` requires the generation modules to be
imported only by the sampler.
"""

from dataclasses import dataclass

V3 = "v3"
HOLDOUT = "holdout-v1"
POLICIES = (V3, HOLDOUT)

GROUP_SPACE = 4096
VIEWS = (0, 1, 2)
BOARD_BLOCKS = {"training": (0, 3072), "development": (3072, 3840), "audit": (3840, 4096)}

# Reserved by the structural policy each one dominates, not by any measured result: reserved
# columns (`four_wide`), height asymmetry (`tower`), a strong bumpiness penalty (`parity`) and a
# rotation-only pocket (`tspin`). Declared before any run of the policy, so the choice cannot be
# a selection effect.
RESERVED_ARCHETYPES = {"training": (), "development": ("four_wide", "tower"),
                       "audit": ("parity", "tspin")}
SPLITS = ("training", "development", "audit")


@dataclass(frozen=True)
class Axis:
    name: str
    status: str
    detail: str

    def as_dict(self):
        return {"name": self.name, "status": self.status, "detail": self.detail}


def validate_policy(policy):
    if policy not in POLICIES:
        raise ValueError("explicit holdout policy required")
    return policy


def board_block(split):
    if split not in BOARD_BLOCKS:
        raise ValueError("explicit corpus split required")
    return BOARD_BLOCKS[split]


def split_groups(split):
    start, stop = board_block(split)
    return range(start, stop)


def local_group(split, group_index):
    """The split-local index of a group; the global index must sit inside the split's block."""
    start, stop = board_block(split)
    if type(group_index) is not int or not start <= group_index < stop:
        raise ValueError(f"{split} owns groups {start}..{stop - 1}, not {group_index}")
    return group_index - start


def population(split):
    """Cases a split owns: every group in its block at every view."""
    return len(split_groups(split)) * len(VIEWS)


def total_population():
    return sum(population(split) for split in SPLITS)


def reserved_owner(archetype):
    owners = [split for split, reserved in RESERVED_ARCHETYPES.items()
              if archetype in reserved]
    if len(owners) != 1:
        raise ValueError(f"{archetype} is reserved by {len(owners)} splits; exactly one is required")
    return owners[0]


def validate_declaration(universe):
    """Refuse a declaration that is ambiguous or names an archetype the generator lacks."""
    missing = set().union(*RESERVED_ARCHETYPES.values()).difference(universe)
    if missing:
        raise ValueError(f"reserved archetypes absent from the universe: {sorted(missing)}")
    for archetype in set().union(*RESERVED_ARCHETYPES.values()):
        reserved_owner(archetype)
    spans = _spans()
    for start, stop, split in spans:
        if start >= stop:
            raise ValueError(f"{split} owns an empty group block")
    for (_, stop, left), (other_start, _, right) in zip(spans, spans[1:]):
        if other_start < stop:
            raise ValueError(f"{left} and {right} group blocks overlap")


def archetypes_for(split, universe):
    """The archetypes a split may play: training excludes every reserved one."""
    board_block(split)
    reserved = set().union(*RESERVED_ARCHETYPES.values())
    if split == "training":
        return tuple(archetype for archetype in universe if archetype not in reserved)
    owned = set(RESERVED_ARCHETYPES[split])
    return tuple(archetype for archetype in universe if archetype in owned)


def archetype_for(split, universe, group_index, view):
    pool = archetypes_for(split, universe)
    return pool[(local_group(split, group_index) * 3 + view) % len(pool)]


def cell_bands(clients):
    """Each client's declared cell-size band ``(low, high)`` in render pixels."""
    return tuple((min(client.cells), max(client.cells)) for client in clients)


def resolution_axis(train_bands, heldout_bands):
    if not train_bands or not heldout_bands:
        raise ValueError("both a training band and a held-out band are required")
    low = min(band[0] for band in train_bands)
    high = max(band[1] for band in train_bands)
    outside = [band for band in heldout_bands if band[1] < low or band[0] > high]
    if len(outside) == len(heldout_bands):
        return Axis("resolution", "held",
                    f"every held-out band {list(heldout_bands)} lies outside training's "
                    f"{low}-{high} px")
    return Axis("resolution", "unheld",
                f"held-out bands {list(heldout_bands)} overlap training's {low}-{high} px; "
                f"no admitted client reaches a cell size the training mix cannot produce")


def _spans(splits=SPLITS):
    return sorted((start, stop, split) for split in splits
                  for start, stop in (board_block(split),))


def board_axis(splits=SPLITS):
    spans = _spans(splits)
    disjoint = all(right_start >= left_stop
                   for (_, left_stop, _), (right_start, _, _) in zip(spans, spans[1:]))
    detail = "; ".join(f"{split} {start}..{stop - 1}" for start, stop, split in spans)
    return Axis("board", "held" if disjoint else "unheld", detail)


def archetype_axis(universe, splits=SPLITS):
    owners = {}
    for split in splits:
        for archetype in archetypes_for(split, universe):
            owners.setdefault(archetype, set()).add(split)
    shared = sorted(archetype for archetype, splits_of in owners.items() if len(splits_of) > 1)
    detail = (f"training plays {len(archetypes_for('training', universe))} of "
              f"{len(universe)}; reserved "
              f"{ {split: list(RESERVED_ARCHETYPES[split]) for split in splits} }")
    if shared:
        return Axis("archetype", "unheld", f"{shared} appear in more than one split; {detail}")
    return Axis("archetype", "held", detail)


def axes(universe, train_bands, heldout_bands, splits=SPLITS):
    return {axis.name: axis.as_dict() for axis in (
        board_axis(splits), archetype_axis(universe, splits),
        resolution_axis(train_bands, heldout_bands))}


def leakage(rows):
    """Ownership defects in observed ``(split, group_index, archetype, client)`` rows.

    Empty means the observed rows honour the declaration. A group may not appear in two splits,
    and an archetype may not be played by two splits - so a sampler that ignores the policy is
    caught from its own output rather than from reading its source.
    """
    defects = []
    seen = {}
    for split, group_index, archetype, client in rows:
        previous = seen.setdefault(group_index, split)
        if previous != split:
            defects.append(f"group {group_index} appears in {previous} and {split}")
    owners = {}
    for split, _, archetype, _ in rows:
        owners.setdefault(archetype, set()).add(split)
    for archetype, splits_of in sorted(owners.items()):
        if len(splits_of) > 1:
            defects.append(f"archetype {archetype} appears in {sorted(splits_of)}")
    return defects
