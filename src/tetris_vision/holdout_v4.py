"""Declared split space for the admitted v4 population (EXP-015).

``holdout.py`` is frozen by the v3 corpus drift pin (``docs/corpus-drift-pin.json`` names it in
``sources``, and ``tests/test_corpus_drift.py`` recomputes that digest), so the extended group
space for the *admitted* v4 population lives here instead of widening ``holdout.BOARD_BLOCKS``.
Nothing in this module is imported by the v3 sampler or the v3 audit, so no v3 case, pin or
receipt moves.

The v3 policy holds three axes out by construction: a disjoint board block per split, a disjoint
archetype set per split (``holdout.RESERVED_ARCHETYPES``), and - only declaratively - a
resolution band.  The first two are reused unchanged; the group space is what has to grow, because
``holdout.GROUP_SPACE`` gives training ``3,072`` groups x ``3`` views = ``9,216`` cases, and the
admitted population needs at least ``20,000``.

Declaration (``docs/OWNER_DECISIONS.md`` section 2.5, approved as D1 on 2026-11-19):

- ``GROUP_SPACE = 9216`` groups, ``3`` views, split in ``holdout-v1``'s ``75 / 18.75 / 6.25``
  board-block proportions: training ``6,912``, development ``1,728``, audit ``576``.
- Training owns ``6,912 x 3 = 20,736`` cases, which is the arithmetic the gate's kill criterion
  reads.  No run renders all of them; the gate audits a declared sample, as its card states.

The resolution axis is *partial* and is reported as such: one admitted development client is
declared wholly outside the training cell band, which is what PLAN Step 1b asks for, while the
mobile and console development clients remain inside the training band.  Reporting that as
``held`` would be a stronger claim than the pool carries, so this module never does.
"""

from dataclasses import dataclass

GROUP_SPACE = 9216
VIEWS = (0, 1, 2)
BOARD_BLOCKS = {"training": (0, 6912), "development": (6912, 8640), "audit": (8640, 9216)}
SPLITS = ("training", "development", "audit")

# The EXP-015 admission conditions, stated once so the instrument, the audit and the card cannot
# drift apart.  `docs/OWNER_DECISIONS.md` section 2.5 is the prose; these are the numbers.
TRAIN_CASES_TARGET = 20_000
TRAIN_FAMILIES_TARGET = 20
TRAIN_CELL_BAND = (10.0, 32.0)
CONTINUOUS_AXIS_MINIMUM = 8


@dataclass(frozen=True)
class Axis:
    name: str
    status: str
    detail: str

    def as_dict(self):
        return {"name": self.name, "status": self.status, "detail": self.detail}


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
    return len(split_groups(split)) * len(VIEWS)


def total_population():
    return sum(population(split) for split in SPLITS)


def proportions():
    """The declared block proportions, recomputed rather than asserted."""
    return {split: len(split_groups(split)) / GROUP_SPACE for split in SPLITS}


def resolution_axis(train_bands, heldout_bands):
    """Report the resolution holdout honestly: ``held``, ``partial`` or ``unheld``.

    Unlike ``holdout.resolution_axis``, a single out-of-band held-out client is not called a held
    axis.  PLAN Step 1b asks for one admitted client outside the training band; the axis is held
    only when no held-out band overlaps training's.
    """
    if not train_bands or not heldout_bands:
        raise ValueError("both a training band and a held-out band are required")
    low = min(band[0] for band in train_bands)
    high = max(band[1] for band in train_bands)
    outside = [band for band in heldout_bands if band[1] < low or band[0] > high]
    detail = (f"training {low:.2f}-{high:.2f} px; held-out {[round(band[0], 2) for band in heldout_bands]} px; "
              f"{len(outside)} of {len(heldout_bands)} wholly outside")
    if len(outside) == len(heldout_bands):
        return Axis("resolution", "held", detail)
    if outside:
        return Axis("resolution", "partial", detail)
    return Axis("resolution", "unheld", detail)


def cell_band(client):
    """One client's declared cell band in saved-capture pixels, from its own geometry."""
    from .render_v4 import declared_effective_cell

    return (declared_effective_cell(client), declared_effective_cell(client))


def declaration(train_clients, heldout_clients):
    """The EXP-015 admission arithmetic, computed rather than asserted.

    ``heldout_clients`` is the development split, because the card's resolution condition names an
    admitted *development* client.  Bands come from each client's own declared geometry, so this
    needs no render and no model.
    """
    if not train_clients:
        raise ValueError("a training pool is required")
    train_bands = tuple(cell_band(client) for client in train_clients)
    heldout_bands = tuple(cell_band(client) for client in heldout_clients)
    train_cases = population("training")
    training_families = len({client.family for client in train_clients})
    resolution = resolution_axis(train_bands, heldout_bands)
    outside = [client.name for client, band in zip(heldout_clients, heldout_bands)
               if band[0] > TRAIN_CELL_BAND[1] or band[1] < TRAIN_CELL_BAND[0]]
    conditions = {
        "training_cases_at_least_target": train_cases >= TRAIN_CASES_TARGET,
        "training_families_at_least_target": len(train_clients) >= TRAIN_FAMILIES_TARGET,
        "heldout_client_outside_training_band": resolution.status in {"held", "partial"},
        "within_declared_resolution_bands": all(
            band[0] >= TRAIN_CELL_BAND[0] and band[1] <= TRAIN_CELL_BAND[1]
            for band in train_bands),
    }
    return {
        "group_space": GROUP_SPACE,
        "views": list(VIEWS),
        "blocks": {split: list(block) for split, block in BOARD_BLOCKS.items()},
        "proportions": {split: round(value, 4) for split, value in proportions().items()},
        "training_groups": len(split_groups("training")),
        "training_cases": train_cases,
        "training_cases_target": TRAIN_CASES_TARGET,
        "training_configs": len(train_clients),
        "training_families": training_families,
        "training_families_target": TRAIN_FAMILIES_TARGET,
        "training_band": [round(min(band[0] for band in train_bands), 4),
                          round(max(band[1] for band in train_bands), 4)],
        "development_band": [round(min(band[0] for band in heldout_bands), 4),
                             round(max(band[1] for band in heldout_bands), 4)],
        "development_bands": {client.name: round(band[0], 4)
                              for client, band in zip(heldout_clients, heldout_bands)},
        "out_of_band_clients": outside,
        "resolution": resolution.as_dict(),
        "conditions": conditions,
        "admitted": all(conditions.values()),
    }
