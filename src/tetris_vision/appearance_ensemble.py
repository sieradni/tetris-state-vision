"""Template appearance ensemble (EXP-014): is the aliased client's ridge a draw artefact?

Thirteen experiments in this campaign compared each capture against **one** appearance draw of the
truth state - the declared `EXP-003` re-render seed. That single draw is a sample from the client's
render distribution, and on `heldout_handheld_1bit` the residual at the *correct* geometry is
`0.009156` against a `0.096` start-to-truth contrast (EXP-007), so a few percent of the objective is
appearance the two draws do not share. EXP-010 then measured a ridge of `2.274` between the committed
answer and the truth on that client, and every search-side instrument (escape ring, wider ring,
multi-start sweep, two-raster gate) has failed to cross it.

Two explanations fit those numbers and this module separates them without a search:

* the ridge is **draw noise** - a different appearance draw would give a different landscape, and the
  mean over draws is a lower-variance estimator of the same quantity; or
* the ridge is **state-independent** - the client's own rendering pattern produces the same landscape
  whatever the draw, in which case no estimator over appearance draws can move it.

The estimator is the mean of `K` independent draws of the truth state's appearance, with **identical
geometry** (every draw reproduces the capture's cell size, so the lattice, layout and canvas are the
same; only the renderer's stochastic detail differs). It is a Monte-Carlo estimate of
`E[appearance | state]`, not a hand-built statistic: nothing is fitted, nothing reads the truth, and
`K = 1` is bit-identical to the campaign's published single-draw instrument, which is this
experiment's control.

Why the mean is the right estimator, stated before any measurement: the capture is itself one draw
from the same distribution, so the expected squared difference between the capture and a template
falls as the template's own draw variance is removed, and the mean of `K` draws removes `1 - 1/K` of
it. A cell edge is identical in every draw, so averaging cannot move an edge; it can only attenuate
what the draws disagree about.
"""

from __future__ import annotations

import random
import statistics

import torch

# Declared ensemble sizes. Nested by construction - the `K = 2` template is the mean of the first two
# draws of the `K = 4` template - so the receipt publishes one scaling curve, not four unrelated runs.
ENSEMBLE_SIZES = (1, 2, 4, 8)
# The declared scan for draws that reproduce the capture's cell size. `EXP-003` scanned 256 offsets
# for its single seed and found one about one time in the client's cell range, so 4,096 offsets hold
# roughly a hundred matches at the widest declared range; the ensemble refuses rather than shortening
# itself when the scan cannot fill it.
DRAW_SCAN = 4096


def draw_seeds(base_seed, client, cell, *, size=ENSEMBLE_SIZES[-1], scan=DRAW_SCAN):
    """The declared ensemble's draw seeds, in ascending offset order from the same base.

    The first element is `EXP-003`'s own declared re-render seed (the first offset whose cell-size
    draw equals the capture's), so `K = 1` reproduces the published instrument exactly. Every later
    element is the next offset whose cell-size draw is the same, which is what makes the extra draws
    differ only in the renderer's stochastic detail: cell size, icon size, layout and canvas are
    functions of the cell size alone.
    """
    seeds = []
    for offset in range(scan):
        candidate = base_seed + offset
        if random.Random(candidate).randint(*client.cells) == cell:
            seeds.append((candidate, offset))
            if len(seeds) >= size:
                return seeds
    raise ValueError(f"only {len(seeds)} of {size} declared draws reproduce cell size {cell} "
                     f"within {scan} offsets; the ensemble is refused rather than truncated")


def ensemble(templates):
    """The mean appearance over independent draws, element-wise.

    The draws share their geometry by construction, so the mean is a raster of the same shape and a
    cell edge stays where every draw put it. Order does not matter - the mean is symmetric - which is
    asserted in the contracts rather than assumed.
    """
    if not templates:
        raise ValueError("an ensemble needs at least one draw")
    shapes = {tuple(template.shape) for template in templates}
    if len(shapes) != 1:
        raise ValueError(f"the draws do not share a raster shape: {sorted(shapes)}")
    stacked = torch.stack([template.to(torch.float64) for template in templates])
    return stacked.mean(dim=0).to(templates[0].dtype)


def nested_ensembles(templates, sizes=ENSEMBLE_SIZES):
    """One mean per declared size, each taken over the *first* `k` draws of the same list."""
    found = {}
    for size in sizes:
        if size > len(templates):
            raise ValueError(f"size {size} exceeds the {len(templates)} draws available")
        found[int(size)] = ensemble(templates[:int(size)])
    return found


def spread(values):
    """Location, scale and range of a list of readings, with a coefficient of variation.

    `coefficient_of_variation` is `None` when the mean is not positive: a zero mean makes the ratio
    undefined, and inventing a number for it would hide an all-zero reading.
    """
    numbers = [float(value) for value in values]
    if not numbers:
        raise ValueError("spread needs at least one value")
    mean = statistics.fmean(numbers)
    deviation = statistics.stdev(numbers) if len(numbers) > 1 else 0.0
    return {
        "count": len(numbers),
        "mean": round(mean, 12),
        "stdev": round(deviation, 12),
        "minimum": round(min(numbers), 12),
        "maximum": round(max(numbers), 12),
        "range": round(max(numbers) - min(numbers), 12),
        "coefficient_of_variation": (round(deviation / mean, 12) if mean > 0 else None),
    }
