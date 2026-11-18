"""Basin-escape reading over committed answers (EXP-010).

EXP-009 measured both ends of the registration gap and left one explanation standing: the terminal
objective's minimum is the truth (`32/32` cases, minimiser exactly `(0, 0)`) and every committed answer
is a local minimum of that same loss, so the descent is stopping inside a basin of a *sound* loss. This
module asks the two questions that follow, without re-running the search:

1. **Is the answer's basin the one the descent chose, and is the truth's basin separated from it?**
   A declared straight line in translation from the answer to the truth is scored on the terminal
   objective; its crest gives the barrier's height (as a fraction of the answer's own gap) and where it
   sits (twice that distance is the 1-D proxy for the boundary separation).
2. **Is a different basin reachable by a modest step?** A declared ring of escape seeds around the
   answer and a bounded coordinate descent from the best of them give one escaped point per case,
   priced in the campaign's own unit - corner error in effective cells - so its reading is directly
   comparable with the `0.25` fail bar EXP-005 through EXP-009 used.

Everything is a **translation** reading: rotation and scale are held at the answer's own values, so the
module can move a basin's centre and cannot rotate or rescale it. On the mobile client, which fits
inside `0.027` cell with every box free, that is enough to ask the question; on a client whose error were
mostly rotation it would not be, and the narrative says so rather than letting the summary overreach.

No search of the campaign's kind is run here: every evaluation is a profile point of the terminal
objective, which is why the card can price its shortcut against the search's latency.
"""

from __future__ import annotations

import math

import torch

from .family_search import corners_from_parameters

# Declared line reading: 41 samples from the answer to the truth, inclusive.
LINE_SAMPLES = 41
# A crest this far above the answer's own value (as a fraction of its gap) separates the basins.
BARRIER_RATIO_MIN = 1.05
# Declared escape: eight directions at two radii, then a bounded coordinate descent.
ESCAPE_RADII_CELLS = (0.75, 1.5)
ESCAPE_DIRECTIONS = tuple((math.cos(k * math.pi / 4.0), math.sin(k * math.pi / 4.0))
                          for k in range(8))
ESCAPE_STEPS_CELLS = (0.5, 0.25, 0.125, 0.0625)
ESCAPE_SWEEPS = 2
ESCAPE_BOX_CELLS = 2.5


def corners_of(parameters, dtype=torch.float32):
    """The pixel quad of a receipt's stored parameters, rebuilt by the family's own map."""
    return corners_from_parameters(torch.tensor(parameters["centre"], dtype=dtype),
                                   torch.tensor(float(parameters["rotation_radians"]), dtype=dtype),
                                   torch.tensor(float(parameters["pixels_per_cell_u"]), dtype=dtype),
                                   torch.tensor(float(parameters["pixels_per_cell_v"]), dtype=dtype))


def offset_of(point_px, quad_px):
    """A pixel point's `(du, dv)` in the lattice of `quad_px` (V-209: one signature, one meaning).

The reading repeatedly needs "where is this point in *that* board's cells", and mixing a point with
a quad is a silent shape error; this helper takes the point and the quad explicitly.
    """
    from .family_search import implied_parameters

    centre, rotation, su, sv = implied_parameters(quad_px, dtype=torch.float64)
    delta = torch.as_tensor(point_px, dtype=torch.float64) - centre
    cos, sin = torch.cos(rotation), torch.sin(rotation)
    return (float((cos * delta[0] + sin * delta[1]) / su),
            float((-sin * delta[0] + cos * delta[1]) / (-sv)))


def line_trace(reader, centre, rotation, su, sv, answer, truth, *, samples=LINE_SAMPLES):
    """The terminal objective along the straight translation line from the answer to the truth.

    `answer` and `truth` are `(du, dv)` offsets in cells from `centre`. The trace is scored at
    `samples` equally spaced offsets, inclusive of both ends, and its reading publishes the crest, the
    barrier height as a fraction of the answer's own excess over the truth, the interior minima and
    whether the truth is the line's minimum within `1%` of that excess.
    """
    offsets = [(answer[0] + (truth[0] - answer[0]) * index / (samples - 1),
                answer[1] + (truth[1] - answer[1]) * index / (samples - 1))
               for index in range(samples)]
    values = [reader(centre, rotation, su, sv, du, dv) for du, dv in offsets]
    distances = [math.hypot(du - answer[0], dv - answer[1]) for du, dv in offsets]
    crest_index = max(range(samples), key=lambda index: values[index])
    answer_value, truth_value = values[0], values[-1]
    gap = answer_value - truth_value
    minima = sum(1 for index in range(1, samples - 1)
                 if values[index] < values[index - 1] - 1e-9 and
                 values[index] < values[index + 1] - 1e-9)
    barrier = (values[crest_index] - truth_value) / gap if gap > 1e-12 else None
    minimum = min(values)
    return {
        "samples": samples,
        "offsets_cells": [[round(du, 6), round(dv, 6)] for du, dv in offsets],
        "values": [round(value, 12) for value in values],
        "answer_value": round(answer_value, 12),
        "truth_value": round(truth_value, 12),
        "gap_positive": bool(gap > 1e-12),
        "crest_cells": round(distances[crest_index], 6),
        "boundary_separation_cells": round(2.0 * distances[crest_index], 6),
        "barrier_ratio": None if barrier is None else round(barrier, 6),
        "interior_minima": minima,
        "truth_is_line_minimum": bool(truth_value <= minimum + 0.01 * max(gap, 0.0)),
    }


def escape_seeds(centre, rotation, su, sv, answer, *, radii=ESCAPE_RADII_CELLS,
                 directions=ESCAPE_DIRECTIONS, box=ESCAPE_BOX_CELLS):
    """The declared escape ring: eight directions at each declared radius, clipped to the box."""
    seeds = []
    for radius in radii:
        for cos, sin in directions:
            du = answer[0] + radius * cos
            dv = answer[1] + radius * sin
            if math.hypot(du, dv) <= box:
                seeds.append((du, dv))
    return seeds


def descend(reader, centre, rotation, su, sv, start, *, steps=ESCAPE_STEPS_CELLS,
            sweeps=ESCAPE_SWEEPS, box=ESCAPE_BOX_CELLS):
    """Bounded coordinate descent in translation from `start`, on the declared step ladder.

    Each sweep tries `+/-` each axis at the current step and keeps an improving move; the ladder
    halves the step and repeats, so one pass costs at most `4 * sweeps` evaluations per step. The
    descent stops early on a sweep that improves nothing, which makes the escape budget a *maximum*
    rather than an expectation.
    """
    best = (start[0], start[1])
    best_value = reader(centre, rotation, su, sv, *best)
    evaluations = 1
    for step in steps:
        for _ in range(sweeps):
            improved = False
            for du, dv in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)):
                candidate = (best[0] + du, best[1] + dv)
                if math.hypot(candidate[0], candidate[1]) > box:
                    continue
                value = reader(centre, rotation, su, sv, *candidate)
                evaluations += 1
                if value < best_value - 1e-12:
                    best, best_value, improved = candidate, value, True
            if not improved:
                break
    return {"offset_cells": [round(best[0], 6), round(best[1], 6)],
            "value": round(best_value, 12),
            "evaluations": evaluations}


def escape_reading(reader, centre, rotation, su, sv, answer, truth, *, box=ESCAPE_BOX_CELLS):
    """One escape per case: the best declared ring seed, its bounded descent, and both priced.

    The returned offsets are in cells from `centre`; the caller prices them in corner errors, which is
    the campaign's own unit. `improved` is the strict question - did escaping lower the objective at
    all - and `towards_truth` says whether the escaped point is nearer the truth than the answer was.
    """
    answer_value = reader(centre, rotation, su, sv, *answer)
    seeds = escape_seeds(centre, rotation, su, sv, answer, box=box)
    scored = []
    values = []
    for du, dv in seeds:
        value = reader(centre, rotation, su, sv, du, dv)
        scored.append((value, du, dv))
        values.append(value)
    value, du, dv = min(scored)
    descended = descend(reader, centre, rotation, su, sv, (du, dv), box=box)
    escaped = descended["offset_cells"]
    answer_distance = math.hypot(truth[0] - answer[0], truth[1] - answer[1])
    escaped_distance = math.hypot(truth[0] - escaped[0], truth[1] - escaped[1])
    return {
        "answer_value": round(answer_value, 12),
        "seed_cells": [round(du, 6), round(dv, 6)],
        "seed_value": round(value, 12),
        "seed_values": [round(entry, 12) for entry in values],
        "escaped_cells": escaped,
        "escaped_value": descended["value"],
        "improved": bool(descended["value"] < answer_value - 1e-12),
        "answer_distance_cells": round(answer_distance, 6),
        "escaped_distance_cells": round(escaped_distance, 6),
        "towards_truth": bool(escaped_distance < answer_distance - 1e-12),
        "evaluations": len(seeds) + descended["evaluations"],
    }
