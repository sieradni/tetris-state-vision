"""EXP-011's stronger escape over EXP-008's committed answers (declared, translation only).

EXP-010 measured a real ridge on the aliased client - barrier ratio `2.274` in `11/12` cases, mean
boundary separation `1.20` cell - and its declared escape ring (`0.75`, `1.5` cell) crossed only
`0.199` cell of a `1.254`-cell gap, reaching the `0.25` bar in `5/12` cases. The branch the card
declared is a **stronger escape over the same committed answers**: the same eight directions at wider
radii (`2.0` and `2.5` cell), the same halving descent ladder, a box wide enough to hold the ring,
profile-only and with no search.

This module *wraps* `basin_escape` rather than changing it: EXP-010's instrument stays frozen and its
receipt keeps describing the code that produced it. The only new readings are the declared ring and
whether the escaped point ended up past the ridge crest measured on the answer-to-truth line, which is
what "reached the far side" means in this campaign's units.
"""

from __future__ import annotations

import math

from .basin_escape import (ESCAPE_STEPS_CELLS, ESCAPE_SWEEPS, descend, escape_seeds,
                           line_trace)

# The declared ring: eight directions at two radii, wider than EXP-010's (0.75, 1.5) ring.
RING_RADII_CELLS = (2.0, 2.5)
# The box must admit the wide ring, so it is half a cell beyond its outer radius.
ESCAPE_BOX_CELLS = 3.5
# A point is past the ridge when it is nearer the truth than the crest is.
CROSSED_TOLERANCE_CELLS = 0.0


def stronger_seeds(answer, *, radii=RING_RADII_CELLS, box=ESCAPE_BOX_CELLS):
    """The declared wide ring around the answer."""
    return escape_seeds(None, None, None, None, answer, radii=radii, box=box)


def stronger_escape(reader, centre, rotation, su, sv, answer, truth, *, crest_cells,
                    radii=RING_RADII_CELLS, box=ESCAPE_BOX_CELLS,
                    steps=ESCAPE_STEPS_CELLS, sweeps=ESCAPE_SWEEPS):
    """One escape per case with the wide ring, plus the declared "past the crest" reading.

    `crest_cells` is the answer-to-truth line reading's crest distance, so `crossed_crest` is a
    statement about the same line the barrier was measured on: the escaped point is nearer the truth
    than the ridge was. It is `None` when the line reading had no positive gap to measure.
    """
    answer_value = reader(centre, rotation, su, sv, *answer)
    seeds = stronger_seeds(answer, radii=radii, box=box)
    scored = []
    for du, dv in seeds:
        scored.append((reader(centre, rotation, su, sv, du, dv), du, dv))
    value, du, dv = min(scored)
    descended = descend(reader, centre, rotation, su, sv, (du, dv), steps=steps, sweeps=sweeps,
                        box=box)
    escaped = descended["offset_cells"]
    answer_distance = math.hypot(truth[0] - answer[0], truth[1] - answer[1])
    escaped_distance = math.hypot(truth[0] - escaped[0], truth[1] - escaped[1])
    return {
        "answer_value": round(answer_value, 12),
        "radii_cells": list(radii),
        "box_cells": box,
        "seed_count": len(seeds),
        "seed_cells": [round(du, 6), round(dv, 6)],
        "seed_value": round(value, 12),
        "seed_values": [round(entry[0], 12) for entry in scored],
        "escaped_cells": escaped,
        "escaped_value": descended["value"],
        "improved": bool(descended["value"] < answer_value - 1e-12),
        "answer_distance_cells": round(answer_distance, 6),
        "escaped_distance_cells": round(escaped_distance, 6),
        "towards_truth": bool(escaped_distance < answer_distance - 1e-12),
        "crest_cells": None if crest_cells is None else round(float(crest_cells), 6),
        "crossed_crest": (None if crest_cells is None else
                          bool(escaped_distance < float(crest_cells) -
                               CROSSED_TOLERANCE_CELLS)),
        "evaluations": len(seeds) + descended["evaluations"],
    }


def line_with_crest(reader, centre, rotation, su, sv, answer, truth):
    """The answer-to-truth line reading, kept so the crest and barrier stay comparable."""
    return line_trace(reader, centre, rotation, su, sv, answer, truth)
