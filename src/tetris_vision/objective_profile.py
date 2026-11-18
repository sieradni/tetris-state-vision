"""Sub-cell profile of the terminal matched objective (EXP-009).

EXP-008 measured that every case of the shared draw ends at a worse objective value than the truth's
(`1-bit` `5.13x`, mobile `2.51x`, custom-skin `1.25x`) and that the aliased client's answers are a
consistent `1.03`-`1.36`-cell displacement. Two explanations remain, and they are the ones this module
puts a measurement under:

* the **objective**'s own minimum is displaced from truth, in the answers' direction and by their
  amount - in which case no search of this loss can pass on that client; or
* the loss is sound and the **answers** already sit at local minima of it - the descent is lost
  between basins.

Both are measured with the same instrument: the terminal matched objective (`0.125` cell softening,
per-channel gain/bias fitted at every point) evaluated on a declared grid of sub-cell translations
around a centre, then refined by ternary search on each axis. Rotation and scale are held at the
centre's own values, so the profile is **translation-only**: it can say whether the objective prefers
the same *place* and cannot attribute an answer's error to rotation or scale. The card states that
limit before the run.

The truth-centred profile is defined through the truth, so it is an instrument reading like EXP-008's
path reading; the answer-centred profile is not. Neither is an inference path and neither feeds a
search.
"""

from __future__ import annotations

import math

import torch

from .appearance_match import matched_error, soften
from .blur_continuation import SIGMA_SCHEDULE_CELLS, sigma_samples
from .family_search import (_level_rasters, corners_from_parameters, frame_of,
                            implied_parameters)
from .refine import apply_homography

# The objective the EXP-008 search ends on: the finest level's declared sigma, `0.125` cell.
TERMINAL_SIGMA_CELLS = SIGMA_SCHEDULE_CELLS[-1]
# Declared grids: (points, spacing in cells, extent in cells).
TRUTH_PROFILE = {"points": 13, "step": 0.25, "extent": 1.5}
ANSWER_PROFILE = {"points": 9, "step": 0.125, "extent": 0.5}
# Declared refinement: ternary search per axis, stopping at this resolution.
REFINE_STEPS = 4
REFINE_RESOLUTION = 0.01
# A minimiser this close to the declared extent is a lower bound, not a measurement.
EDGE_TOLERANCE = 1e-6


def offset_px(rotation, su, sv, du, dv):
    """The image-space translation for a lattice offset `(du, dv)` in cells.

    The family maps lattice offsets through the same rotation and scale as the corners, so a
    displacement along the board's own `u`/`v` axes is not a displacement along the image axes.
    """
    # The family's map is `R @ diag(su, -sv)`: `v` points up the board while image rows grow
    # downward, so the v column carries the flip as well as the scale.
    cos, sin = torch.cos(rotation), torch.sin(rotation)
    matrix = torch.stack((torch.stack((cos * su, sin * sv)),
                          torch.stack((sin * su, -cos * sv))))
    return matrix @ torch.stack((torch.as_tensor(float(du), dtype=su.dtype),
                                 torch.as_tensor(float(dv), dtype=su.dtype)))


def offset_cells(found_corners_px, truth_corners_px):
    """The found answer's centre offset from truth, in cells along truth's own `u`/`v` axes."""
    centre0, rotation0, su0, sv0 = implied_parameters(truth_corners_px, dtype=torch.float64)
    centre1, _, _, _ = implied_parameters(found_corners_px, dtype=torch.float64)
    delta = centre1 - centre0
    cos, sin = torch.cos(rotation0), torch.sin(rotation0)
    u = (cos * delta[0] + sin * delta[1]) / su0
    v = (-sin * delta[0] + cos * delta[1]) / (-sv0)
    return float(u), float(v)


def cosine(first, second):
    """The cosine between two offsets, `0.0` when either has no magnitude."""
    a = math.hypot(*first)
    b = math.hypot(*second)
    if a <= 1e-9 or b <= 1e-9:
        return 0.0
    return float((first[0] * second[0] + first[1] * second[1]) / (a * b))


class TerminalObjective:
    """The terminal matched objective, evaluated at a lattice offset from a centre."""

    def __init__(self, capture, template):
        self.grid, self.board, filtered, pixels, valid = _level_rasters(capture, template, 1)
        self.sigma = sigma_samples(1, TERMINAL_SIGMA_CELLS)
        self.target = soften(filtered, self.sigma).detach()
        self.sample = pixels * valid
        self.image_size = (capture.size[0], capture.size[1])
        self.evaluations = 0

    def __call__(self, centre, rotation, su, sv, du=0.0, dv=0.0):
        moved = centre + offset_px(rotation, su, sv, du, dv)
        quad = corners_from_parameters(moved, rotation, su, sv)
        frame = frame_of(quad, self.image_size)
        points = apply_homography(frame, self.grid.reshape(-1, 2)).reshape(*self.grid.shape[:2], 2)
        sampling = (2 * points - 1).unsqueeze(0)
        sampled = torch.nn.functional.grid_sample(self.sample, sampling, mode="bilinear",
                                                  padding_mode="zeros", align_corners=False)
        with torch.no_grad():
            value, _, _ = matched_error(sampled, self.target, self.board, self.sigma,
                                        softened_target=self.target)
        self.evaluations += 1
        return float(value)


def _grid_offsets(points, step, extent):
    axis = [-extent + index * step for index in range(points)]
    if abs(axis[-1] - extent) > 1e-9:
        raise ValueError("the declared grid must be symmetric around its centre")
    return axis


def _refine(evaluate, best, low, high):
    """Ternary search on one axis inside the bracket the grid minimum left."""
    for _ in range(REFINE_STEPS):
        if high - low <= REFINE_RESOLUTION:
            break
        third = (high - low) / 3.0
        lower, upper = low + third, high - third
        if evaluate(lower) <= evaluate(upper):
            high, best = upper, lower
        else:
            low, best = lower, upper
    return best


def profile(reader, centre, rotation, su, sv, *, points=None, step=None, extent=None):
    """The declared translation profile of the terminal objective around one centre."""
    points = TRUTH_PROFILE["points"] if points is None else points
    step = TRUTH_PROFILE["step"] if step is None else step
    extent = TRUTH_PROFILE["extent"] if extent is None else extent
    axis = _grid_offsets(points, step, extent)
    centre_value = reader(centre, rotation, su, sv)
    values = [[reader(centre, rotation, su, sv, du, dv) for du in axis] for dv in axis]
    flat = [(row, column) for row in range(points) for column in range(points)]
    row, column = min(flat, key=lambda cell: values[cell[0]][cell[1]])
    best = (axis[column], axis[row])
    best_value = values[row][column]
    low_u, high_u = best[0] - step, best[0] + step
    best_u = _refine(lambda value: reader(centre, rotation, su, sv, value, best[1]),
                     best[0], max(low_u, -extent), min(high_u, extent))
    low_v, high_v = best[1] - step, best[1] + step
    best_v = _refine(lambda value: reader(centre, rotation, su, sv, best_u, value),
                     best[1], max(low_v, -extent), min(high_v, extent))
    refined_value = reader(centre, rotation, su, sv, best_u, best_v)
    if refined_value < best_value:
        best_value = refined_value
    else:
        best_u, best_v = best
    edge = (abs(best_u) >= extent - EDGE_TOLERANCE) or (abs(best_v) >= extent - EDGE_TOLERANCE)
    return {
        "points": points,
        "step_cells": step,
        "extent_cells": extent,
        "offsets_cells": axis,
        "values": values,
        "centre_value": round(centre_value, 12),
        "minimum": round(best_value, 12),
        "minimiser_cells": [round(best_u, 6), round(best_v, 6)],
        "dip": round(centre_value - best_value, 12),
        "edge": bool(edge),
        "evaluations": reader.evaluations,
    }
