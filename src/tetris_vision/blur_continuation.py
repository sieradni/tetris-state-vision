"""Blur-continuation family search and path-roughness reading (EXP-008).

EXP-006's family search failed all twelve `heldout_handheld_1bit` cases. EXP-007 removed the
independently drawn template as the cause: compensating it halved that client's residual at the
correct geometry (`0.020441` -> `0.009156`) and doubled the objective's truth/start contrast
(`0.096` against `0.191`), and the search still finished `0.7`-`3.5` cells out. What survives is the
*roughness* of the objective between basins: a 1-bit client's pixels flip discretely as cell
membership changes, so the loss a descent sees is not a smooth function of the five parameters at
the step scale it uses.

This module carries the two readings that card pre-registers:

* `path_reading` - the search-free **roughness/barrier** measurement: the EXP-003 residual along the
  declared straight line from the start's implied parameters to the truth's, sampled at declared
  fractions, with its interior minima, its barrier ratio and whether the truth is the path's minimum.
  It is defined through the truth, so it is an instrument reading, never an inference path.
* `search` - the same five-parameter descent as EXP-007 on the **continued** objective: the softening
  sigma is a declared function of the pyramid level, `1.0, 0.5, 0.25, 0.125` cell at levels
  `16, 8, 4, 1`. The finest level's `0.125` cell is exactly EXP-007's fixed `1.0` canonical pixel,
  so the terminal objective is identical and any difference is the continuation's.

`family_search` (EXP-006) and `appearance_match` (EXP-007) are frozen instruments whose receipts pin
their source hashes, so this module imports their declared schedule, family parameterisation, level
rasters, softening and photometric fit instead of editing them.
"""

from __future__ import annotations

import math

import torch

from .appearance_match import GAIN_BOUNDS, matched_error, soften
from .family_search import (CENTRE_BOX_CELLS, LEVELS, ROTATION_BOX_DEGREES,
                            ROTATION_RATE_OF_CENTRE, ROTATION_SCAN_DEGREES, SCALE_BOX_FACTOR,
                            SCALE_RATE_OF_CENTRE, SCALE_SEEDS, SIEVE_PORTIONS, _level_rasters,
                            corners_from_parameters, frame_of, implied_parameters)
from .refine import CANONICAL_PIXELS_PER_CELL, apply_homography

# Declared continuation schedule, in cells, aligned with `family_search.LEVELS` (16, 8, 4, 1).
# The finest entry is EXP-007's fixed `1.0` canonical pixel expressed in cells (`1/8`), so the last
# level optimises the very objective EXP-007 optimised.
SIGMA_SCHEDULE_CELLS = (1.0, 0.5, 0.25, 0.125)
# The path reading's declared sampling: 0, 1/40, ..., 1 - inclusive of both ends.
PATH_SAMPLES = 41
# A minimum must be a strict interior minimum by this much, so float round-off in a flat stretch is
# not counted as a basin.
PATH_MINIMUM_EPS = 1e-9
# The truth counts as the path's minimum when nothing beats it by more than this fraction of the
# start-to-truth gap: a sample that wins by less than a hundredth of the gap is the same basin, not a
# different one. Declared before the run, and applied identically to every case and client.
PATH_TRUTH_TOLERANCE = 0.01


def sigma_samples(decimation, sigma_cells):
    """The declared sigma in samples at a pyramid level, from the schedule in cell units."""
    return float(sigma_cells) * CANONICAL_PIXELS_PER_CELL / float(decimation)


def _schedule_map(levels, sigmas):
    if len(levels) != len(sigmas):
        raise ValueError("one declared sigma per pyramid level is required")
    return {int(level[0]): float(sigma) for level, sigma in zip(levels, sigmas)}


def truth_is_path_minimum(values, tolerance=PATH_TRUTH_TOLERANCE):
    """Whether the path's last (truth) sample is its minimum within the declared tolerance."""
    gap = values[0] - values[-1]
    if gap <= PATH_MINIMUM_EPS:
        return False
    return bool(min(values) >= values[-1] - tolerance * gap)


def path_reading(capture, template, start_corners_px, truth_corners_px, samples=PATH_SAMPLES):
    """The search-free roughness reading along the declared start -> truth path.

    Returns the residual trace, the interior minima, the barrier ratio and whether the truth is the
    path minimum. The barrier is undefined when the start is not above the truth on this path
    (`gap_positive` false, `barrier` None); the summary counts those cases instead of inventing a
    number for them, which the card states before the run.
    """
    from .quad_refine import warp
    from .render_compare import residual

    if samples < 3:
        raise ValueError("at least three path samples are required")
    width, height = capture.size
    centre0, rotation0, su0, sv0 = implied_parameters(start_corners_px, dtype=torch.float32)
    centre1, rotation1, su1, sv1 = implied_parameters(truth_corners_px, dtype=torch.float32)
    log0 = torch.log(torch.stack((su0, sv0)))
    log1 = torch.log(torch.stack((su1, sv1)))
    values = []
    for index in range(samples):
        fraction = index / (samples - 1)
        centre = centre0 + fraction * (centre1 - centre0)
        rotation = rotation0 + fraction * (rotation1 - rotation0)
        log_scale = log0 + fraction * (log1 - log0)
        scales = torch.exp(log_scale)
        quad = corners_from_parameters(centre, rotation, scales[0], scales[1])
        values.append(residual(warp(capture, frame_of(quad, (width, height))), template))
    minima = [index for index in range(1, samples - 1)
              if values[index] < values[index - 1] - PATH_MINIMUM_EPS and
              values[index] < values[index + 1] - PATH_MINIMUM_EPS]
    gap = values[0] - values[-1]
    barrier = ((max(values) - values[-1]) / gap) if gap > PATH_MINIMUM_EPS else None
    truth_minimum = truth_is_path_minimum(values)
    return {
        "residual": [round(value, 12) for value in values],
        "minima": len(minima),
        "minima_at": minima,
        "barrier": None if barrier is None else round(barrier, 6),
        "gap_positive": bool(gap > PATH_MINIMUM_EPS),
        "truth_is_path_minimum": truth_minimum,
        "truth_minimum_index": int(values.index(min(values))),
        "samples": samples,
    }


def search(capture, start_corners_px, template, *, levels=LEVELS, sigmas=SIGMA_SCHEDULE_CELLS,
           centre_box=CENTRE_BOX_CELLS, rotation_box=ROTATION_BOX_DEGREES,
           scale_box_factor=SCALE_BOX_FACTOR, sieve=SIEVE_PORTIONS):
    """EXP-006's descent on the blur-continued matched-appearance objective."""
    image_size = (capture.size[0], capture.size[1])
    centre0, rotation0, su0, sv0 = implied_parameters(start_corners_px, dtype=torch.float32)
    cell0 = float((su0 + sv0) / 2)
    limit = torch.log(torch.stack((su0, sv0)))
    spread = math.log(scale_box_factor)
    schedule = _schedule_map(levels, sigmas)
    rasters = {level[0]: _level_rasters(capture, template, level[0]) for level in levels}
    with torch.no_grad():
        # The template is fixed for the whole search: one declared pass per level, at that level's
        # declared sigma. The sampled hypothesis is softened per step at the same sigma.
        softened = {decimation: soften(filtered, sigma_samples(decimation, schedule[decimation]))
                    .detach()
                    for decimation, (_, _, filtered, _, _) in rasters.items()}

    def loss_at(centre, rotation, log_scale, decimation):
        grid, board, filtered, pixels_d, valid_d = rasters[decimation]
        scales = torch.exp(log_scale)
        quad = corners_from_parameters(centre, rotation, scales[0], scales[1])
        frame = frame_of(quad, image_size)
        points = apply_homography(frame, grid.reshape(-1, 2)).reshape(*grid.shape[:2], 2)
        sampling = (2 * points - 1).unsqueeze(0)
        sampled = torch.nn.functional.grid_sample(pixels_d * valid_d, sampling, mode="bilinear",
                                                  padding_mode="zeros", align_corners=False)
        return matched_error(sampled, filtered, board,
                             sigma_samples(decimation, schedule[decimation]),
                             softened_target=softened[decimation])

    def descend(state, levels_to_run, trace, step):
        centre, rotation, log_scale = state
        centre = centre.clone().requires_grad_(True)
        rotation = rotation.clone().requires_grad_(True)
        log_scale = log_scale.clone().requires_grad_(True)
        for decimation, steps, centre_lr in levels_to_run:
            optimizer = torch.optim.Adam([
                {"params": [centre], "lr": centre_lr},
                {"params": [rotation], "lr": centre_lr * ROTATION_RATE_OF_CENTRE},
                {"params": [log_scale], "lr": centre_lr * SCALE_RATE_OF_CENTRE},
            ])
            for _ in range(steps):
                optimizer.zero_grad()
                loss = loss_at(centre, rotation, log_scale, decimation)[0]
                loss.backward()
                optimizer.step()
                step += 1
                with torch.no_grad():
                    centre.clamp_(centre0 - centre_box * cell0, centre0 + centre_box * cell0)
                    rotation.clamp_(rotation0 - math.radians(rotation_box),
                                    rotation0 + math.radians(rotation_box))
                    log_scale.clamp_(limit - spread, limit + spread)
                    if decimation == 1 and step % 10 == 0:
                        trace.append({"step": step, "level": decimation,
                                      "sigma_cells": schedule[decimation],
                                      "residual": round(float(loss), 12)})
        return (centre.detach().clone(), rotation.detach().clone(),
                log_scale.detach().clone()), step

    coarse_levels = levels[:len(levels) - sieve] if sieve else levels
    fine_levels = levels[len(levels) - sieve:] if sieve else []
    sieved, step = [], 0
    for centre, rotation, log_scale, degrees, factor in _seeds(centre0, rotation0, limit):
        state, step = descend((centre, rotation, log_scale), coarse_levels, [], step)
        with torch.no_grad():
            value = float(loss_at(*state, fine_levels[0][0] if fine_levels else levels[-1][0])[0])
        sieved.append({"degrees": degrees, "scale_factor": factor, "residual": round(value, 12),
                       "state": state})
    sieved.sort(key=lambda entry: entry["residual"])
    winners = sieved[:max(1, sieve)]
    trace, best = [], None
    for entry in winners:
        state, step = descend(entry["state"], fine_levels, trace, step)
        with torch.no_grad():
            loss, gain, bias = loss_at(*state, 1)
        if best is None or float(loss) < best[0]:
            best = (float(loss), state, entry, gain, bias)
    measured, (centre, rotation, log_scale), entry, gain, bias = best
    scales = torch.exp(log_scale)
    quad = corners_from_parameters(centre, rotation, scales[0], scales[1])
    with torch.no_grad():
        bindings = {
            "centre": bool(torch.any((centre - (centre0 - centre_box * cell0)).abs() < 1e-3) or
                           torch.any((centre - (centre0 + centre_box * cell0)).abs() < 1e-3)),
            "rotation": bool(abs(float(rotation) - float(rotation0 - math.radians(rotation_box))) < 1e-5 or
                             abs(float(rotation) - float(rotation0 + math.radians(rotation_box))) < 1e-5),
            "scale": bool(torch.any((log_scale - (limit - spread)).abs() < 1e-3) or
                          torch.any((log_scale - (limit + spread)).abs() < 1e-3)),
        }
    return {
        "frame": frame_of(quad, image_size),
        "corners_px": [[float(value) for value in row] for row in quad.tolist()],
        "parameters": {
            "centre": [float(value) for value in centre.tolist()],
            "rotation_radians": float(rotation),
            "pixels_per_cell_u": float(scales[0]),
            "pixels_per_cell_v": float(scales[1]),
            "seed_degrees": entry["degrees"],
            "seed_scale_factor": entry["scale_factor"],
        },
        "residual": measured,
        "gain": [float(value) for value in gain],
        "bias": [float(value) for value in bias],
        "sieve": [{"degrees": row["degrees"], "scale_factor": row["scale_factor"],
                   "residual": row["residual"]} for row in sieved],
        "box_bindings": bindings,
        "trace": trace,
        "warps": step,
        "steps": step,
        "levels": [list(level) for level in levels],
        "sigmas_cells": [float(value) for value in sigmas],
        "gain_bounds": list(GAIN_BOUNDS),
    }


def _seeds(centre, rotation, log_scale):
    found = []
    for degrees in ROTATION_SCAN_DEGREES:
        for factor in SCALE_SEEDS:
            found.append((centre, rotation + math.radians(degrees), log_scale + math.log(factor),
                          degrees, factor))
    return found
