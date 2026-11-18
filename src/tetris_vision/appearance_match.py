"""Matched-appearance family search (EXP-007): does the template mismatch explain the 1-bit wall?

EXP-006 registered nine seeds and a `16 -> 8 -> 4 -> 1` pyramid over the five-parameter affine
family and reached `0.735` cells mean with `18/32` cases inside `0.25` - `10/10` on
`heldout_mobile_dark` at `0.011` cells, `8/10` on `heldout_custom_same`, and `0/12` on
`heldout_handheld_1bit`, whose cases ended `0.9`-`3.5` cells out. Its post-hoc diagnostic put that
client's residual at the *correct* geometry at `0.020441`, `14.5x` the mobile client's `0.001412`,
and a `0.1`-cell step was worth `0.78` of that floor there against `8.9` on mobile. The named next
instrument is therefore the mismatch itself.

This module keeps EXP-006's instrument and changes only how the two rasters are compared. Both
sides get one declared softening pass (Gaussian, `1.0` canonical pixel = `1/8` cell, in
canonical-pixel units at every pyramid level), and the sampled hypothesis is mapped onto the
template by a per-channel affine fit (`a * x + b`, gain clamped to `[0.5, 2.0]`, bias free) by
least squares over the board interior. Nothing reads the truth, nothing is fitted per client, and
the sigma and the gain clamp are declared once for every case: the softened comparison removes the
client's own pixel-scale rendering pattern and tone, not its geometry - a cell edge is `8` canonical
pixels wide, eight times the sigma.

`family_search` is the frozen EXP-006 instrument whose receipt pins its source hash, so this module
imports its declared schedule, family parameterisation and level rasters instead of editing it.
"""

from __future__ import annotations

import math

import torch

from .family_search import (CENTRE_BOX_CELLS, LEVELS, ROTATION_BOX_DEGREES,
                            ROTATION_RATE_OF_CENTRE, ROTATION_SCAN_DEGREES, SCALE_BOX_FACTOR,
                            SCALE_RATE_OF_CENTRE, SCALE_SEEDS, SIEVE_PORTIONS, _level_rasters,
                            corners_from_parameters, frame_of, implied_parameters)
from .refine import apply_homography

# One canonical pixel is `1/8` cell (`refine.CANONICAL_PIXELS_PER_CELL`), so this is a softening an
# eighth of a cell wide: it attenuates a client's pixel-scale pattern while leaving a cell edge
# (eight canonical pixels) essentially untouched. Declared, not fitted.
SOFTEN_SIGMA_CANONICAL_PX = 1.0
# A photometric fit exists to absorb tone and contrast, so its gain is bounded to a range in which a
# raster is still readable as that raster. A gain of zero would make the loss constant and void the
# instrument; the clamp is declared for every case.
GAIN_BOUNDS = (0.5, 2.0)


def _softening_kernel(sigma_samples, dtype=torch.float32):
    sigma = max(float(sigma_samples), 1e-3)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    offsets = torch.arange(-radius, radius + 1, dtype=dtype)
    weights = torch.exp(-0.5 * (offsets / sigma) ** 2)
    return weights / weights.sum()


def soften(raster, sigma_samples):
    """One separable Gaussian pass over a ``(1, C, H, W)`` raster, borders replicated."""
    kernel = _softening_kernel(sigma_samples, raster.dtype)
    radius = (kernel.numel() - 1) // 2
    channels = raster.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    rows = torch.nn.functional.pad(raster, (radius, radius, 0, 0), mode="replicate")
    rows = torch.nn.functional.conv2d(rows, horizontal, groups=channels)
    rows = torch.nn.functional.pad(rows, (0, 0, radius, radius), mode="replicate")
    return torch.nn.functional.conv2d(rows, vertical, groups=channels)


def photometric_fit(sampled, target, board):
    """Per-channel ``(gain, bias)`` mapping ``sampled`` onto ``target`` over the board interior."""
    source = sampled.permute(0, 2, 3, 1)[0][board]
    reference = target.permute(0, 2, 3, 1)[0][board]
    source_mean, reference_mean = source.mean(dim=0), reference.mean(dim=0)
    variance = ((source - source_mean) ** 2).mean(dim=0).clamp_min(1e-8)
    gain = (((source - source_mean) * (reference - reference_mean)).mean(dim=0) / variance)
    gain = gain.clamp(*GAIN_BOUNDS)
    return gain, reference_mean - gain * source_mean


def matched_error(sampled, target, board, sigma_samples, softened_target=None):
    """The matched-appearance loss, its fitted gain and bias, and the two softened rasters.

    The template is fixed for a whole search, so a caller may pass its softening once per level
    instead of recomputing it at every step; the arithmetic is identical either way.
    """
    softened_sample = soften(sampled, sigma_samples)
    if softened_target is None:
        softened_target = soften(target, sigma_samples)
    gain, bias = photometric_fit(softened_sample, softened_target, board)
    fitted = softened_sample * gain.view(1, -1, 1, 1) + bias.view(1, -1, 1, 1)
    error = (fitted - softened_target).abs().mean(dim=1)[0]
    return error[board].mean(), gain, bias


def matched_residual(capture, template, corners_px):
    """The matched-appearance residual at one quad, with no search (the card's matching reading)."""
    value, gain, bias = _evaluate(capture, template, corners_px, 1)
    return float(value), [float(entry) for entry in gain], [float(entry) for entry in bias]


def _evaluate(capture, template, corners_px, decimation):
    from .render_compare import image_pixels

    grid, board, filtered, pixels, valid = _level_rasters(capture, template, decimation)
    width, height = capture.size
    frame = frame_of(torch.as_tensor(corners_px, dtype=torch.float32), (width, height))
    points = apply_homography(frame, grid.reshape(-1, 2)).reshape(*grid.shape[:2], 2)
    sampling = (2 * points - 1).unsqueeze(0)
    sampled = torch.nn.functional.grid_sample(pixels * valid, sampling, mode="bilinear",
                                              padding_mode="zeros", align_corners=False)
    return matched_error(sampled, filtered, board, SOFTEN_SIGMA_CANONICAL_PX / decimation)


def search(capture, start_corners_px, template, *, levels=LEVELS,
           centre_box=CENTRE_BOX_CELLS, rotation_box=ROTATION_BOX_DEGREES,
           scale_box_factor=SCALE_BOX_FACTOR, sieve=SIEVE_PORTIONS):
    """EXP-006's search on the matched-appearance objective: seed sieve, then coarse-to-fine."""
    from .render_compare import image_pixels

    image_size = (capture.size[0], capture.size[1])
    centre0, rotation0, su0, sv0 = implied_parameters(start_corners_px, dtype=torch.float32)
    cell0 = float((su0 + sv0) / 2)
    limit = torch.log(torch.stack((su0, sv0)))
    spread = math.log(scale_box_factor)
    rasters = {level[0]: _level_rasters(capture, template, level[0]) for level in levels}
    with torch.no_grad():
        # The template does not move during the search, so its declared softening is computed once
        # per level; the loss is unchanged (same kernel, same borders) and the latency is measured
        # as the scored run actually ran.
        softened = {decimation: soften(filtered, SOFTEN_SIGMA_CANONICAL_PX / decimation).detach()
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
                             SOFTEN_SIGMA_CANONICAL_PX / decimation,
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
    }


def _seeds(centre, rotation, log_scale):
    found = []
    for degrees in ROTATION_SCAN_DEGREES:
        for factor in SCALE_SEEDS:
            found.append((centre, rotation + math.radians(degrees), log_scale + math.log(factor),
                          degrees, factor))
    return found
