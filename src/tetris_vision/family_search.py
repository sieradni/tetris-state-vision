"""Low-dimensional family registration search (EXP-006): five numbers, not eight corners.

EXP-005 measured the exact renderer's residual separating a `2.5`-cell misregistration in `32/32`
cases while its declared per-corner descent still ended `2.364` cells out.  The pre-registered next
instrument is a stiffer search over a *low-dimensional family*: every admitted client renders an
affine board, so the true quad is a rotated, anisotropically scaled rectangle and the family is
`centre (2) + rotation (1) + pixels per cell in u and in v (2)` - five parameters that cannot trade
appearance against geometry the way eight free corners can.

This module is the instrument, not a reader: the objective is ``render_compare``'s declared residual
over the board interior, the family is five parameters wide, and the search is Adam on that residual
through the differentiable canonical warp.  Nothing here reads the truth; the corner errors are
computed after the search, from the frame it returned.
"""

from __future__ import annotations

import math

import torch

from .refine import apply_homography, canonical_corners, homography_from_quad
from .render_compare import board_interior, image_pixels

FAMILY = "affine rectangle: centre, rotation, pixels per cell in u and in v"
PARAMETERS = 5
# Declared optimizer schedule.  The learning rates are per-step parameter units: pixels for the
# centre, radians for the rotation, log-scale for the two edge lengths, so 300 steps can move the
# centre 75 px (> the 2.5-cell start error), the rotation ~51 degrees and the scales ~3.3x.  These
# are the family's units, not tuned constants.
# The seeds span the declared box's own ambiguity rather than a single guess.  A sheared coarse
# estimate biases its implied rotation and edge lengths at once (measured pre-run: up to `4-5`
# degrees and `1.21`-`1.53` on the two axes), so one seed at the implied parameters is a gamble on
# which side of the barrier it lands.  Nine declared seeds - the implied rotation and `+/-8` degrees,
# at `0.7`, `1.0` and `1.4` times each implied edge length - are sieved at the coarsest two levels,
# which cost about 1/64 of a full-resolution step each, and the two best continue down the pyramid.
ROTATION_SCAN_DEGREES = (-8.0, 0.0, 8.0)
SCALE_SEEDS = (0.7, 1.0, 1.4)
SIEVE_PORTIONS = 2
# The descent is coarse-to-fine: the residual's landscape is dominated by the board's own cell grid,
# so it has many local minima spaced about one cell apart, and a single-scale gradient cannot cross
# them.  Measured pre-run: a sheared coarse estimate biases the implied edge lengths by up to 53%, and
# one-scale Adam then sat at `su = 9.98` px per cell against a true `14.56` while lowering its own
# residual from `0.0656` to `0.0612` - a real descent into a false basin.  Every level below uses the
# *same* objective, the same five parameters and the same box, at a coarser raster (`decimation`
# pixels per sampled point, capture and template filtered alike), so the barrier spacing shrinks with
# the resolution and each level starts inside the previous level's basin.  Rates are full-resolution
# pixels per step; steps are the declared count for that level.  The counts are stepping capacity,
# not patience: 60 steps at 2.0 px covers 120 px (four cells) at the coarsest level, and each finer
# level only has to repair what the previous one left.
LEVELS = ((16, 40, 2.0), (8, 60, 0.6), (4, 60, 0.2), (1, 60, 0.05))
ROTATION_RATE_OF_CENTRE = 0.012
SCALE_RATE_OF_CENTRE = 0.016


def _place(tensors, device):
    """The same tensors on ``device``, or unchanged when no device is declared."""
    if device is None:
        return tuple(tensors)
    return tuple(value.to(device) for value in tensors)


def _level_rasters(capture, template, decimation, device=None):
    """Every level's sampling points, board mask, filtered template and filtered capture."""
    from PIL import Image

    from .refine import canonical_cell_grid

    grid = canonical_cell_grid()
    rows, columns = template.shape[-2] // decimation, template.shape[-1] // decimation
    grid = grid[:rows * decimation:decimation, :columns * decimation:decimation]
    board = ((grid[..., 0] >= 0) & (grid[..., 0] <= COLUMNS) &
             (grid[..., 1] >= 0) & (grid[..., 1] <= ROWS))
    filtered = torch.nn.functional.avg_pool2d(template, decimation) if decimation > 1 else template
    if decimation == 1:
        pixels, valid = image_pixels(capture)
        return _place((grid, board, filtered, pixels, valid), device)
    width, height = capture.size
    small = capture.resize((max(1, width // decimation), max(1, height // decimation)),
                           Image.BOX)
    pixels, valid = image_pixels(small)
    return _place((grid, board, filtered, pixels, valid), device)


# The search box is tied to the coarse estimate: nothing outside a plausible coarse estimate's
# reach is searched, and the box is declared so a lucky wide sweep cannot be mistaken for a
# search's competence. It is four cells wide because the retirement bar for a *coarse* estimate in
# this programme is `3.032` pooled mean cells (the retired canonicalizer), so a plausible coarse
# estimate plus a corner region is all the box may have to cover; a 2.5-cell box was measured
# pre-run to clamp the truth out of the family entirely (the start sits exactly 2.5 cells out).
CENTRE_BOX_CELLS = 4.0
ROTATION_BOX_DEGREES = 20.0
# The edge lengths are the one parameter a *sheared* coarse estimate distorts badly: the declared
# 2.5-cell corner perturbation bends the start's implied edge vectors by up to 35%, and a 25% box was
# measured pre-run to hold `su` at 8.96 px per cell against a true 11.0, i.e. to make the answer
# unreachable.  The box is therefore a declared factor of two on each axis - a coarse estimate whose
# cell size is within 2x is still a coarse estimate - and every binding of a box is recorded per
# case, so a result that sits on a wall cannot be mistaken for a search that found the interior.
SCALE_BOX_FACTOR = 2.0
BOARD_CENTRE = (5.0, 10.0)
COLUMNS = 10.0
ROWS = 20.0


def implied_parameters(corners_px, dtype=torch.float64):
    """``(centre, rotation, u-length, v-length)`` implied by a board quad in pixels.

    The quad is bottom-left, bottom-right, top-left, top-right in cell coordinates (the corpus'
    corner order), so the edge vectors are the cell lattice's own ``u`` and ``v``.
    """
    quad = torch.as_tensor(corners_px, dtype=dtype).reshape(4, 2)
    if not bool(torch.all(torch.isfinite(quad))):
        raise ValueError("finite quad required")
    u = (quad[1] - quad[0]) / COLUMNS
    v = (quad[2] - quad[0]) / ROWS
    centre = quad.mean(dim=0)
    rotation = torch.atan2(u[1], u[0])
    return centre, rotation, torch.linalg.vector_norm(u), torch.linalg.vector_norm(v)


def corners_from_parameters(centre, rotation, su, sv, dtype=torch.float32):
    """The board's four pixel corners for the family's parameters.

    ``su`` and ``sv`` are pixels per cell along the lattice's own axes; ``v`` points *up* the board
    while image rows grow downward, so the canonical-to-image map carries that flip and the
    rotation is applied in image space afterwards.
    """
    canonical = canonical_corners(centre.device, dtype)
    offsets = canonical - torch.tensor(BOARD_CENTRE, dtype=dtype, device=centre.device)
    cos, sin = torch.cos(rotation), torch.sin(rotation)
    rotation_matrix = torch.stack((torch.stack((cos, -sin)), torch.stack((sin, cos))))
    scale = torch.diag(torch.stack((su.to(dtype), -sv.to(dtype))))
    return centre + offsets @ (rotation_matrix @ scale).transpose(0, 1)


def frame_of(corners_px, image_size):
    """The frame that maps cell coordinates onto ``corners_px`` of an ``image_size`` capture."""
    width, height = image_size
    if not (width > 0 and height > 0):
        raise ValueError("positive image size required")
    size = torch.tensor([float(width), float(height)], dtype=corners_px.dtype,
                        device=corners_px.device)
    return homography_from_quad(canonical_corners(corners_px.device, corners_px.dtype),
                                corners_px / size)


def in_family(corners_px, tolerance=1e-6):
    """Whether a quad is exactly a member of the family, by rebuilding it from its parameters.

    This is the family's admission property, measured in float64 so the check is a statement about
    the geometry rather than about raster precision; pass float64 corners, since float32 corners
    already carry ~1e-5 px of their own rounding.
    """
    centre, rotation, su, sv = implied_parameters(corners_px, dtype=torch.float64)
    rebuilt = corners_from_parameters(centre, rotation, su, sv, dtype=torch.float64)
    quad = torch.as_tensor(corners_px, dtype=torch.float64).reshape(4, 2)
    return bool(torch.max(torch.abs(rebuilt - quad)) <= tolerance)


def seeds(centre, rotation, log_scale):
    """The declared seed grid: rotation offsets crossed with edge-length factors."""
    found = []
    for degrees in ROTATION_SCAN_DEGREES:
        for factor in SCALE_SEEDS:
            found.append((centre, rotation + math.radians(degrees), log_scale + math.log(factor),
                          degrees, factor))
    return found


def search(capture, start_corners_px, template, *, levels=LEVELS,
           centre_box=CENTRE_BOX_CELLS, rotation_box=ROTATION_BOX_DEGREES,
           scale_box_factor=SCALE_BOX_FACTOR, sieve=SIEVE_PORTIONS, device=None):
    """Minimise the residual over the five-parameter family: seed sieve, then coarse-to-fine.

    Returns the winning frame and parameters, the fine-level trace, the sieve's own ranking and
    whether any box bound at the answer, so the optimizer's behaviour is evidence rather than
    folklore.
    """
    # Device is plumbing: `None` keeps the CPU tensors every published run used, and a declared
    # device moves the same computation there without changing the schedule, box or objective.
    selected = None if device is None else torch.device(device)
    pixels, _ = image_pixels(capture)
    pixels = pixels if selected is None else pixels.to(selected)
    image_size = (capture.size[0], capture.size[1])
    canonical = canonical_corners(pixels.device, pixels.dtype)
    start = torch.as_tensor(start_corners_px).to(pixels.device)
    centre0, rotation0, su0, sv0 = implied_parameters(start, dtype=torch.float32)
    cell0 = float((su0 + sv0) / 2)
    limit = torch.log(torch.stack((su0, sv0)))
    spread = math.log(scale_box_factor)
    rasters = {level[0]: _level_rasters(capture, template, level[0], pixels.device)
               for level in levels}

    def residual_at(centre, rotation, log_scale, decimation):
        grid, board, filtered, pixels_d, valid_d = rasters[decimation]
        scales = torch.exp(log_scale)
        quad = corners_from_parameters(centre, rotation, scales[0], scales[1])
        frame = homography_from_quad(canonical, quad / torch.tensor(
            [float(image_size[0]), float(image_size[1])], dtype=quad.dtype,
            device=quad.device))
        points = apply_homography(frame, grid.reshape(-1, 2)).reshape(*grid.shape[:2], 2)
        sampling = (2 * points - 1).unsqueeze(0)
        sampled = torch.nn.functional.grid_sample(pixels_d * valid_d, sampling, mode="bilinear",
                                                  padding_mode="zeros", align_corners=False)
        target = filtered.permute(0, 2, 3, 1)[0][board]
        taken = sampled.permute(0, 2, 3, 1)[0][board]
        return (taken - target).abs().mean()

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
                loss = residual_at(centre, rotation, log_scale, decimation)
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
        return (centre.detach().clone(), rotation.detach().clone(), log_scale.detach().clone()), step

    coarse_levels = levels[:len(levels) - sieve] if sieve else levels
    fine_levels = levels[len(levels) - sieve:] if sieve else []
    sieved = []
    step = 0
    for centre, rotation, log_scale, degrees, factor in seeds(centre0, rotation0, limit):
        state, step = descend((centre, rotation, log_scale), coarse_levels, [], step)
        with torch.no_grad():
            value = float(residual_at(*state, fine_levels[0][0] if fine_levels else levels[-1][0]))
        sieved.append({"degrees": degrees, "scale_factor": factor, "residual": round(value, 12),
                       "state": state})
    sieved.sort(key=lambda entry: entry["residual"])
    winners = sieved[:max(1, sieve)]
    trace = []
    best = None
    for entry in winners:
        state, step = descend(entry["state"], fine_levels, trace, step)
        with torch.no_grad():
            value = float(residual_at(*state, 1))
        if best is None or value < best[0]:
            best = (value, state, entry)
    measured, (centre, rotation, log_scale), entry = best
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
        "sieve": [{"degrees": row["degrees"], "scale_factor": row["scale_factor"],
                   "residual": row["residual"]} for row in sieved],
        "box_bindings": bindings,
        "trace": trace,
        "warps": step,
        "steps": step,
        "levels": [list(level) for level in levels],
    }
