"""Render-and-compare instrument (EXP-003): does the exact renderer identify a discrete state?

Nothing here is a reader.  This module answers one feasibility question with no training, no
learned renderer and no new constant in an inference path: given a capture of a client case
and a hypothesised board, does re-rendering the hypothesis and comparing the two images rank
the true state above a wrong one, and can a residual-guided search recover a perturbed state?

Declared geometry, not tunables:

* the comparison happens in the board's own cell frame, reusing ``refine``'s canonical raster
  (margin ``6.0`` cells, ``8`` px per cell, ``176x256``, the same homography and
  ``grid_sample`` convention).  A client's scale, aspect and rotation are therefore already
  normalised away, and every cell owns an ``8x8`` block of the raster;
* the interior of that raster is board rows ``19..0`` top-down, so raster row ``i`` of the
  interior is board row ``19 - i``; ``cell_residuals`` returns board coordinates, bottom-first
  like every lattice in this repository;
* the residual is the mean absolute RGB difference over the board interior.  It is an
  instrument metric: it measures how well a hypothesised state explains the pixels, and it is
  never fed to a model.

The hypothesis is re-rendered by the *caller* with an independent seed draw (see the harness
for the declared offset rule).  Re-using the capture's own seed would reproduce the capture's
bytes exactly and prove nothing; the declared offset keeps the geometry identical and redraws
only the renderer's stochastic detail.
"""

from __future__ import annotations

import numpy as np
import torch

from .refine import (CANONICAL_MARGIN_CELLS, CANONICAL_PIXELS_PER_CELL, canonical_shape,
                     frame_from_corners, warp_to_canonical)

COLUMNS = 10
ROWS = 20
CANONICAL_TOP = round(CANONICAL_MARGIN_CELLS * CANONICAL_PIXELS_PER_CELL)
PIXELS_PER_CELL = CANONICAL_PIXELS_PER_CELL
# The declared value space of the search, in the order it tries values. It mirrors
# ``clients.PIECES`` but is written here because DIRECTION section 3 keeps the read path from
# importing a generation module; ``tests/test_render_compare.py`` fails if the two orders ever
# diverge, because the order is part of the receipt's declaration.
PIECE_ORDER = ("I", "O", "T", "S", "Z", "J", "L")
CELL_VALUES = (None,) + PIECE_ORDER
# A scan accepts a move only when it strictly lowers the residual by this much.  It is a
# declared tolerance on the instrument's own noise floor (the redrawn background bleeds through
# the panel at of order 1e-2 of full scale), not a tuned decision threshold.
IMPROVEMENT_EPS = 1e-4


def board_corners(lattice):
    """The board's four corners in image pixels, bottom-left first."""
    origin_x, origin_y = lattice.origin
    u_x, u_y = lattice.u
    v_x, v_y = lattice.v
    return [(origin_x, origin_y),
            (origin_x + COLUMNS * u_x, origin_y + COLUMNS * u_y),
            (origin_x + ROWS * v_x, origin_y + ROWS * v_y),
            (origin_x + COLUMNS * u_x + ROWS * v_x,
             origin_y + COLUMNS * u_y + ROWS * v_y)]


def image_pixels(image):
    """A PIL image as ``(1, 3, H, W)`` in ``[0, 1]`` plus an all-valid mask."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    pixels = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    valid = torch.ones((1, 1, array.shape[0], array.shape[1]), dtype=torch.float32)
    return pixels, valid


def canonical_board(image, lattice):
    """Warp an image onto the canonical cell frame of ``lattice``."""
    pixels, valid = image_pixels(image)
    width, height = image.size
    corners = torch.tensor(board_corners(lattice), dtype=torch.float32)
    scale = torch.tensor([float(width), float(height)], dtype=torch.float32)
    warped, _ = warp_to_canonical(pixels, valid, frame_from_corners(corners / scale))
    return warped


def board_interior(warped):
    """The ``10x20`` board's own part of a canonical raster, margins removed."""
    top = CANONICAL_TOP
    return warped[..., top:top + ROWS * PIXELS_PER_CELL,
                  top:top + COLUMNS * PIXELS_PER_CELL]


def residual(capture, hypothesis):
    """Mean absolute RGB difference over the board interior."""
    if tuple(capture.shape) != tuple(hypothesis.shape):
        raise ValueError("capture and hypothesis rasters must match")
    return float(board_interior((capture - hypothesis).abs()).mean())


def cell_residuals(capture, hypothesis):
    """The residual per board cell, ``20`` rows bottom-first and ``10`` columns."""
    block = board_interior((capture - hypothesis).abs()).mean(dim=1)
    grid = block.reshape(ROWS, PIXELS_PER_CELL, COLUMNS, PIXELS_PER_CELL).mean(dim=(1, 3))
    return [[float(value) for value in row] for row in grid.flip(0)]


def label_rows(board):
    """``(occupied, semantic)`` per cell of a rendered board, bottom-first."""
    return tuple(tuple((cell.occupied, cell.semantic) for cell in row) for row in board.rows)


def distinguishable(aliases):
    """The piece types whose ink names exactly one type for this client."""
    return tuple(piece for piece in PIECE_ORDER if len(aliases[piece]) == 1)


def perturbation(locked, labels, rng, named):
    """One removed cell and, where the image supports it, one retyped cell.

    ``locked`` is the true latent board, ``labels`` its image-supported labels, ``rng`` decides
    the sites and ``named`` is the set of types this client's ink can name.  Both sites are
    chosen from cells whose label is observable, so no site is unobservable by construction, and
    a ``G`` cell is never a site because the search's value space is ``empty`` plus the seven
    pieces.
    """
    cells = [(column, row) for row in range(ROWS) for column in range(COLUMNS)]
    removable = [(column, row) for column, row in cells
                 if labels[row][column][0] is True and labels[row][column][1] != "G"]
    if not removable:
        raise ValueError("no observable locked cell to perturb")
    removal = rng.choice(removable)
    rows = [list(row) for row in locked]
    rows[removal[1]][removal[0]] = None
    sites = [{"kind": "removed", "column": removal[0], "row": removal[1]}]
    retypable = [(column, row) for column, row in cells
                 if labels[row][column][1] in named and (column, row) != removal]
    if retypable and len(named) >= 2:
        retype = rng.choice(retypable)
        options = [piece for piece in PIECE_ORDER
                   if piece in named and piece != locked[retype[1]][retype[0]]]
        if options:
            rows[retype[1]][retype[0]] = rng.choice(options)
            sites.append({"kind": "retyped", "column": retype[0], "row": retype[1]})
    return rows, sites


def site_matches(rows, labels, sites):
    """Whether each perturbed site was restored to its image-supported label."""
    matches = []
    for site in sites:
        occupied, semantic = labels[site["row"]][site["column"]]
        value = rows[site["row"]][site["column"]]
        if occupied is False:
            matches.append(value is None)
        elif semantic is None:
            matches.append(value is not None)
        else:
            matches.append(value == semantic)
    return matches


def cell_matches(rows, labels):
    """Exact per-cell agreement with the image-supported labels, over the whole board."""
    correct = 0
    for row in range(len(rows)):
        for column in range(len(rows[row])):
            occupied, semantic = labels[row][column]
            value = rows[row][column]
            if occupied is False:
                correct += value is None
            elif semantic is None:
                correct += value is not None
            else:
                correct += value == semantic
    return int(correct)


def gradient_search(render, capture, start_rows, *, steps, propose, values=CELL_VALUES,
                    eps=IMPROVEMENT_EPS):
    """A blind residual-guided hill-climb from ``start_rows``.

    ``render`` maps a board (``rows``, bottom-first) to its canonical cell-frame raster.  Each
    scan proposes the ``propose`` highest-residual cells, tries every value at each of them, and
    accepts the best strictly improving single-cell move.  The number of scans is declared by the
    caller; no proposal reads the ground truth.
    """
    rows = [list(row) for row in start_rows]
    warped = render(rows)
    best = residual(capture, warped)
    renders = 1
    trace, scans = [], []
    for step in range(steps):
        grid = cell_residuals(capture, warped)
        ranked = sorted(((grid[row][column], column, row)
                         for row in range(ROWS) for column in range(COLUMNS)), reverse=True)
        ranked = ranked[:propose]
        scans.append([{"column": column, "row": row, "cell_residual": value}
                      for value, column, row in ranked])
        choice = None
        for _, column, row in ranked:
            for value in values:
                if value == rows[row][column]:
                    continue
                trial = [list(line) for line in rows]
                trial[row][column] = value
                candidate = render(trial)
                renders += 1
                measured = residual(capture, candidate)
                if measured < best - eps and (choice is None or measured < choice[0]):
                    choice = (measured, column, row, value, trial, candidate)
        if choice is None:
            break
        best, column, row, value, rows, warped = choice
        trace.append({"step": step + 1, "column": column, "row": row, "value": value,
                      "residual": best})
    return {"rows": rows, "residual": best, "trace": trace, "scans": scans, "renders": renders}
