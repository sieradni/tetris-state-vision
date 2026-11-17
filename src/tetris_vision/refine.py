"""Canonical-frame residual refinement of a board quad (mechanism 2).

A coarse quad answers *where the well roughly is*.  This module answers *where it
actually is* by re-reading the capture in that quad's own frame: the capture is
sampled onto a fixed canonical raster (the 10x20 board plus a declared margin), a
second encoder reads that raster, and a zero-initialized head predicts a corner
residual **in cell units of the current frame**.  The residual is composed as a
homography and the capture is re-warped, four times.

Why this is a different mechanism from direct quad regression, and not a parameter
change of it: the head's output is a *correction relative to the current estimate*,
expressed in the board's own cell frame.  A fixed image-space location - which is
what the direct head measured on held-out clients - cannot be the solution, and the
same weights read a client at any scale or aspect because the warp has already
normalized it.  The mechanism is analysis-by-synthesis in the weak sense used by
DeepIM/MegaPose-style refinement: predict a state, re-render the view from it, read
the difference.

Geometry conventions (all declared, none tuned):

* cell coordinates are bottom-first like every lattice in this repository: column
  ``c`` spans ``[c, c+1]`` and row ``r`` spans ``[r, r+1]`` with ``u`` pointing
  right and ``v`` pointing up the board, so the canonical quad is
  ``(0,0), (10,0), (0,20), (10,20)``;
* image coordinates are the normalized boundaries ``prepare_image`` and
  ``decode_lattice`` already use, and ``grid_sample(align_corners=False)`` maps
  normalized ``p`` to pixel position ``p*W - 0.5``;
* the canonical raster is read top-down like a picture, so raster row ``i`` carries
  board row ``20 + margin - (i + .5)/pixels_per_cell``.

``REFINE_LIMIT_CELLS`` bounds one iteration's correction per corner.  It is a
declared reach, not a tuned constant: three cells is the order of the coarse
stage's measured error and far below the corner spacing, so a bounded correction
can never fold the quad.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .model import ImageEncoder, spatial_encoding

COLUMNS = 10
ROWS = 20
CANONICAL_MARGIN_CELLS = 6.0
CANONICAL_PIXELS_PER_CELL = 8
REFINE_LIMIT_CELLS = 3.0
REFINE_STEPS = 4


def canonical_shape():
    """The canonical raster's ``(height, width)`` in pixels."""
    return (round((ROWS + 2 * CANONICAL_MARGIN_CELLS) * CANONICAL_PIXELS_PER_CELL),
            round((COLUMNS + 2 * CANONICAL_MARGIN_CELLS) * CANONICAL_PIXELS_PER_CELL))


def canonical_corners(device=None, dtype=torch.float32):
    """The board's four corners in its own cell coordinates, bottom-left first."""
    return torch.tensor([[0., 0.], [float(COLUMNS), 0.],
                         [0., float(ROWS)], [float(COLUMNS), float(ROWS)]],
                        device=device, dtype=dtype)


def canonical_cell_grid(device=None, dtype=torch.float32):
    """Cell coordinates sampled at every canonical raster pixel centre, ``(H, W, 2)``."""
    height, width = canonical_shape()
    columns = torch.arange(width, device=device, dtype=dtype)
    rows = torch.arange(height, device=device, dtype=dtype)
    column = -CANONICAL_MARGIN_CELLS + (columns + .5) / CANONICAL_PIXELS_PER_CELL
    row = (ROWS + CANONICAL_MARGIN_CELLS) - (rows + .5) / CANONICAL_PIXELS_PER_CELL
    return torch.stack(torch.meshgrid(column, row, indexing="xy"), dim=-1)


def homography_from_quad(source, target):
    """The exact projective map taking four ``source`` points to four ``target`` points."""
    if tuple(source.shape) != (4, 2) or tuple(target.shape) != (4, 2):
        raise ValueError("four 2-D correspondences required")
    x, y = source[:, 0], source[:, 1]
    u, v = target[:, 0], target[:, 1]
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    left = torch.stack((x, y, one, zero, zero, zero, -u * x, -u * y), dim=1)
    right = torch.stack((zero, zero, zero, x, y, one, -v * x, -v * y), dim=1)
    solution = torch.linalg.solve(torch.cat((left, right), dim=0), torch.cat((u, v), dim=0))
    return torch.cat((solution, torch.ones_like(solution[:1]))).reshape(3, 3)


def apply_homography(matrix, points):
    """Map ``(..., 2)`` points through a 3x3 homography."""
    homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
    projected = homogeneous @ matrix.transpose(-1, -2)
    weight = projected[..., 2:3]
    if not bool(torch.all(weight.abs() > 1e-6)):
        raise ValueError("degenerate homography")
    return projected[..., :2] / weight


def frame_from_corners(corners):
    """The cell-frame -> normalized-image homography of a predicted quad."""
    return homography_from_quad(canonical_corners(corners.device, corners.dtype), corners)


def corners_of(frame):
    """The four quadratic corners of a cell-frame homography, bottom-left first."""
    return apply_homography(frame, canonical_corners(frame.device, frame.dtype))


def compose_residual(frame, delta):
    """Apply a corner residual in the frame's own cell units and return the new frame."""
    bounded = delta.clamp(-REFINE_LIMIT_CELLS, REFINE_LIMIT_CELLS)
    nominal = canonical_corners(bounded.device, bounded.dtype)
    correction = homography_from_quad(nominal, nominal + bounded)
    return frame @ correction


def warp_to_canonical(pixels, valid, frame):
    """Sample a prepared capture onto the canonical raster of ``frame``.

    ``pixels`` is ``(1, 3, H, W)`` in ``[0, 1]``, ``valid`` is ``(1, 1, H, W)``.  The
    returned validity is the warped source mask thresholded at half a pixel, so the
    encoder never reads interpolated padding as content.
    """
    mask = valid.to(pixels.dtype)
    grid = canonical_cell_grid(pixels.device, pixels.dtype)
    points = apply_homography(frame, grid.reshape(-1, 2)).reshape(*grid.shape[:2], 2)
    sampling = (2 * points - 1).unsqueeze(0)
    sampled = F.grid_sample(pixels * mask, sampling, mode="bilinear",
                            padding_mode="zeros", align_corners=False)
    weight = F.grid_sample(mask, sampling, mode="bilinear",
                           padding_mode="zeros", align_corners=False)
    return sampled, weight > .5


class CanonicalRefiner(nn.Module):
    """A coarse board quad plus ``steps`` canonical-frame residual refinements of it."""

    def __init__(self, config, bias=None, steps=REFINE_STEPS):
        super().__init__()
        self.config = config
        self.steps = steps
        self.encoder = ImageEncoder(config)
        self.board_query = nn.Parameter(torch.randn(1, 1, config.dimension) * .02)
        self.board_reader = nn.MultiheadAttention(
            config.dimension, config.heads, batch_first=True)
        self.corner_head = nn.Linear(config.dimension, 8)
        self.refiner = ImageEncoder(config)
        self.refine_query = nn.Parameter(torch.randn(1, 1, config.dimension) * .02)
        self.refine_reader = nn.MultiheadAttention(
            config.dimension, config.heads, batch_first=True)
        self.residual_head = nn.Linear(config.dimension, 8)
        with torch.no_grad():
            if bias is not None:
                self.corner_head.bias.copy_(bias.reshape(-1))
            self.corner_head.weight.normal_(0., .02)
            # Step zero of the refiner is the coarse estimate up to the float round trip through
            # the 3x3 solve (measured < 1e-6 normalized): the zero head adds no random
            # correction, so the coarse frame alone decides what the first warp reads.
            self.residual_head.weight.zero_()
            self.residual_head.bias.zero_()

    def token(self, encoder, query, reader, pixels, valid):
        _, coarse, context_valid, _ = encoder(pixels, valid)
        context = coarse.flatten(2).transpose(1, 2)
        context = context + spatial_encoding(coarse.shape[-2], coarse.shape[-1],
                                             self.config.dimension, pixels.device,
                                             pixels.dtype)
        board = reader(query.expand(pixels.shape[0], -1, -1), context, context,
                       key_padding_mask=~context_valid.flatten(1), need_weights=False)[0]
        return board[:, 0]

    def forward(self, pixels, valid):
        if pixels.shape[0] != 1:
            raise ValueError("canonical refinement runs one capture per forward pass")
        coarse = self.corner_head(self.token(self.encoder, self.board_query,
                                             self.board_reader, pixels, valid)).reshape(1, 4, 2)
        frame = frame_from_corners(coarse[0])
        corners = [corners_of(frame).unsqueeze(0)]
        residuals = []
        for _ in range(self.steps):
            canonical, canonical_valid = warp_to_canonical(pixels, valid, frame)
            delta = self.residual_head(self.token(self.refiner, self.refine_query,
                                                  self.refine_reader,
                                                  canonical, canonical_valid)).reshape(4, 2)
            residuals.append(delta.detach().reshape(-1))
            frame = compose_residual(frame, delta)
            corners.append(corners_of(frame).unsqueeze(0))
        return {"coarse": coarse, "corners": corners, "residuals": residuals}
