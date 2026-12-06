"""Random-initialized M2/M3 lattice-query model; no detector/palette dependency.

This is the one-board, axis-aligned affine prototype. It deliberately exposes
raw heads; optional M3 components are experimental, with no calibrated parsing.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .state import check


@dataclass(frozen=True)
class ModelConfig:
    widths: tuple[int, int, int, int] = (48, 96, 192, 256)
    dimension: int = 192
    heads: int = 6
    blocks: int = 6
    refinements: int = 2
    visible_rows: int = 20
    spawn_rows: int = 6
    columns: int = 10
    max_batch: int = 4
    max_pixels: int = 1_048_576
    component_capacity: int = 0
    component_identity_readout: str = "separate"
    component_endpoint_term: str = "joint"
    layer_evidence: bool = False
    head_hidden: int = 0
    occupancy_context: int = 0
    occupancy_pixel_query: int = 0
    pixel_query_level: int = 0
    occupancy_read_standardise: int = 0
    occupancy_read_level: int = 0
    occupancy_support_crossing: int = 0
    occupancy_column_step_crossing: int = 0
    occupancy_pixel_edge: int = 0
    occupancy_pixel_contrast: int = 0
    occupancy_pixel_edge_gate: int = 0
    occupancy_pixel_sole: int = 0
    occupancy_balance: int = 0
    occupancy_detail: int = 0
    occupancy_detail_stencil: int = 0
    occupancy_tap_span: int = 0
    occupancy_resolution: int = 0
    occupancy_deform: int = 0
    lattice_support: int = 0
    lattice_residual: int = 0
    lattice_board_refine: int = 0
    lattice_board_refine: int = 0
    occupancy_lattice_free: int = 0
    occupancy_free_stencil: int = 0
    occupancy_column: int = 0
    cell_evidence: int = 0
    occupancy_offset_rows: int = 0
    occupancy_normalise: int = 0
    occupancy_centre: int = 0
    occupancy_stack_monotone: int = 0
    occupancy_crossing_threshold: int = 0
    occupancy_skyline_recovery: int = 0

    def __post_init__(self):
        check(type(self.heads) is int and 1 <= self.heads <= 8, "invalid attention head count")
        check(len(self.widths) == 4 and all(type(c) is int and 8 <= c <= 256 and c % 8 == 0 for c in self.widths), "invalid encoder widths")
        check(16 <= self.dimension <= 256 and self.dimension % 4 == 0 and self.dimension % self.heads == 0, "invalid attention dimension")
        check(1 <= self.blocks <= 6 and 0 <= self.refinements <= min(3, self.blocks), "bounded decoder configuration required")
        check(self.visible_rows == 20 and self.spawn_rows == 6 and self.columns == 10, "prototype capacity is one 10x20 board plus six spawn rows")
        check(1 <= self.max_batch <= 4 and 4096 <= self.max_pixels <= 1536**2, "invalid work capacity")
        check(type(self.component_capacity) is int and 0 <= self.component_capacity <= 64,
              "component capacity must be0 (M2) or1..64 (M3)")
        check(self.component_identity_readout in ("separate", "shared", "prototype", "positional") and
              (self.component_capacity or self.component_identity_readout == "separate"),
              "identity readout must be separate, shared with the cell-type head, per-piece image queries, "
              "or per-position image queries")
        from .components import ENDPOINT_TERMS
        check(self.component_endpoint_term in ENDPOINT_TERMS and
              (self.component_endpoint_term == "joint" or
               (self.component_capacity and self.component_identity_readout in ("prototype", "positional"))) and
              (self.component_endpoint_term != "length" or self.component_identity_readout == "positional"),
              "separate or length endpoint term requires the joint heads and a declared identity read-out, "
              "and length requires the positional read-out")
        check(type(self.layer_evidence) is bool, "layer evidence must be an explicit boolean")
        check(type(self.head_hidden) is int and 0 <= self.head_hidden <= 256 and
              (not self.head_hidden or self.head_hidden % 8 == 0),
              "head hidden width is 0 (the published linear head) or a declared width in 8..256")
        check(type(self.occupancy_context) is int and self.occupancy_context in (0, 1),
              "occupancy context is0 (published read-out) or1 (declared neighborhood read-out)")
        check(type(self.cell_evidence) is int and self.cell_evidence in (0, 1),
              "cell evidence is0 (published head) or1 (a local raster patch joined into the head)")
        check(not self.cell_evidence or not self.head_hidden,
              "the local-evidence head and the hidden head are two declared head forms, not one")
        check(type(self.occupancy_pixel_query) is int and self.occupancy_pixel_query in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
              "occupancy pixel query is 0 (off) or one of the four declared forms: 1 raw, 2 centred, "
              "3 hidden layer, 4 neighbourhood statistics")
        check(type(self.occupancy_read_level) is int and self.occupancy_read_level in (0, 1),
              "occupancy_read_level is 0 (off) or 1 (the board defines the read's level)")
        check(type(self.occupancy_support_crossing) is int and self.occupancy_support_crossing in (0, 1),
              "occupancy_support_crossing is 0 (off) or 1 (the support sets the board's crossing)")
        check(type(self.occupancy_column_step_crossing) is int and self.occupancy_column_step_crossing in (0, 1),
              "occupancy_column_step_crossing is 0 (off) or 1 (each column is decided at its own step)")
        check(type(self.occupancy_pixel_edge) is int and self.occupancy_pixel_edge in (0, 1),
              "occupancy_pixel_edge is 0 (off) or 1 (the four edge midpoints join the pixel read)")
        check(type(self.occupancy_pixel_contrast) is int and self.occupancy_pixel_contrast in (0, 1),
              "occupancy_pixel_contrast is 0 (off) or 1 (the cell is read against its own ring)")
        check(not self.occupancy_pixel_contrast or self.occupancy_pixel_query,
              "the interior contrast needs the declared pixel read to place it")
        check(type(self.occupancy_pixel_edge_gate) is int and self.occupancy_pixel_edge_gate in (0, 1),
              "occupancy_pixel_edge_gate is 0 (off) or 1 (contrast passes only where the cell has an edge)")
        check(not self.occupancy_pixel_edge_gate or self.occupancy_pixel_query,
              "the edge gate needs the declared pixel read to place it")
        check(type(self.occupancy_pixel_sole) is int and self.occupancy_pixel_sole in (0, 1),
              "occupancy_pixel_sole is 0 (off) or 1 (the head reads the raster statistics alone)")
        check(not self.occupancy_pixel_sole or self.occupancy_pixel_query,
              "the sole read needs the declared pixel read it replaces the latent with")
        check(not (self.occupancy_pixel_sole and (self.occupancy_pixel_contrast
                                                  or self.occupancy_pixel_edge
                                                  or self.occupancy_pixel_edge_gate)),
              "the sole read is the whole declaration, so no additive raster term runs with it")
        check(not (self.occupancy_pixel_edge_gate and self.occupancy_pixel_contrast),
              "the gated form replaces the ungated contrast, so the two never run together")
        check(not self.occupancy_pixel_edge or self.occupancy_pixel_query,
              "the edge ring needs the declared pixel read to place it")
        for name, value in (("pixel_query_level", self.pixel_query_level),
                            ("occupancy_read_standardise", self.occupancy_read_standardise),
                            ("occupancy_balance", self.occupancy_balance)):
            check(type(value) is int and value in (0, 1),
                  f"{name} is 0 (off) or 1 (declared level mechanism)")
        if self.pixel_query_level or self.occupancy_read_standardise:
            check(self.occupancy_pixel_query != 0,
                  "the level mechanisms are declared on the pixel read, not the published read-out")
        check(type(self.occupancy_detail) is int and self.occupancy_detail in (0, 1),
              "occupancy detail is0 (published read-out) or1 (declared high-resolution detail tap)")
        check(type(self.occupancy_detail_stencil) is int and self.occupancy_detail_stencil in (0, 1),
              "occupancy detail stencil is0 (single center sample) or1 (declared 2x2 in-cell stencil)")
        check(not self.occupancy_detail_stencil or self.occupancy_detail == 1,
              "the detail stencil is a declared form of the detail tap, not a separate read-out")
        check(type(self.occupancy_tap_span) is int and self.occupancy_tap_span in (0, 1),
              "occupancy tap span is 0 (the published point sample) or 1 (declared three-row span across the "
              "cell and its immediate row neighbours)")
        check(not self.occupancy_tap_span or self.occupancy_detail == 1,
              "the tap span is a declared form of the detail tap, not a separate read-out")
        check(not (self.occupancy_tap_span and self.occupancy_detail_stencil),
              "the tap reads one declared geometry per arm; a row span and an in-cell stencil cannot both be set")
        check(type(self.occupancy_resolution) is int and self.occupancy_resolution in (0, 1),
              "occupancy resolution is 0 (stride-2 sample) or 1 (declared stride-1 sample)")
        check(not self.occupancy_resolution or self.occupancy_detail == 1,
              "the resolution lever is a declared form of the detail tap, not a separate read-out")
        check(type(self.occupancy_deform) is int and self.occupancy_deform in (0, 1, 2, 3),
              "occupancy deform is 0 (the tap samples at the decoded cell), 1 (one-cell field), "
              "2 (coarse-to-fine field reaching four cells) or 3 (the same field de-meaned across "
              "the board, so it cannot express a translation)")
        check(not self.occupancy_deform or self.occupancy_detail == 1,
              "the registration lever moves the detail tap's sample, so it needs that tap")
        check(type(self.lattice_support) is int and self.lattice_support in (0, 1),
              "lattice support is 0 (published box head) or 1 (declared support-moment residual)")
        check(type(self.lattice_residual) is int and self.lattice_residual in (0, 1),
              "lattice residual is 0 (published shared decode) or 1 (declared per-stage residual)")
        check(type(self.lattice_board_refine) is int and self.lattice_board_refine in (0, 1),
              "lattice board refinement is 0 (published shared decode) or 1 (declared per-board capacity)")
        check(type(self.lattice_board_refine) is int and self.lattice_board_refine in (0, 1),
              "lattice board refinement is 0 (published shared decode) or 1 (declared per-board capacity)")
        check(type(self.occupancy_free_stencil) is int and self.occupancy_free_stencil in (0, 1, 2, 3),
              "occupancy free-channel stencil is 0 (the free channel reads pooled context and fixed "
              "coordinates only), 1 (a coarse local stencil on the fixed lattice), 2 (the same stencil "
              "with its board-wide mean removed) or 3 (the same five taps read on the locally normalised "
              "field, so the channel is invariant to a board-wide offset and to rescaling)")
        check(not self.occupancy_free_stencil or self.occupancy_lattice_free == 2,
              "the local stencil is detail for the lattice-free channel, so it is declared only beside "
              "occupancy_lattice_free 2")
        check(type(self.occupancy_lattice_free) is int and self.occupancy_lattice_free in (0, 1, 2),
              "occupancy lattice-free readout is 0 (published read-out), 1 (declared gated channel) or 2 "
              "(declared two-path read, summed with the lattice-sampled read)")
        # M21: the sum is declared on its own. M20 required the envelope beside it, but the stage decomposition
        # showed the envelope is itself the transform that raises the positive share (a suffix maximum can only
        # raise cells), so coupling the two forbade the comparison that separates them. See docs/M21_LEVEL_COMPOSITION.md.
        check(type(self.occupancy_column) is int and self.occupancy_column in (0, 1),
              "occupancy column read-out is 0 (published read-out) or 1 (declared per-column "
              "stack context)")
        check(type(self.occupancy_offset_rows) is int and
              -2 <= self.occupancy_offset_rows <= 2,
              "occupancy offset rows is a declared constant in [-2, 2] cell rows, 0 being the "
              "published sampling point")
        check(not self.occupancy_offset_rows or self.occupancy_detail == 1,
              "the sampling offset moves the detail tap's sample, so it needs that tap")
        check(type(self.occupancy_normalise) is int and self.occupancy_normalise in (0, 1),
              "occupancy normalise is 0 (published unnormalised logits) or 1 (declared per-board "
              "normalised logits, so the 0.0 boundary is the operating point by construction)")
        check(type(self.occupancy_centre) is int and self.occupancy_centre in (0, 1),
              "occupancy centre is 0 (published unnormalised logits) or 1 (declared per-board "
              "centred logits, which removes only the additive mode)")
        check(not (self.occupancy_centre and self.occupancy_normalise),
              "centring and normalising both remove the board's level; a read cannot be both a "
              "de-meaned and a z-scored tensor")
        check(type(self.occupancy_stack_monotone) is int and self.occupancy_stack_monotone in (0, 1),
              "occupancy stack monotone is 0 (published unconstrained read) or 1 (declared per-column "
              "monotone envelope, so each column crosses zero at most once)")
        check(not (self.occupancy_stack_monotone and self.occupancy_normalise),
              "the monotonised read is declared on the published output parameterisation; z-scoring it "
              "would replace the crossing the envelope places with a standard deviation")
        check(type(self.occupancy_crossing_threshold) is int and self.occupancy_crossing_threshold in (0, 1),
              "occupancy crossing threshold is 0 (the published fixed 0.0 decision) or 1 (declared per-board "
              "decision at the read's own Otsu split, chosen from the logits alone)")
        check(not (self.occupancy_crossing_threshold and self.occupancy_normalise),
              "the crossing rule is declared on the published output parameterisation; z-scoring inside it "
              "would mix the board's spread into the level the rule selects")
        check(type(self.occupancy_skyline_recovery) is int and self.occupancy_skyline_recovery in (0, 1),
              "occupancy skyline recovery is 0 (every column decided on its own) or 1 (declared joint decision "
              "over the board's whole skyline)")
        check(not (self.occupancy_skyline_recovery and self.occupancy_normalise),
              "the skyline recovery decides the board's structure; z-scoring the read would redefine the "
              "emission it maximises")

    @classmethod
    def pilot(cls):
        return cls(widths=(16, 32, 64, 96), dimension=64, heads=4, blocks=2)


# Declared trunk shapes. The published and pilot shapes keep their historical identity;
# any other declared shape is a second architecture identity with its own name.
PUBLISHED_WIDTHS = (48, 96, 192, 256)
PUBLISHED_DIMENSION = 192

# Declared local-evidence read (EXP-078): a fixed in-cell sample grid, in cell units, read from the
# raster at the model's own predicted lattice. The extremes sit at 0.45 rather than 0.5 so no tap
# lands exactly on the boundary, where the neighbouring cell's ink is ambiguous; the lines at 0.0 and
# at the quarter cells make a step *inside* the cell representable, which is the quantity a pooled
# latent keeps only as an average.
CELL_EVIDENCE_TAPS = 5
CELL_EVIDENCE_REACH = 0.45
PILOT_WIDTHS = (16, 32, 64, 96)
PILOT_DIMENSION = 64


def column_context(cells, rows, columns):
    """Per-cell view of its own column: mean feature below and above, and the spans they cover.

    Rows are bottom-first everywhere in this project, so "below" a cell is the strictly smaller row
    index - the material an occupancy label at that cell is really reporting. Built from cumulative
    sums, so it costs one [batch, cells, 2*dimension+2] intermediate and adds no learnable tensor of
    its own; the projection that reads it is zero-initialized, which keeps step zero exactly the
    published function.
    """
    batch, count, dimension = cells.shape
    if count != rows*columns:
        raise ValueError("column context requires exactly one feature per board cell")
    grid = cells.reshape(batch, rows, columns, dimension)
    cumulative = grid.cumsum(1)
    below = cumulative-grid
    above = grid.sum(1)[:, None]-cumulative
    index = torch.arange(rows, device=cells.device, dtype=cells.dtype)
    below_count = index.clamp_min(1).reshape(1, rows, 1, 1)
    above_count = (rows-index-1).clamp_min(1).reshape(1, rows, 1, 1)
    position = (index/(rows-1)).reshape(1, rows, 1, 1).expand(batch, rows, columns, 1)
    context = torch.cat((below/below_count, above/above_count, position, 1-position), -1)
    if context.shape[-1] != 2*dimension+2:
        raise ValueError("column context has an unexpected width")
    return context.reshape(batch, count, 2*dimension+2)


def trunk_suffix(config):
    """Empty for the published/pilot shapes, else the declared shape in the name."""
    shape = (tuple(config.widths), config.dimension)
    suffix = ("" if shape in ((PUBLISHED_WIDTHS, PUBLISHED_DIMENSION),
                              (PILOT_WIDTHS, PILOT_DIMENSION))
              else "-W"+"x".join(str(channel) for channel in config.widths)+"-D"+str(config.dimension))
    return suffix + (f"-H{config.head_hidden}" if config.head_hidden else "")


def architecture_name(config):
    """Derived identity: capacity decides M2/M3, the declared trunk shape decides the suffix.

    Never a handwritten label: every reader rebuilds this from the configuration it
    verified, so a widened configuration cannot be reported under the published name.
    """
    return ("TetrisStateNet-M3" if config.component_capacity else "TetrisStateNet-M2")+trunk_suffix(config)


def centre_board(logits, visible_rows):
    """Per-board removal of the occupancy read's additive mode, and nothing else.

    Five supervision terms were falsified because a global shift of the read could partially satisfy them, so this
    removes the shift instead of charging around it: the tensor the objective differentiates and the tensor every
    consumer thresholds at `0.0` are the same one, and that tensor has no board-wide offset left to drift.

    The statistic is the board's own mean over its *visible* cells - no label, no threshold, no fitted parameter, no
    other board, nothing read about prevalence. Cells outside that window (the spawn rows above the visible board)
    never enter the mean. Unlike `normalise_board`, the spread is untouched: dividing by a board statistic would
    rescale the relative structure the read has learned, while subtracting a constant cannot change any difference
    between two cells, so alignment invariance is exact for any constant added to a whole board.
    """
    visible = logits[:, :visible_rows]
    return logits-visible.mean(dim=(1, 2), keepdim=True)


def otsu_board(logits, visible_rows):
    """Decide each board at its own read, not at a fixed `0.0` no read ever chose.

    Fifteen arms measured the same wall: the plain-binary boundary is `0.0` by fiat, the read's positives sit at ~50% of
    the population while occupancy is ~12%, and every structural or supervised mechanism that tried to move `0.0` to the
    operating point failed. The read itself separates (`0.888912` AUC, `0.502686` at its own optimum). So this stops
    moving the read and moves the *decision*: each board is decoded at the level its own logits put between their two
    groups.

    The split is the exact Otsu threshold over the board's visible logits - the level that maximises the between-group
    variance of the read, scanned over every distinct gap between consecutive sorted values. It is deterministic, reads
    only the logits, takes no label, no prevalence, no threshold grid, no fitted weight and no parameter at all (two
    groups is what "occupied or not" means, not a knob), and a constant board collapses to the degenerate split, where
    the rule subtracts the constant the board already is. Subtracting it inside the head keeps every downstream consumer
    untouched: the tensor the objective differentiates and the tensor every scorer thresholds at `0.0` is already
    decided at the board's own crossing.
    """
    batch = logits.shape[0]
    visible = logits[:, :visible_rows].reshape(batch, -1)
    count = visible.shape[1]
    if count < 2:
        return logits
    ordered, _ = visible.sort(dim=1)
    index = torch.arange(1, count, device=logits.device, dtype=ordered.dtype)
    cumulative = ordered.cumsum(dim=1)
    total = cumulative[:, -1:]
    below = cumulative[:, :-1]
    left = below/index
    right = (total-below)/(count-index)
    between = (index*(count-index))*(left-right)**2
    position = torch.argmax(between, dim=1)
    midpoints = (ordered[:, :-1]+ordered[:, 1:])/2.0
    level = midpoints.gather(1, position[:, None]).squeeze(1)
    if level.shape != (batch,):
        raise ValueError("the crossing level must be one number per board")
    return logits-level[:, None, None]


COLUMN_STEP_EPSILON = 1e-4


def column_step_crossing(logits, visible_rows):
    """Decide each column at the sharpest step its own read shows, one column at a time.

    The M42 diagnosis located the remaining mass: at the fixed `0.0` boundary the read puts moderate positive
    values on cells *above* each column's step, so the board's vertical structure is close while the level of
    every column sits too low. That mass is per column - a column's own run ends somewhere, and everything above
    that end carries the same small positive offset - so a board-wide level cannot remove it without also removing
    each column's genuine top cells.

    Two annotation-free statistics were available for a per-column level. Mass balance - the split that equalises the
    read's sum on both sides, which is the M17 emission maximised per column - is attracted *upward* by exactly
    the spurious upper blob this rule exists to remove, because a blob contributes mass. The step is the other
    statistic: a locked stack is a step function, so the column's own sharpest row-to-row descent is its own
    statement about where it ends, and an upper blob whose own end is softer does not move it. This rule takes
    `argmax_h (read[h-1] - read[h])` over the visible rows (bottom-first) and subtracts the midpoint of that pair,
    so `0.0` downstream is that column's own step.

    It reads no annotation, no class frequency, no search grid, no fitted weight and no parameter; it is one constant
    per column, so the order of cells inside a column is untouched and it is fully deterministic (ties resolve to
    the lowest row). A column whose largest difference is not a descent - a flat or rising column - has no step to
    find and is returned exactly as it was, which is the declared identity rather than a guess.
    """
    batch, rows, columns = logits.shape
    if rows < visible_rows or columns < 1:
        raise ValueError("the column step rule needs a board tensor")
    if visible_rows < 2:
        return logits
    visible = logits[:, :visible_rows]
    descent = visible[:, :-1]-visible[:, 1:]
    position = descent.argmax(dim=1)
    best = descent.gather(1, position[:, None]).squeeze(1)
    lower = visible.gather(1, position[:, None]).squeeze(1)
    upper = visible.gather(1, (position+1)[:, None]).squeeze(1)
    level = torch.where(best > 0, (lower+upper)/2.0, torch.zeros_like(best))
    if level.shape != (batch, columns):
        raise ValueError("the column step rule must produce one level per column")
    shifted = visible-level[:, None, :]
    return torch.cat((shifted, logits[:, visible_rows:]), 1)


SKYLINE_PENALTY = 1.0
SKYLINE_EPSILON = 1e-4


def skyline_shift(logits, visible_rows, penalty=SKYLINE_PENALTY):
    """Decide the whole board as one skyline instead of ten independent columns.

    Sixteen arms decided each column on its own. Under the monotone read a column is a step, so a board's state is a
    *skyline* - one height per column - and nothing in the per-column rule enforces that those ten decisions form one
    coherent state. The fitted boards all sit within a row or two of the truth, which is exactly where independent
    decisions jitter: a column can flip one row because its own evidence is marginal while its neighbours' is not.

    This recovers the skyline jointly: a dynamic programme over states `0..visible_rows` maximises, per board,

        sum_c emission_c(height_c) - penalty * sum_c |height_c - height_(c-1)|

    with `emission_c(h) = sum(logits below h) - sum(logits at or above h)` - the signed mass the column's own read puts
    on each side of the split, which is maximised exactly at the boundary of a monotone column and is sharp in the split
    row rather than flat the way a difference of means is - and a fixed penalty of one logit, the same unit the declared
    margin uses elsewhere in this repository, which is small beside a board-column's mass, so it only decides near-ties.
    It reads no label, no target and no prevalence: the emission is a function of the logits, the penalty is a declared
    constant, and the DP is deterministic (ties resolve to the lower height).

    The emitted tensor keeps the read's own magnitudes but puts every cell on the side of its recovered height, so every
    consumer that thresholds at `0.0` sees exactly the recovered skyline. Spawn rows are outside the board and untouched.
    """
    batch, rows, columns = logits.shape
    if rows < visible_rows or columns < 1:
        raise ValueError("the skyline recovery needs a board tensor")
    visible = logits[:, :visible_rows]
    device, dtype = visible.device, visible.dtype
    states = torch.arange(visible_rows+1, device=device, dtype=dtype)
    index = torch.arange(visible_rows, device=device, dtype=dtype)
    cumulative = visible.cumsum(dim=1)
    total = cumulative[:, -1]
    emission = torch.empty(batch, visible_rows+1, columns, device=device, dtype=dtype)
    emission[:, 0] = -total
    for height in range(1, visible_rows+1):
        below = cumulative[:, height-1]
        emission[:, height] = below-(total-below)
    score = emission[:, :, 0]
    back = []
    for column in range(1, columns):
        cost = score[:, :, None]-penalty*(states[:, None]-states[None, :]).abs()
        best, chosen = cost.max(dim=1)
        back.append(chosen)
        score = best+emission[:, :, column]
    height = score.argmax(dim=1)
    heights = torch.empty(batch, columns, device=device, dtype=dtype)
    heights[:, -1] = height.to(dtype)
    for column in range(columns-1, 0, -1):
        height = back[column-1].gather(1, height.unsqueeze(1)).squeeze(1)
        heights[:, column-1] = height.to(dtype)
    if not bool(torch.all((heights >= 0) & (heights <= visible_rows))):
        raise ValueError("the recovered skyline left the board")
    bottom = visible[:, 0]
    top = visible[:, visible_rows-1]
    lower = torch.gather(visible, 1, (heights.long()-1).clamp_min(0).unsqueeze(1)).squeeze(1)
    upper = torch.gather(visible, 1, heights.long().clamp_max(visible_rows-1).unsqueeze(1)).squeeze(1)
    level = torch.where(heights <= 0, bottom,
                        torch.where(heights >= visible_rows, top-SKYLINE_EPSILON, (lower+upper)/2.0))
    # Every cell is put on the side of its recovered height, keeping the read's own magnitude within that side.
    magnitude = (visible-level[:, None, :]).abs().clamp_min(SKYLINE_EPSILON)
    inside = index[None, :, None] < heights[:, None, :]
    decided = torch.where(inside, magnitude, -magnitude)
    return torch.cat((decided, logits[:, visible_rows:]), 1)


def stack_contiguous(logits, visible_rows):
    """Per-column monotone envelope of the occupancy read: one crossing per column, at its height.

    Six arms failed to place the `0.0` boundary, the last of them by pinning the level to a statistic that is not the
    operating point. This asks the opposite question: stop placing a level and let the read's own *structure* place the
    crossing. A locked stack rests on the floor, so a column's occupancy is one contiguous run from row zero upward -
    a step, not an arbitrary profile - and the only free quantity left is where that step falls.

    The envelope is the suffix maximum in the project's bottom-first row order (equivalently, a cumulative maximum read
    from the top of the window down to the floor). Every cell below a high read is raised to it, every cell above a low
    read stays low, and the result is non-increasing upward, so the column crosses `0.0` at most once and that crossing
    is the column's height. No label, threshold, fitted parameter or prevalence is read: monotonicity is the domain's
    own constraint. Spawn rows are outside the visible window and pass through untouched.

    The declared failure mode follows from the same shape: a monotone column cannot represent a floating overhang, so
    material read above empty space is projected *downward* onto it. That is expected behaviour of this transform, and
    the arm's declared falsification.
    """
    visible = logits[:, :visible_rows]
    envelope = torch.cummax(visible.flip(1), 1).values.flip(1)
    if not bool(torch.all(envelope >= visible)):
        raise ValueError("the monotone envelope must never lower a read")
    return torch.cat((envelope, logits[:, visible_rows:]), 1)


def normalise_board(logits, visible_rows):
    """Per-board z-score of the occupancy read, from that board's own visible logits.

    Declared output parameterisation, not a scoring rule: the tensor this returns is what the
    objective differentiates *and* what every consumer thresholds at `0.0`, so the boundary is
    placed by training instead of chosen afterwards. The statistics are the board's own visible
    cells - no label, no prevalence, no other board - so an additive board-wide shift (the
    registration error the declared row offset exposed) cancels exactly, and the head has to
    separate occupied from empty by spread rather than by an unconstrained bias. A constant board
    has no spread, so the clamped divisor maps it to zeros, where a `0.0` boundary decides nothing.
    """
    visible = logits[:, :visible_rows]
    mean = visible.mean(dim=(1, 2), keepdim=True)
    spread = visible.std(dim=(1, 2), unbiased=False, keepdim=True).clamp_min(1e-6)
    return (logits-mean)/spread


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                    nn.GroupNorm(8, channels), nn.SiLU(),
                                    nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                    nn.GroupNorm(8, channels))

    def forward(self, pixels):
        return F.silu(pixels+self.layers(pixels))


class WindowContext(nn.Module):
    def __init__(self, dimension, window=8):
        super().__init__()
        self.window = window
        self.norm = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(dimension, 4, batch_first=True)

    def forward(self, features, valid):
        batch, channels, height, width = features.shape
        w = self.window
        ph, pw = math.ceil(height/w)*w, math.ceil(width/w)*w
        value = F.pad(features, (0, pw-width, 0, ph-height))
        mask = F.adaptive_max_pool2d(valid.float(), (height, width)).bool()
        mask = F.pad(mask, (0, pw-width, 0, ph-height))
        windows = value.permute(0, 2, 3, 1).reshape(batch, ph//w, w, pw//w, w, channels)
        windows = windows.permute(0, 1, 3, 2, 4, 5).reshape(-1, w*w, channels)
        observed = mask[:, 0].reshape(batch, ph//w, w, pw//w, w).permute(0, 1, 3, 2, 4).reshape(-1, w*w)
        safe = observed.clone()
        safe[~safe.any(dim=1), 0] = True  # Avoid all-masked softmax, then zero those queries.
        normalized = self.norm(windows)
        attended = self.attention(normalized, normalized, normalized, key_padding_mask=~safe, need_weights=False)[0]
        windows = (windows+attended)*observed.unsqueeze(-1)
        value = windows.reshape(batch, ph//w, pw//w, w, w, channels).permute(0, 1, 3, 2, 4, 5)
        return value.reshape(batch, ph, pw, channels).permute(0, 3, 1, 2)[:, :, :height, :width]


class ImageEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        stages, previous = [], 3
        for channels in config.widths:
            # Even kernel/stride gives feature centers at stride/2 in source
            # boundary coordinates, matching align_corners=False sampling.
            stages.append(nn.Sequential(nn.Conv2d(previous, channels, 4, stride=2, padding=1, bias=False),
                                        nn.GroupNorm(8, channels), nn.SiLU(), Residual(channels)))
            previous = channels
        self.stages = nn.ModuleList(stages)
        self.window = WindowContext(config.widths[2])
        self.detail2 = nn.Conv2d(config.widths[0], config.dimension, 1)
        self.detail4 = nn.Conv2d(config.widths[1], config.dimension, 1)
        self.context8 = nn.Conv2d(config.widths[2], config.dimension, 1)
        self.context16 = nn.Conv2d(config.widths[3], config.dimension, 1)

    def forward(self, pixels, valid):
        first = self.stages[0]((2*pixels-1)*valid)
        second = self.stages[1](first)
        third = self.window(self.stages[2](second), valid)
        fourth = self.stages[3](third)
        detail = self.detail4(second)+F.avg_pool2d(self.detail2(first), 2)
        detail = detail+F.interpolate(self.context8(third), size=second.shape[-2:], mode="bilinear", align_corners=False)
        coarse = self.context16(fourth)
        mask = F.adaptive_max_pool2d(valid.float(), coarse.shape[-2:])
        size = (min(16, coarse.shape[-2]), min(16, coarse.shape[-1]))
        weight = F.adaptive_avg_pool2d(mask, size)
        context = F.adaptive_avg_pool2d(coarse*mask, size)/weight.clamp_min(1e-6)
        return detail, context, weight[:, 0] > 0, first


def stencil_contrast(grid):
    """The declared M23 read: every coarse box against the mean and spread of its own 5x5 neighbourhood.

    Invariance is the point of the form, and it is exact by construction: adding a constant ``b`` to every coarse value
    cancels in ``grid - mean``, and multiplying every value by ``a > 0`` cancels between the numerator and the spread.
    A flat neighbourhood divides by the declared floor and reads as exactly zero contrast, so a uniform board has no
    level to give. Measured against the M22 form, which carried `82%` of its magnitude as a board-wide level, this one
    has no level to remove.
    """
    # Condition the statistic by the map's own global mean first. That shift cancels exactly in every difference below, so
    # it changes nothing mathematically, and it keeps the two-pass variance away from the catastrophic cancellation that
    # an unshifted board with a large offset suffers (measured: 1.6e-3 of read drift at an offset of 12.5 without it).
    shifted = grid-grid.mean()
    padded = F.pad(shifted, (2, 2, 2, 2), mode="replicate")
    mean = F.avg_pool2d(padded, 5, stride=1)
    square = F.avg_pool2d(padded*padded, 5, stride=1)
    spread = (square-mean*mean).clamp_min(0.0).sqrt()
    delta = shifted-mean
    # a flat neighbourhood has zero contrast, not an undefined one; every other neighbourhood divides by its own spread,
    # which is what makes the statistic invariant rather than merely centred
    denominator = torch.where(spread > 0, spread, torch.ones_like(spread))
    return (delta/denominator).clamp(-CONTRAST_LIMIT, CONTRAST_LIMIT)


def spatial_encoding(height, width, dimension, device, dtype):
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=dtype)+.5,
                          torch.arange(width, device=device, dtype=dtype)+.5, indexing="ij")
    frequency = 2*math.pi*torch.arange(1, dimension//4+1, device=device, dtype=dtype)
    return torch.cat(((x[..., None]/width*frequency).sin(), (x[..., None]/width*frequency).cos(),
                      (y[..., None]/height*frequency).sin(), (y[..., None]/height*frequency).cos()), dim=-1).reshape(height*width, dimension)


def decode_lattice(raw, columns=10, rows=20):
    """Nonfolding axis-aligned affine basis in normalized image boundaries."""
    values = raw.sigmoid()
    left, top = values[:, 0]*.8, values[:, 1]*.8
    width, height = (1-left)*(.05+.95*values[:, 2]), (1-top)*(.05+.95*values[:, 3])
    zero = torch.zeros_like(left)
    return torch.stack((torch.stack((left, top+height), -1), torch.stack((width/columns, zero), -1),
                        torch.stack((zero, -height/rows), -1)), dim=1)


LATTICE_RESIDUAL_SCALE = .25
# Declared registration lever: a per-cell field may move its sample by at most one cell in each
# axis. That is larger than any sub-cell correction and still local, so the field can follow
# misalignment the global box would have to move for, without letting a cell sample a different cell.
DEFORM_LIMIT = 1.0
# Declared widened reach: the measured placement residual is 2.57 cells on average, which the one-cell
# field cannot express by construction. A coarse level predicted from a pooled map - eight times the
# feature stride, so its 3x3 window sees roughly eight cells instead of one - may move the sample by
# up to three cells, and the fine level adds one more, so the pair covers the measured residual while
# neither level alone can wander. `first` is stride 2, so a 3x3 convolution at that resolution sees
# about a tenth of a cell: the wider reach has to come with a coarser context, not just a bigger bound.
DEFORM_WIDE_LIMIT = 3.0
DEFORM_REACH = 4.0
# Declared numerical guard for the scale-invariant contrast read (M23). A perfectly flat neighbourhood has zero contrast
# by definition, so its denominator is replaced by one rather than by a floor that would depend on the board's own scale;
# a floor of that kind breaks exact invariance under rescaling, which is the property the read exists for. The limit only
# bites on a neighbourhood whose spread is numerically zero, and it is scale and offset invariant, so it cannot reintroduce
# a level. Measured on this catalogue the largest pre-clamp contrast is far below it.
CONTRAST_LIMIT = 20.0
# Declared de-meaned reach: subtracting the board's mean offset can move any single cell by as much
# as the sum of the level bounds (one shifted endpoint plus the mean), so the structural bound of the
# de-meaned arm is twice the free arm's. It is not a clamp: clamping after de-meaning would put the
# mean back, so the arm's bound is declared to cover the de-meaned sum instead.
DEFORM_DEMEAN_REACH = 2*DEFORM_REACH
DEFORM_LIMITS = (DEFORM_LIMIT, DEFORM_WIDE_LIMIT)
# Declared row-span geometry: three tap samples along the board's row axis, in cell units and bottom-first rows -
# the cell's own row, the row immediately above it and the row immediately below it. It is a declaration about
# where the read looks, not a learned quantity: one fixed triple, no free parameter, and the centre sample is the
# published point sample itself, so at zero weights the arm is exactly the published function.
TAP_SPAN = ((0.0, 1.0), (0.0, 0.0), (0.0, -1.0))


def deform_offsets(samples, limit=DEFORM_LIMIT):
    """Bounded per-cell sample offset in cell units; exactly zero for a zero field."""
    if limit not in DEFORM_LIMITS:
        raise ValueError("only the declared deformation limits are available")
    return torch.tanh(samples)*limit


def apply_lattice_residual(lattice, residual):
    """Declared per-stage lattice residual in cell units and log-scale; the identity at zero."""
    check(residual.shape == (lattice.shape[0], 4),
          "a lattice residual is one four-vector per board")
    value = LATTICE_RESIDUAL_SCALE*torch.tanh(residual)
    cells, scale = value[:, :2], torch.exp(value[:, 2:])
    origin = lattice[:, 0]+cells[:, :1]*lattice[:, 1]+cells[:, 1:]*lattice[:, 2]
    return torch.stack((origin, lattice[:, 1]*scale[:, :1],
                        lattice[:, 2]*scale[:, 1:]), dim=1)


def lattice_points(lattice, coordinates, offsets):
    locations = coordinates[None, :, None, :]+offsets
    return (lattice[:, None, None, 0]+locations[..., :1]*lattice[:, None, None, 1]
            +locations[..., 1:]*lattice[:, None, None, 2])


def sample_features(features, lattice, coordinates, offsets):
    points = lattice_points(lattice, coordinates, offsets)
    samples = F.grid_sample(features, 2*points-1, padding_mode="zeros", align_corners=False)
    return samples.permute(0, 2, 3, 1), points


PIXEL_QUERY_EXTENT = .3
PIXEL_QUERY_SAMPLES = 9
# declared m44 edge ring: four samples, one on each of the cell's own edge midpoints, in cell
# units, read as the three colour channels each. They sit at +/- half a cell, outside the
# declared in-cell grid of +/-0.3, so the projection is handed the boundary itself instead of
# another interior summary of it.
PIXEL_QUERY_EDGE_SAMPLES = 4
PIXEL_QUERY_EDGE_FEATURES = PIXEL_QUERY_EDGE_SAMPLES*3
# declared m46 edge-gated form: the same twelve ring contrasts, each multiplied by the cell's own
# edge gate, plus the three per-channel gate values themselves so the read can see how much of its
# evidence passed. The gate is the contrast's excess over the cell's own in-cell spread - the same
# spread statistic the standardised read divides by - so no threshold is chosen from any scored row.
PIXEL_QUERY_GATE_FEATURES = PIXEL_QUERY_EDGE_FEATURES+3
# Declared m40 correction strength: the sampled geometry is this fraction of the fully aligned
# lattice and the rest the predicted lattice itself. A fixed constant, not a learned weight.
PIXEL_COMPOSED_WEIGHT = 0.5
PIXEL_QUERY_FEATURES = PIXEL_QUERY_SAMPLES*3+3
# declared m37 fusion width: five coarse stencil taps per cell, each read as its channel mean and its
# channel spread after the declared exact-invariant contrast transform, so the coarse channel enters the
# same projection as a fixed ten-number summary rather than as a second read-out or a learned pool.
PIXEL_QUERY_STENCIL_FEATURES = 10


def pixel_query_centre(statistics):
    """The encoder's own input convention: colour in [-1, 1], spread doubled.

    The raster reaches the encoder as `2*pixels-1`, so the declared form-2 variant puts the
    statistics on the same scale and offset rather than leaving colour at [0, 1] with a +0.5
    mean. Both sides are fixed constants: nothing is learned and nothing is fitted.
    """
    return torch.cat((2*statistics[..., :PIXEL_QUERY_SAMPLES*3]-1,
                      2*statistics[..., PIXEL_QUERY_SAMPLES*3:]), dim=-1)


def standardise_board(logits, visible, weight):
    """Board-standardised read gated to exactly the published logits at zero.

    The map is `logits + weight*(standardised-logits)`, so the gate starts at exactly zero and
    step zero is bit-identical to the arm without it. For `weight >= 0` the slope
    `1-weight+weight/spread` is positive, so the ordering inside a board is monotone; a receipt
    reports the learned gate and flags it if it turns negative.
    """
    board = logits[:, :visible]
    mean = board.mean(dim=(1, 2), keepdim=True)
    spread = board.std(dim=(1, 2), unbiased=False, keepdim=True).clamp_min(1e-6)
    return logits+weight*(((logits-mean)/spread)-logits)


def pixel_fixed_lattice(rows, columns, device, dtype):
    """Declared M33 fixed placement: the capture divided into the board's own rows and columns.

    The predicted lattice moves with the decoder's placement error, and the M32 split measured that
    error as the only negative term. These three vectors map cell coordinates to image coordinates
    over the whole capture - origin top-left, columns rightwards, rows upwards, exactly the
    conventions `decode_lattice` uses - and contain no fitted, learned or board-derived quantity, so
    the read cannot inherit a placement it is supposed to be tested on.
    """
    origin = torch.tensor([0.0, 1.0], device=device, dtype=dtype)
    column = torch.tensor([1.0/columns, 0.0], device=device, dtype=dtype)
    row = torch.tensor([0.0, -1.0/rows], device=device, dtype=dtype)
    return torch.stack((origin, column, row), 0)[None]


def pixel_support_lattice(valid, rows, columns, device, dtype):
    """Declared M34 placement: the capture's own valid support, not the padded capture.

    The M33 receipt measured a constant lattice over the full capture as the worst placement recipe so
    far, because a padded capture puts the board somewhere inside it. This takes the bounding box of the
    valid pixels - the same support the lattice-free channel pools over - and maps the board's rows and
    columns onto it, bottom-first. It reads the raster mask only: no annotation, no fitted or
    learned quantity, and nothing about the truth of any cell.
    """
    lattices = []
    for index in range(valid.shape[0]):
        mask = valid[index, 0]
        height, width = mask.shape
        rows_hit, columns_hit = mask.any(dim=1), mask.any(dim=0)
        if not bool(rows_hit.any()):
            raise ValueError("the support lattice needs a non-empty valid mask")
        top = int(torch.argmax(rows_hit.to(torch.int8)))
        bottom = int(height-torch.argmax(rows_hit.flip(0).to(torch.int8)))
        left = int(torch.argmax(columns_hit.to(torch.int8)))
        right = int(width-torch.argmax(columns_hit.flip(0).to(torch.int8)))
        x0, x1 = left/width, right/width
        y0, y1 = top/height, bottom/height
        origin = torch.tensor([x0, y1], device=device, dtype=dtype)
        column = torch.tensor([(x1-x0)/columns, 0.0], device=device, dtype=dtype)
        row = torch.tensor([0.0, -(y1-y0)/rows], device=device, dtype=dtype)
        lattices.append(torch.stack((origin, column, row), 0))
    return torch.stack(lattices, 0)


def pixel_composed_lattice(lattice, valid, rows, columns, device, dtype,
                           weight=PIXEL_COMPOSED_WEIGHT):
    """Declared M40 geometry: the predicted lattice, half-corrected onto the capture's valid support.

    M34-M39 replaced the geometry the read is trained through with a prior computed from the raster alone,
    and every one ranked below the arm that samples its own predicted lattice. The first formulation of this helper mapped the
    predicted board box onto the support box outright - and that is provably the support lattice itself,
    because an affine lattice mapped affinely onto the support box *is* the lattice of that box, whatever
    it was before. That is why the declared form is a convex combination instead: the sampled geometry is
    `weight` parts the fully aligned lattice and `1-weight` parts the predicted lattice, with the declared
    constant `PIXEL_COMPOSED_WEIGHT`. The read therefore keeps its own geometry (and the gradient path to
    it) while the raster's support enters as a half-strength correction; it is the identity when the two
    boxes coincide, and it is neither endpoint by construction.
    """
    origin, column, row = lattice[:, 0], lattice[:, 1], lattice[:, 2]
    width = (columns*column[:, 0]).clamp_min(1e-3)
    height = (-rows*row[:, 1]).clamp_min(1e-3)
    boxes = []
    for index in range(valid.shape[0]):
        mask = valid[index, 0]
        height_px, width_px = mask.shape
        rows_hit, columns_hit = mask.any(dim=1), mask.any(dim=0)
        if not bool(rows_hit.any()):
            raise ValueError("the composed lattice needs a non-empty valid mask")
        support_top = int(torch.argmax(rows_hit.to(torch.int8)))
        support_bottom = int(height_px-torch.argmax(rows_hit.flip(0).to(torch.int8)))
        support_left = int(torch.argmax(columns_hit.to(torch.int8)))
        support_right = int(width_px-torch.argmax(columns_hit.flip(0).to(torch.int8)))
        boxes.append(torch.stack((torch.tensor([support_left/width_px, support_top/height_px],
                                               device=device, dtype=dtype),
                                  torch.tensor([support_right/width_px, support_bottom/height_px],
                                               device=device, dtype=dtype)), 0))
    support = torch.stack(boxes, 0)
    scale_x = ((support[:, 1, 0]-support[:, 0, 0])/width).clamp_min(1e-6)
    scale_y = ((support[:, 1, 1]-support[:, 0, 1])/height).clamp_min(1e-6)
    aligned_origin = torch.stack((support[:, 0, 0], support[:, 1, 1]), -1)
    aligned_column = torch.stack((column[:, 0]*scale_x, torch.zeros_like(column[:, 1])), -1)
    aligned_row = torch.stack((torch.zeros_like(row[:, 0]), row[:, 1]*scale_y), -1)
    blend = lambda predicted, aligned: (1.0-weight)*predicted+weight*aligned
    return torch.stack((blend(origin, aligned_origin), blend(column, aligned_column),
                        blend(row, aligned_row)), 1)


def support_crossing_shift(logits, lattice, valid, rows, columns, visible_rows):
    """Declared M42 decision rule: the raster's support sets each board's crossing level.

    Every arm that changed *where* the read samples lost ranking (M34, M40, M41). This changes the decision
    instead: the read keeps sampling its own predicted lattice, and the valid support enters only as a
    per-board vertical offset between the two boxes, expressed in the read's own rows. Each board's logits
    then have one constant removed, chosen so that the crossing of `0.0` sits where the support puts the top
    of the board. A constant per board cannot reorder cells inside that board, adds no parameter, fits
    nothing, and moves no sample: the sampled geometry and the gradient path to it are untouched.
    """
    support = pixel_support_lattice(valid, rows, columns, logits.device, logits.dtype)
    row_height = (-lattice[:, 2, 1]).clamp_min(1e-6)
    predicted_top = lattice[:, 0, 1]+rows*lattice[:, 2, 1]
    support_top = support[:, 0, 1]+rows*support[:, 2, 1]
    offset = ((predicted_top-support_top)/row_height).clamp(-rows, rows)
    profile = logits[:, :visible_rows].mean(dim=2)
    height = (profile > 0).sum(dim=1).to(logits.dtype)
    crossing_row = (height+offset).clamp(0, visible_rows-1)
    lower = crossing_row.floor().long().clamp(0, visible_rows-1)
    upper = (lower+1).clamp(max=visible_rows-1)
    fraction = (crossing_row-lower.to(logits.dtype)).unsqueeze(1)
    level = (profile.gather(1, lower[:, None])*(1-fraction)
             +profile.gather(1, upper[:, None])*fraction).squeeze(1)
    return logits-level[:, None, None]


def pixel_query_neighbours(statistics, rows, columns):
    """Each cell's statistics beside the mean of its four in-board neighbours.

    The declared form-4 variant gives the projection one cell of spatial context without moving
    any sample; a zero field would give exactly the published read-out, and the neighbour mean is
    a deterministic function of the same statistics.
    """
    grid = statistics.reshape(statistics.shape[0], rows, columns, -1).permute(0, 3, 1, 2)
    padded = F.pad(grid, (1, 1, 1, 1), mode="replicate")
    mean = (padded[:, :, :-2, 1:-1]+padded[:, :, 2:, 1:-1]+
            padded[:, :, 1:-1, :-2]+padded[:, :, 1:-1, 2:])/4
    return mean.permute(0, 2, 3, 1).reshape(statistics.shape[0], rows*columns, -1)


def cell_pixel_statistics(pixels, lattice, coordinates, offsets):
    """Deterministic per-cell colour and contrast statistics at a lattice.

    Nine sub-cell samples over the declared interior extent give twenty-seven channel values and
    three per-channel spreads - the feature class the committed pixel-ceiling read-out measured at
    0.9872 F1 on the deciding cells. It reads the raster and the lattice only: no annotation, no
    reference lattice, no decoded state, no operating point. Sampling through the model's own lattice
    makes
    this a measurement of the representation rather than of registration.
    """
    samples = sample_features(pixels, lattice, coordinates, offsets)[0]
    spread = samples.std(dim=2, unbiased=False)
    return torch.cat((samples.reshape(samples.shape[0], samples.shape[1], -1), spread), dim=-1)


class AxialDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        dimension, heads = config.dimension, config.heads
        self.row = nn.MultiheadAttention(dimension, heads, batch_first=True)
        self.column = nn.MultiheadAttention(dimension, heads, batch_first=True)
        self.context = nn.MultiheadAttention(dimension, heads, batch_first=True)
        self.norms = nn.ModuleList(nn.LayerNorm(dimension) for _ in range(4))
        self.ff = nn.Sequential(nn.Linear(dimension, 2*dimension), nn.GELU(), nn.Linear(2*dimension, dimension))
        self.rows = config.visible_rows+config.spawn_rows
        self.columns = config.columns

    def forward(self, cells, context, context_valid):
        batch, _, dimension = cells.shape
        value = self.norms[0](cells).reshape(batch*self.rows, self.columns, dimension)
        cells = cells+self.row(value, value, value, need_weights=False)[0].reshape_as(cells)
        value = self.norms[1](cells).reshape(batch, self.rows, self.columns, dimension).transpose(1, 2)
        value = value.reshape(batch*self.columns, self.rows, dimension)
        attended = self.column(value, value, value, need_weights=False)[0]
        cells = cells+attended.reshape(batch, self.columns, self.rows, dimension).transpose(1, 2).reshape_as(cells)
        cells = cells+self.context(self.norms[2](cells), context, context, key_padding_mask=~context_valid, need_weights=False)[0]
        return cells+self.ff(self.norms[3](cells))


class TetrisStateNet(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        dimension = config.dimension
        self.encoder = ImageEncoder(config)
        self.board_query = nn.Parameter(torch.randn(1, 1, dimension)*.02)
        self.board_reader = nn.MultiheadAttention(dimension, config.heads, batch_first=True)
        self.initial_box = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, 4))
        # Declared translation lever: the box head sees one global token, while the
        # measured placement residual is a board-dependent origin shift. This
        # zero-initialized projection adds the coarse feature map's spatial moments
        # (centroid and spread), so step zero is exactly the published function and the
        # paired control starts from the same tensors.
        self.support_box = None
        if config.lattice_support:
            self.support_box = nn.Linear(5, 4)
            nn.init.zeros_(self.support_box.weight)
            nn.init.zeros_(self.support_box.bias)
        # Declared per-stage lattice residual: the shared affine decode ties the origin to the
        # extent through one sigmoid and is refined before that sigmoid for only `refinements`
        # stages. This zero-initialized projection acts in decoded cell space at every stage, so
        # a stage's boundary can be pinned without moving the shared box. Zero init keeps step
        # zero exactly the published function.
        self.lattice_residual = None
        if config.lattice_residual:
            self.lattice_residual = nn.ModuleList(nn.Linear(4, 4) for _ in range(config.blocks))
            for layer in self.lattice_residual:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.box_refine = nn.ModuleList(nn.Linear(dimension, 4) for _ in range(config.refinements))
        self.row_embedding = nn.Embedding(config.visible_rows+config.spawn_rows, dimension)
        self.column_embedding = nn.Embedding(config.columns, dimension)
        row, column = torch.meshgrid(torch.arange(config.visible_rows+config.spawn_rows), torch.arange(config.columns), indexing="ij")
        self.register_buffer("coordinates", torch.stack((column+.5, row+.5), -1).reshape(-1, 2))
        self.register_buffer("row_ids", row.flatten())
        self.register_buffer("column_ids", column.flatten())
        y, x = torch.meshgrid(torch.tensor([-.35, 0., .35]), torch.tensor([-.35, 0., .35]), indexing="ij")
        self.register_buffer("base_offsets", torch.stack((x, y), -1).reshape(1, 1, 9, 2))
        self.offsets = nn.Linear(dimension, 18)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.offsets.bias)
        self.sample_reader = nn.Sequential(nn.Linear(9*dimension, dimension), nn.LayerNorm(dimension))
        self.decoders = nn.ModuleList(AxialDecoder(config) for _ in range(config.blocks))
        # Declared head-capacity lever: the published Linear(dim, 1) is replaced by a hidden layer
        # and a new output layer. The published layer's draw is consumed first on a throwaway
        # tensor, so the stream every later module reads is exactly the control's; the head itself
        # is then drawn and that post-head state is restored. At head_hidden 0 no tensor, parameter
        # or draw is added and the model is exactly the published one.
        # Declared read-path change (EXP-078): the decision sees the cell's own raster patch beside
        # the latent, projected by a learned map of its own. The fixed sample grid is a buffer, not a
        # parameter, so it is held out of the state dict; the published head's draw is consumed first
        # on a throwaway layer, so every other tensor keeps the paired control's initialization and
        # only the two evidence tensors and the wider head are new.
        self.cell_evidence = None
        self.occupancy_hidden = None
        if config.cell_evidence:
            grid = torch.linspace(-CELL_EVIDENCE_REACH, CELL_EVIDENCE_REACH, CELL_EVIDENCE_TAPS)
            self.register_buffer("cell_evidence_offsets",
                                 torch.stack(torch.meshgrid(grid, grid, indexing="ij"), -1)
                                 .reshape(1, 1, -1, 2), persistent=False)
        if config.head_hidden:
            discard = nn.Linear(dimension, 1)
            after_head = torch.get_rng_state()
            self.occupancy = nn.Sequential(nn.Linear(dimension, config.head_hidden), nn.GELU(),
                                           nn.Linear(config.head_hidden, 1))
            del discard
            torch.set_rng_state(after_head)
        elif config.cell_evidence:
            discard = nn.Linear(dimension, 1)
            after_head = torch.get_rng_state()
            width = CELL_EVIDENCE_TAPS*CELL_EVIDENCE_TAPS*3
            self.cell_evidence = nn.Sequential(nn.Linear(width, dimension), nn.SiLU(),
                                               nn.Linear(dimension, dimension))
            self.occupancy = nn.Linear(2*dimension, 1)
            del discard
            torch.set_rng_state(after_head)
        else:
            self.occupancy = nn.Linear(dimension, 1)
        self.semantic = nn.Linear(dimension, 8)
        self.observability = nn.Linear(dimension, 1)
        self.registration = nn.Linear(dimension, 1)
        self.layer_queries = nn.Parameter(torch.randn(1, 2, dimension)*.02)
        self.layer_reader = nn.MultiheadAttention(dimension, config.heads, batch_first=True)
        self.layer_type = nn.Linear(dimension, 8)  # absent plus seven types
        self.layer_known = nn.Linear(dimension, 1)
        self.pose_rotation = nn.Linear(dimension, 4)
        self.pose_column = nn.Linear(dimension, config.columns)
        self.pose_row = nn.Linear(dimension, config.visible_rows+config.spawn_rows)
        self.components = None
        if config.component_capacity:
            from .components import ComponentDecoder
            self.components = ComponentDecoder(dimension, config.heads)
            if config.component_identity_readout == "shared":
                # Declared lever: piece identity reads through the cell-type head.
                self.components.share_type_readout(self.semantic)
            elif config.component_identity_readout == "prototype":
                # Declared lever: per-class image queries, so discrimination is possible
                # by construction rather than through one collapsed role vector.
                self.components.use_prototype_readout()
            elif config.component_identity_readout == "positional":
                # Declared lever: per-position image queries on top of the validated class
                # and hold banks, so the position axis can carry information too.
                self.components.use_positional_queries()
            if config.component_endpoint_term == "separate":
                # Declared lever: the endpoint is its own binary decision, outside the
                # piece softmax, so a constant piece class cannot hide behind it.
                self.components.use_factorized_endpoint()
            elif config.component_endpoint_term == "length":
                # Declared lever: one queue-length decision per case replaces the
                # per-position endpoint question.
                self.components.use_length_distribution()
        # Last initialization preserves common seeded tensors in paired studies.
        self.layer_evidence = None
        if config.layer_evidence:
            from .layer_evidence import LayerEvidence
            self.layer_evidence = LayerEvidence(dimension)
        # Declared representation lever: the occupancy read-out sees its eight lattice
        # neighbors, so a cell's decision can use the local edge it sits on. The final
        # projection is zero-initialized, which makes step zero exactly the published
        # function and gives the paired control the same starting tensors.
        self.occupancy_detail_tap = None
        # Declared stencil form: the four quarter-cell positions of a 2x2 grid inside
        # each cell, in the lattice's own units. Kept out of the state dict so both
        # arms carry identical keys except the projection itself.
        self.register_buffer("detail_stencil", torch.tensor([[-.25, -.25], [.25, -.25],
                                                             [-.25, .25], [.25, .25]]).reshape(1, 1, 4, 2),
                             persistent=False)
        # Declared span form: the same three offsets the tap uses when the row-span arm is on, kept out of
        # the state dict so both arms carry identical keys except the projection itself.
        self.register_buffer("tap_span", torch.tensor(TAP_SPAN).reshape(1, 1, 3, 2), persistent=False)
        if config.occupancy_detail:
            # Declared precision lever: the occupancy read-out also sees the stride-2
            # first-stage feature at the cell center (or, in the declared stencil or row-span form,
            # its four in-cell samples or its three row samples), a sharper sample than the decoder latent.
            # The projection is zero-initialized, so step zero is exactly the published
            # function and the paired control starts from the same tensors.
            samples = 4 if config.occupancy_detail_stencil else 3 if config.occupancy_tap_span else 1
            self.occupancy_detail_tap = nn.Linear(config.widths[0]*samples, dimension)
            nn.init.zeros_(self.occupancy_detail_tap.weight)
            nn.init.zeros_(self.occupancy_detail_tap.bias)
        # Declared sampling geometry: a constant shift of every tap sample, in cell units, rows
        # bottom-first. Unlike the deformation field this is not learned - it is a declaration about
        # where the read looks - so it is a non-persistent buffer and the state dict is unchanged;
        # at 0 the added constant is exactly zero and the arm is the published function.
        self.register_buffer("tap_offset",
                             torch.tensor([[[[0.0, float(config.occupancy_offset_rows)]]]]),
                             persistent=False)
        self.occupancy_resolution_branch = None
        if config.occupancy_resolution:
            # Declared resolution lever: a stride-1 source for the same zero-initialized
            # projection, so the tap can read pixel resolution instead of the encoder's
            # stride-2 feature. It exists only on the levered arm and the projection stays
            # zero-initialized, which keeps step zero exactly the published function.
            self.occupancy_resolution_branch = nn.Conv2d(3, config.widths[0], 3, padding=1)
        self.occupancy_neighborhood = None
        if config.occupancy_context:
            self.occupancy_neighborhood = nn.Sequential(
                nn.Conv2d(dimension, dimension, 3, padding=1, bias=False),
                nn.GroupNorm(8, dimension), nn.SiLU(),
                nn.Conv2d(dimension, dimension, 1))
            nn.init.zeros_(self.occupancy_neighborhood[-1].weight)
            nn.init.zeros_(self.occupancy_neighborhood[-1].bias)
        # Declared read-out lever: a lattice-agnostic occupancy channel. It reads the encoder's
        # image-level context and fixed cell coordinates, never the predicted lattice, so it is
        # identical at every decoder stage. The gate starts at exactly zero and the projections are
        # zero-initialized, so step zero is bitwise the published read-out; as the gate moves to 1
        # the published lattice-sampled path (and its detail tap) is replaced by this channel.
        # Constructed last so the published tensors draw the same seeded values in paired studies.
        self.occupancy_lattice_free = None
        self.occupancy_lattice_gate = None
        if config.occupancy_lattice_free:
            # Only the output projection is zeroed: zeroing the hidden layer too leaves every
            # activation at exactly zero and every gradient at exactly zero, so the head could
            # only ever learn a constant - a declared channel that never reads its input
            # (V-143). Zeroing the output keeps step zero bitwise identical either way.
            self.occupancy_lattice_free = nn.Sequential(nn.Linear(dimension, dimension), nn.SiLU(),
                                                        nn.Linear(dimension, 1))
            nn.init.zeros_(self.occupancy_lattice_free[2].weight)
            nn.init.zeros_(self.occupancy_lattice_free[2].bias)
            # The gate belongs to the replacement form; the summed form has no scale to learn, and an
            # unused parameter would carry no optimizer state (V-143), so it is not built at all.
            self.occupancy_lattice_gate = (nn.Parameter(torch.zeros(1))
                                           if config.occupancy_lattice_free == 1 else None)
        # Declared detail for the free channel: a coarse local stencil sampled on the *fixed* lattice, so it
        # carries locality without the predicted lattice's registration error. Five taps - the cell's own coarse
        # box and its four neighbours - read from the dimension-wide coarse feature map at equal divisions of
        # the capture, plus the cell's own row and column embeddings so it knows where it is. Only the output
        # projection is zeroed (V-143), and it is built last so arms without it draw identical values.
        self.occupancy_free_stencil = None
        if config.occupancy_free_stencil:
            self.occupancy_free_stencil = nn.Sequential(
                nn.Linear(6*dimension, dimension), nn.SiLU(), nn.Linear(dimension, 1))
            nn.init.zeros_(self.occupancy_free_stencil[2].weight)
            nn.init.zeros_(self.occupancy_free_stencil[2].bias)
        # Declared capacity lever: one correction of the decoded lattice per board, predicted from
        # the board token and applied identically at every stage - origin offset in cells along the
        # decoded axes plus a log-scale per axis. It is board-conditioned rather than per-stage, so
        # the stages share one correction. Every tensor starts at exactly zero, which keeps step zero
        # bitwise the published function; constructed last so published tensors keep their seeds.
        self.lattice_board_refine = None
        if config.lattice_board_refine:
            # Output projection only, for the same reason as the lattice-free channel: zeroing the
            # hidden layer as well leaves the correction a constant 4-vector for every board, so the
            # declared per-board capacity was never read (V-143).
            self.lattice_board_refine = nn.Sequential(nn.Linear(dimension, 64), nn.SiLU(),
                                                      nn.Linear(64, 4))
            nn.init.zeros_(self.lattice_board_refine[2].weight)
            nn.init.zeros_(self.lattice_board_refine[2].bias)
        # Declared registration lever: a per-cell deformation field, predicted from the same
        # first-stage feature the tap reads and sampled at the decoded cell centres, moves each
        # tap sample by at most one cell. The field's own convolution is zero-initialized, so step
        # zero samples exactly where the published function samples and the paired control starts
        # from identical tensors; unlike a box or lattice correction it is local, so it can follow
        # per-cell misalignment without moving the placement the geometry term is judged on.
        self.occupancy_deform = None
        self.occupancy_deform_coarse = None
        if config.occupancy_deform:
            self.occupancy_deform = nn.Conv2d(config.widths[0], 2, 3, padding=1)
            nn.init.zeros_(self.occupancy_deform.weight)
            nn.init.zeros_(self.occupancy_deform.bias)
            if config.occupancy_deform in (2, 3):
                # Coarse level: predicted at the pooled resolution so its window covers a board
                # neighbourhood, then upsampled to the fine map and sampled at the same cell
                # centres. Zero-initialized like the fine level, so step zero is the published
                # function and the fine arm is a strict prefix of this one.
                self.occupancy_deform_coarse = nn.Conv2d(config.widths[0], 2, 3, padding=1)
                nn.init.zeros_(self.occupancy_deform_coarse.weight)
                nn.init.zeros_(self.occupancy_deform_coarse.bias)
        # Declared read-out lever: each cell's occupancy feature also sees the column it stands in,
        # as the mean cell feature strictly below and strictly above it plus the spans they cover.
        # The evidence that motivates it (M4_OCCUPANCY_PLACED.md) is that the objective's only
        # profitable displacement was a read of the material below the cell; putting that material
        # beside the cell means no displacement has to be bought at all. Zero-initialized, so step
        # zero is exactly the published function and the paired control starts from the same
        # tensors.
        self.occupancy_pixel_query = None
        if config.occupancy_pixel_query:
            # Declared representation lever: deterministic per-cell colour and contrast statistics,
            # computed at the model's own predicted lattice from the prepared raster only. The
            # projection is zero-initialised, so step zero is bit-identical to the published
            # function and the arm is strictly additive against its matched control.
            features = PIXEL_QUERY_FEATURES*(2 if config.occupancy_pixel_query in (4, 5, 8, 9, 10, 13, 15)
                                             else 1)
            if config.occupancy_pixel_query in (11, 12):
                features = PIXEL_QUERY_FEATURES+PIXEL_QUERY_STENCIL_FEATURES
            if config.occupancy_pixel_query in (3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15):
                # Declared form-3 variant: the same zero-initialized projection with one hidden
                # layer, so only capacity changes. The output stays at zero, so step zero is the
                # published function and the arm is strictly additive.
                # declared m38 capacity arm: the fused read's hidden width doubles from 64 to 128, with
                # the same inputs and the same zero-initialised output, so step zero is the published
                # function and only the read's capacity changes.
                hidden = 128 if config.occupancy_pixel_query == 12 else 64
                self.occupancy_pixel_query = nn.Sequential(
                    nn.Linear(features, hidden), nn.SiLU(), nn.Linear(hidden, dimension))
                nn.init.zeros_(self.occupancy_pixel_query[2].weight)
                nn.init.zeros_(self.occupancy_pixel_query[2].bias)
            else:
                self.occupancy_pixel_query = nn.Linear(features, dimension)
                nn.init.zeros_(self.occupancy_pixel_query.weight)
                nn.init.zeros_(self.occupancy_pixel_query.bias)
            x, y = torch.meshgrid(torch.tensor([-PIXEL_QUERY_EXTENT, 0., PIXEL_QUERY_EXTENT]),
                                  torch.tensor([-PIXEL_QUERY_EXTENT, 0., PIXEL_QUERY_EXTENT]),
                                  indexing="ij")
            self.register_buffer("pixel_query_offsets",
                                 torch.stack((x, y), -1).reshape(1, 1, PIXEL_QUERY_SAMPLES, 2),
                                 persistent=False)
        # declared m44 edge ring: the cell's own four edge midpoints at pixel resolution through a
        # zero-initialized projection, so step zero is the published function and the arm is strictly
        # additive. The offsets are exactly half a cell outwards, which the declared in-cell grid never
        # reaches; nothing is learned about where they sit and no annotation is read.
        # declared m45 interior contrast: the same four edge midpoints, expressed against the cell's
        # own interior mean per channel, so a board-wide background transition lifts both sides and
        # cancels in the difference. Zero-initialized, so step zero is the published function; the ring
        # offsets are exactly half a cell out and the interior is the declared in-cell grid.
        self.occupancy_pixel_contrast = None
        if config.occupancy_pixel_contrast:
            self.occupancy_pixel_contrast = nn.Linear(PIXEL_QUERY_EDGE_FEATURES, dimension)
            nn.init.zeros_(self.occupancy_pixel_contrast.weight)
            nn.init.zeros_(self.occupancy_pixel_contrast.bias)
            ring = torch.tensor([[-.5, 0.], [.5, 0.], [0., -.5], [0., .5]]).reshape(
                1, 1, PIXEL_QUERY_EDGE_SAMPLES, 2)
            self.register_buffer("pixel_query_contrast_offsets", ring, persistent=False)
        # declared m46 edge-gated contrast: the same ring contrasts, passed only in proportion to how far
        # each channel's contrast exceeds that cell's own in-cell spread. Where a cell and its ring are both
        # plain background the spread is small and the contrast is smaller still, so the gate closes and the
        # absolute statistics - the level evidence M45 spent - remain the only evidence. Where a local edge
        # exists the excess is positive and the contrast passes. Zero-initialized projection, so step zero is
        # the published function; the ring offsets are the declared half-cell midpoints, held out of the state.
        self.occupancy_pixel_edge_gate = None
        if config.occupancy_pixel_edge_gate:
            self.occupancy_pixel_edge_gate = nn.Linear(PIXEL_QUERY_GATE_FEATURES, dimension)
            nn.init.zeros_(self.occupancy_pixel_edge_gate.weight)
            nn.init.zeros_(self.occupancy_pixel_edge_gate.bias)
            gated_ring = torch.tensor([[-.5, 0.], [.5, 0.], [0., -.5], [0., .5]]).reshape(
                1, 1, PIXEL_QUERY_EDGE_SAMPLES, 2)
            self.register_buffer("pixel_query_gate_offsets", gated_ring, persistent=False)
        self.occupancy_pixel_edge = None
        if config.occupancy_pixel_edge:
            self.occupancy_pixel_edge = nn.Linear(PIXEL_QUERY_EDGE_FEATURES, dimension)
            nn.init.zeros_(self.occupancy_pixel_edge.weight)
            nn.init.zeros_(self.occupancy_pixel_edge.bias)
            edges = torch.tensor([[-.5, 0.], [.5, 0.], [0., -.5], [0., .5]]).reshape(
                1, 1, PIXEL_QUERY_EDGE_SAMPLES, 2)
            self.register_buffer("pixel_query_edge_offsets", edges, persistent=False)
        # Declared level freedom (M30): a strictly positive scale (1+tanh) and a bias on the
        # declared projection, both exactly identity at step zero, so step zero stays bit-identical
        # and the ordering can only change if the scale crossed zero, which the form precludes.
        self.pixel_query_level = None
        if config.pixel_query_level:
            self.pixel_query_level = nn.Parameter(torch.zeros(2))
        # Declared supervision-free read standardisation (M30): a gated board standardisation, exactly the
        # published logits at step zero, whose gate is learned through the same loss.
        self.read_calibration = None
        if config.occupancy_read_standardise:
            self.read_calibration = nn.Parameter(torch.zeros(1))
        self.occupancy_column = None
        if config.occupancy_column:
            self.occupancy_column = nn.Linear(2*dimension+2, dimension)
            nn.init.zeros_(self.occupancy_column.weight)
            nn.init.zeros_(self.occupancy_column.bias)

    @staticmethod
    def support_moments(coarse):
        """Normalized spatial moments of the coarse feature energy, shape [batch, 5]."""
        energy = coarse.mean(1).relu()
        total = energy.sum((1, 2), keepdim=True).clamp_min(1e-6)
        weights = energy/total
        height, width = energy.shape[-2:]
        xs = ((torch.arange(width, device=energy.device, dtype=energy.dtype)+.5)/width*2-1).view(1, 1, width)
        ys = ((torch.arange(height, device=energy.device, dtype=energy.dtype)+.5)/height*2-1).view(1, height, 1)
        column = (weights*xs).sum((1, 2))
        row = (weights*ys).sum((1, 2))
        spread_x = (weights*(xs-column[:, None, None])**2).sum((1, 2)).clamp_min(0).sqrt()
        spread_y = (weights*(ys-row[:, None, None])**2).sum((1, 2)).clamp_min(0).sqrt()
        return torch.stack((column, row, spread_x, spread_y,
                            torch.log1p(energy.mean((1, 2)))), -1)

    def forward(self, pixels, valid):
        """The ordinary read: pixels and a validity mask, and nothing an annotation supplies."""
        return self._run(pixels, valid, None)

    def forward_at_frame(self, pixels, valid, lattice):
        """The same read at a frame the caller measured; a declared instrument, not the shipped path.

        A read is scored *at a lattice*, and the predicted lattice is the read's largest measured
        error term (EXP-029/EXP-132).  This entry feeds the four numbers that fix a board's
        rectangle into the sampling itself, so the read's evidence exists at the cells it is asked
        about rather than at the cells its own decoder guessed.  It is an input, not a
        post-transform: nothing is resampled and no weight moves.  It carries its own name because
        `forward` is pinned as the pixel-only path (the guard that keeps an annotation's geometry
        out of ordinary inference); a frame reaches this entry only as a measurement, and the
        returned `lattice` is the granted one, so a caller can verify what was sampled.

        The declared lattice levers (residual, board refinement) are skipped while a frame is
        granted: they exist to move the *predicted* box and would otherwise silently re-displace a
        frame the caller measured.
        """
        return self._run(pixels, valid, lattice)

    def _run(self, pixels, valid, lattice=None):
        """One forward pass; `lattice` replaces the predicted frame when it is given."""
        check(pixels.ndim == 4 and pixels.shape[1] == 3 and pixels.is_floating_point(), "expected BCHW floating RGB")
        batch, _, height, width = pixels.shape
        check(1 <= batch <= self.config.max_batch and height*width <= self.config.max_pixels,
              "input batch/pixel budget exceeded")
        check(min(height, width) >= 16 and height % 16 == 0 and width % 16 == 0, "pad image dimensions to multiples of 16")
        check(valid.shape == (batch, 1, height, width) and valid.dtype == torch.bool, "valid-pixel mask required")
        check(bool(valid.flatten(1).any(1).all()) and bool(torch.isfinite(pixels).all()), "nonfinite/empty input")
        granted = None
        if lattice is not None:
            check(isinstance(lattice, torch.Tensor) and lattice.shape == (batch, 3, 2)
                  and lattice.is_floating_point() and bool(torch.isfinite(lattice).all()),
                  "a granted lattice is one finite 3x2 float tensor per board")
            granted = lattice.to(device=pixels.device, dtype=pixels.dtype)

        detail, coarse, context_valid, first = self.encoder(pixels, valid)
        context = coarse.flatten(2).transpose(1, 2)
        context = context+spatial_encoding(*coarse.shape[-2:], self.config.dimension, pixels.device, pixels.dtype)
        context_valid = context_valid.flatten(1)
        board = self.board_reader(self.board_query.expand(batch, -1, -1), context, context,
                                  key_padding_mask=~context_valid, need_weights=False)[0]
        raw_box = self.initial_box(board[:, 0])
        if self.support_box is not None:
            raw_box = raw_box+self.support_box(self.support_moments(coarse))
        refinement = (None if self.lattice_board_refine is None
                      else self.lattice_board_refine(board[:, 0]))
        refinement = (None if self.lattice_board_refine is None
                      else self.lattice_board_refine(board[:, 0]))
        cells = (self.row_embedding(self.row_ids)+self.column_embedding(self.column_ids))[None].expand(batch, -1, -1)
        stages = []
        for index, decoder in enumerate(self.decoders):
            if index < len(self.box_refine):
                raw_box = raw_box+.2*torch.tanh(self.box_refine[index](board[:, 0]+cells.mean(1)))
            if granted is not None:
                lattice = granted
            else:
                lattice = decode_lattice(raw_box)
                if self.lattice_residual is not None:
                    lattice = apply_lattice_residual(lattice, self.lattice_residual[index](raw_box))
                if refinement is not None:
                    lattice = apply_lattice_residual(lattice, refinement)
            offsets = self.base_offsets+.1*torch.tanh(self.offsets(cells+board)).reshape(batch, -1, 9, 2)
            sampled, points = sample_features(detail, lattice, self.coordinates, offsets)
            cells = decoder(cells+self.sample_reader(sampled.flatten(2)), context, context_valid)
            combined = torch.cat((cells, context), dim=1)
            combined_valid = torch.cat((torch.ones(cells.shape[:2], dtype=torch.bool, device=pixels.device), context_valid), dim=1)
            layers = self.layer_reader(self.layer_queries.expand(batch, -1, -1)+board,
                                       combined, combined, key_padding_mask=~combined_valid, need_weights=False)[0]
            layer_cells = None
            if self.layer_evidence is not None:
                layer_cells, local_layers = self.layer_evidence(cells)
                layers = layers+local_layers
            rows, columns = self.config.visible_rows+self.config.spawn_rows, self.config.columns
            occupancy_features = cells
            occupancy_deform_offsets = None
            occupancy_applied_offsets = None
            if self.occupancy_detail_tap is not None:
                offsets = (self.detail_stencil if self.config.occupancy_detail_stencil else
                           self.tap_span if self.config.occupancy_tap_span else
                           torch.zeros(1, 1, 1, 2, device=pixels.device, dtype=pixels.dtype))
                if self.occupancy_deform is not None:
                    zero = torch.zeros(1, 1, 1, 2, device=pixels.device, dtype=pixels.dtype)
                    shift = deform_offsets(sample_features(
                        self.occupancy_deform(first), lattice, self.coordinates, zero
                    )[0].reshape(batch, rows*columns, 1, 2))
                    if self.occupancy_deform_coarse is not None:
                        pooled = F.avg_pool2d(first, 8, ceil_mode=True)
                        coarse = F.interpolate(self.occupancy_deform_coarse(pooled),
                                               size=first.shape[-2:], mode="bilinear",
                                               align_corners=False)
                        shift = shift+deform_offsets(sample_features(
                            coarse, lattice, self.coordinates, zero
                        )[0].reshape(batch, rows*columns, 1, 2), DEFORM_WIDE_LIMIT)
                        shift = shift.clamp(-DEFORM_REACH, DEFORM_REACH)
                    if self.config.occupancy_deform == 3:
                        # Declared constant-mode bar: the field is de-meaned across the board before it
                        # is applied, so the board-wide translation is exactly zero by construction and
                        # only per-cell displacement remains expressible. Nothing in the objective can
                        # buy a re-centred read-out through this arm, and step zero is still the
                        # published function because a zero field has zero mean.
                        shift = shift-shift.mean(dim=1, keepdim=True)
                    occupancy_deform_offsets = shift.reshape(batch, rows*columns, 2)
                    offsets = offsets+shift
                # The declared constant geometry, added after any learned field so the field keeps
                # meaning "what was learned" and this keeps meaning "what was declared".
                offsets = offsets+self.tap_offset
                centers = sample_features(first, lattice, self.coordinates, offsets)[0]
                sample = centers.flatten(2)
                # The tap's offsets as applied, so a measurement can bind "what the arm wrote"
                # to "what it sampled" instead of assuming them equal. Only a single-sample tap
                # applies one vector per cell; the stencil reads several fixed samples around the
                # cell, so a single applied vector does not exist and is not reported (V-118).
                if not self.config.occupancy_detail_stencil and not self.config.occupancy_tap_span:
                    occupancy_applied_offsets = (offsets+torch.zeros(
                        batch, rows*columns, 1, 2, device=pixels.device, dtype=pixels.dtype
                    )).reshape(batch, rows*columns, 2)
                if self.occupancy_resolution_branch is not None:
                    fine = self.occupancy_resolution_branch((2*pixels-1)*valid)
                    fine = sample_features(fine, lattice, self.coordinates, torch.zeros(
                        1, 1, 1, 2, device=pixels.device, dtype=pixels.dtype))[0]
                    sample = sample+fine.flatten(2)
                occupancy_features = occupancy_features+self.occupancy_detail_tap(sample)
            if self.occupancy_column is not None:
                # Declared read-out: the cell's own column, summarised below and above it. It reads
                # the decoder's cell features at the cell, so it never moves a sample.
                occupancy_features = occupancy_features+self.occupancy_column(
                    column_context(cells, rows, columns))
            if self.occupancy_neighborhood is not None:
                neighborhood = cells.reshape(batch, rows, columns, self.config.dimension).permute(0, 3, 1, 2)
                # Declared stacking lever: the two residuals are summed, so turning both taps on
                # adds their information instead of letting the context block overwrite the detail
                # tap. With either tap alone this is byte-identical to the published composition.
                occupancy_features = occupancy_features+self.occupancy_neighborhood(neighborhood).permute(0, 2, 3, 1).reshape(batch, rows*columns, self.config.dimension)
            if self.occupancy_pixel_query is not None:
                # Declared representation lever: the read-out is given the raster at this stage's
                # own placement, so the features exist exactly where the model believes the cell
                # is. The projection is zero-initialized, so at step zero this adds exactly zero.
                if self.config.occupancy_pixel_query == 6:
                    placement = pixel_fixed_lattice(rows, columns, pixels.device, pixels.dtype)
                elif self.config.occupancy_pixel_query in (7, 15):
                    placement = pixel_support_lattice(valid, rows, columns,
                                                      pixels.device, pixels.dtype)
                elif self.config.occupancy_pixel_query == 14:
                    # declared m40 composed geometry: the predicted lattice stays the sampled geometry, so
                    # the read is still a function of what the network predicts, and the raster's valid
                    # support enters only as a per-board correction composed with it. no parameter, nothing
                    # fitted, and the identity whenever the predicted box already sits on the support.
                    placement = pixel_composed_lattice(lattice, valid, rows, columns,
                                                      pixels.device, pixels.dtype)
                else:
                    placement = lattice
                statistics = cell_pixel_statistics(pixels, placement, self.coordinates,
                                                   self.pixel_query_offsets)
                if self.config.occupancy_pixel_query == 13:
                    # declared m39 dual-placement read: the same thirty statistics sampled twice - once at
                    # the decoder's own predicted lattice, where the model believes the cells are, and once
                    # at the capture's support lattice, where the raster says the board sits. The pair is the
                    # placement-consistency signal itself: identical placements give identical halves, and a
                    # disagreement between them is the placement the read would otherwise have to guess.
                    # Both halves are deterministic functions of the raster and of geometry the model
                    # already carries; nothing is fitted and the boundary is untouched.
                    support = pixel_support_lattice(valid, rows, columns, pixels.device, pixels.dtype)
                    statistics = torch.cat((statistics,
                                            cell_pixel_statistics(pixels, support, self.coordinates,
                                                                  self.pixel_query_offsets)), dim=-1)
                elif self.config.occupancy_pixel_query in (11, 12):
                    # declared m37 fusion: the coarse channel's own contrast stencil, read exactly as the
                    # lattice-free arm declares it (a fixed coarse box lattice, each box against the mean and
                    # spread of its own 5x5 neighbourhood, so a board-wide gain or offset cancels), then
                    # summarised per cell by channel mean and channel spread over the five taps. it reads the
                    # encoder's coarse map and the raster-derived lattice; nothing is fitted here, and
                    # nothing about the scene is read.
                    grid = F.adaptive_avg_pool2d(coarse, (rows+2, columns+2))
                    grid = stencil_contrast(grid)
                    taps = (grid[:, :, 1:-1, 1:-1], grid[:, :, :-2, 1:-1], grid[:, :, 2:, 1:-1],
                            grid[:, :, 1:-1, :-2], grid[:, :, 1:-1, 2:])
                    summary = torch.stack([tap.mean(dim=1) for tap in taps] +
                                          [tap.std(dim=1, unbiased=False) for tap in taps], dim=-1)
                    statistics = torch.cat((statistics,
                                            summary.reshape(statistics.shape[0], -1,
                                                            PIXEL_QUERY_STENCIL_FEATURES)), dim=-1)
                elif self.config.occupancy_pixel_query in (8, 10, 15):
                    # declared m35 contrast read: each statistic beside its deviation from the sample's
                    # own mean over the lattice, so the projection sees the board's internal contrast as
                    # well as its level. the mean comes from the sample itself, never from a population
                    # or from any scored cell.
                    statistics = torch.cat((statistics, statistics-statistics.mean(dim=1,
                                                                                 keepdim=True)), dim=-1)
                elif self.config.occupancy_pixel_query == 9:
                    # declared m36 spread-normalised contrast: each statistic against the sample's own mean
                    # and spread over the lattice, so a board-wide gain or offset on any statistic cancels
                    # exactly in the ratio - the declared stencil rule of m23 applied to these statistics.
                    # both moments come from the sample itself, never from a population or scored cell.
                    mean = statistics.mean(dim=1, keepdim=True)
                    spread = statistics.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
                    statistics = torch.cat((statistics, (statistics-mean)/spread), dim=-1)
                elif self.config.occupancy_pixel_query == 2:
                    statistics = pixel_query_centre(statistics)
                elif self.config.occupancy_pixel_query in (4, 5):
                    statistics = torch.cat((statistics, pixel_query_neighbours(
                        statistics, rows, columns)), dim=-1)
                projected = self.occupancy_pixel_query(statistics)
                if self.pixel_query_level is not None:
                    projected = ((1+torch.tanh(self.pixel_query_level[0]))*projected
                                 +self.pixel_query_level[1])
                occupancy_features = occupancy_features+projected
                if self.config.occupancy_pixel_sole:
                    # declared m47 routing: the restriction work has been measuring, not a new
                    # feature. the occupancy head's input becomes the raster projection itself, so
                    # no decoder-latent path reaches the decision and the thirty declared
                    # statistics alone must order the cells. no tensor is added, created or
                    # zeroed: the arm carries exactly the published parameter set, and it is not
                    # the published function at step zero - that is the point of the arm.
                    occupancy_features = projected
                if self.occupancy_pixel_contrast is not None:
                    # declared m45 representation: each of the cell's four edge midpoints minus the
                    # cell's own interior mean for that channel, so a board-wide background
                    # transition - which lifts the interior and the ring together - cancels in the
                    # difference and only the cell's own step against its surroundings remains.
                    # nothing is fitted about where either sample sits, and the projection is
                    # zero-initialized, so step zero is the published function.
                    interior = sample_features(pixels, placement, self.coordinates,
                                              self.pixel_query_offsets)[0].mean(dim=2)
                    ring = sample_features(pixels, placement, self.coordinates,
                                           self.pixel_query_contrast_offsets)[0]
                    contrast = (ring-interior[:, :, None, :]).reshape(
                        ring.shape[0], ring.shape[1], -1)
                    occupancy_features = occupancy_features+self.occupancy_pixel_contrast(contrast)
                if self.occupancy_pixel_edge_gate is not None:
                    # declared m46 representation: the ring contrast passes only where it exceeds the
                    # cell's own in-cell spread, and the gate is graded rather than binary so the
                    # read keeps how far past its own floor the edge is. the spread is the same
                    # statistic the standardised read already divides by, and the floor below is the
                    # constant that division already uses - nothing is chosen from a scored row.
                    # zero-initialized projection, so step zero is the published function.
                    interior_samples = sample_features(pixels, placement, self.coordinates,
                                                      self.pixel_query_offsets)[0]
                    interior = interior_samples.mean(dim=2)
                    spread = interior_samples.std(dim=2, unbiased=False)
                    ring = sample_features(pixels, placement, self.coordinates,
                                           self.pixel_query_gate_offsets)[0]
                    contrast = ring-interior[:, :, None, :]
                    strength = contrast.abs()
                    # the read's own floor appears in the numerator too, so a cell whose contrast and
                    # spread are both at that floor passes exactly nothing instead of amplifying float
                    # noise through the division.
                    gate = ((strength-spread[:, :, None, :]-1e-6).clamp_min(0)
                            / (strength+spread[:, :, None, :]+1e-6)).clamp_max(1.0)
                    gated = torch.cat((
                        (contrast*gate).reshape(ring.shape[0], ring.shape[1], -1),
                        gate.mean(dim=2)), dim=-1)
                    occupancy_features = occupancy_features+self.occupancy_pixel_edge_gate(gated)
                if self.occupancy_pixel_edge is not None:
                    # declared m44 representation: the raster's value on each of this cell's four
                    # edge midpoints, so the read can see whether the fill stops at this cell's
                    # boundary instead of inferring that from interior statistics alone. the edges
                    # are read at the same declared placement, nothing is fitted about where they
                    # sit, and the zero-initialized projection keeps step zero the published
                    # function.
                    edges = sample_features(pixels, placement, self.coordinates,
                                            self.pixel_query_edge_offsets)[0]
                    occupancy_features = occupancy_features+self.occupancy_pixel_edge(
                        edges.reshape(edges.shape[0], edges.shape[1], -1))
            if self.cell_evidence is not None:
                # The cell's own raster, sampled on the grid at this stage's lattice, flattened and
                # projected; joined with the latent so the head can weigh a boundary inside the cell
                # against everything the decoder already carries. Nothing is averaged here.
                patch = sample_features(pixels, lattice, self.coordinates,
                                        self.cell_evidence_offsets)[0]
                occupancy_features = torch.cat((
                    occupancy_features,
                    self.cell_evidence(patch.reshape(batch, rows*columns, -1))), -1)
            occupancy_logits = self.occupancy(occupancy_features).reshape(batch, rows, columns)
            if self.read_calibration is not None:
                occupancy_logits = standardise_board(occupancy_logits, self.config.visible_rows,
                                                     torch.tanh(self.read_calibration))
            if self.config.occupancy_read_level:
                # Declared M31 mechanism change: the board's own standardised read *is* the read, so the
                # unchanged global boundary lands at each board's own level by construction rather than at
                # a free offset. No parameter and no gate; the ordering inside a board does not move.
                occupancy_logits = standardise_board(occupancy_logits, self.config.visible_rows,
                                                     occupancy_logits.new_tensor(1.0))
            occupancy_parts = None
            if self.occupancy_lattice_free is not None:
                weight = context_valid.float()[:, :, None]
                pooled = (context*weight).sum(1)/weight.sum(1).clamp_min(1)
                free = ((self.row_embedding(self.row_ids)+self.column_embedding(self.column_ids))[None]
                        +pooled[:, None])
                channel = self.occupancy_lattice_free(free).reshape(batch, rows, columns)
                local_read = None
                if self.occupancy_free_stencil is not None:
                    # The coarse map is divided into equal boxes over the capture - a fixed lattice, never the
                    # decoded one - and each cell reads its own box plus its four neighbours. Coarse because a
                    # box average is insensitive to the sub-cell misplacement that made pixel-local features
                    # fail, and fixed because nothing here depends on where the decoder put the board.
                    grid = F.adaptive_avg_pool2d(coarse, (rows+2, columns+2))
                    if self.config.occupancy_free_stencil == 3:
                        # Declared scale-invariant contrast (M23): each box is expressed against the mean and spread of
                        # its own 5x5 coarse neighbourhood before the taps are taken, so a board-wide offset cancels in
                        # the difference and a board-wide rescaling cancels in the ratio - by construction, not by a
                        # post-hoc subtraction. The M22 form carried 82% of its magnitude as a board-wide level; this
                        # one cannot carry any. The neighbourhood is pooled from the fixed lattice only, so the
                        # statistic never touches the decoded board.
                        grid = stencil_contrast(grid)
                    taps = (grid[:, :, 1:-1, 1:-1], grid[:, :, :-2, 1:-1], grid[:, :, 2:, 1:-1],
                            grid[:, :, 1:-1, :-2], grid[:, :, 1:-1, 2:])
                    stencil = torch.cat([tap.permute(0, 2, 3, 1).reshape(batch, rows*columns, -1)
                                         for tap in taps], -1)
                    where = (self.row_embedding(self.row_ids)+self.column_embedding(self.column_ids))[None]
                    local_read = self.occupancy_free_stencil(torch.cat(
                        (stencil, where.expand(batch, rows*columns, -1)), -1)).reshape(batch, rows, columns)
                    if self.config.occupancy_free_stencil in (2, 3):
                        # Declared constant-mode bar (M22): the local read is de-meaned across the board before it
                        # reaches the sum, so it can only say what is local - a board-wide level is not expressible
                        # in it and cannot be bought through it. Measured need: the un-de-meaned form moved the
                        # summed read's level (its F1@0 came from the operating point, not from local detail) and the
                        # crossing rule, which derives a per-board level, could not use it.
                        # the mean is taken over the visible board, which is the population every measurement scores,
                        # not over the spawn rows above it - de-meaning the wider tensor leaves a level inside the
                        # window that is actually read.
                        visible = self.config.visible_rows
                        local_read = local_read-local_read[:, :visible].mean(dim=(1, 2), keepdim=True)
                if self.config.occupancy_lattice_free == 2:
                    # Declared two-path read: the lattice-free channel is one more piece of evidence for the same
                    # per-cell score, so it is summed with the lattice-sampled read instead of replacing it. The
                    # sum is ungated on purpose: a scale of zero would sit at a fixed point of training - the
                    # head's output and the gate's gradient are both zero there, so neither could ever move
                    # (V-143). The head's own zero-initialized output carries the identity at step zero instead.
                    free_read = channel if local_read is None else channel+local_read
                    occupancy_parts = {"lattice": occupancy_logits, "free": free_read}
                    if local_read is not None:
                        # Kept beside the sum so a measurement can score the local detail alone, and score the
                        # free channel with the stencil removed, exactly.
                        occupancy_parts["local"] = local_read
                    occupancy_logits = occupancy_logits+free_read
                else:
                    gate = torch.tanh(self.occupancy_lattice_gate)
                    free_read = gate*channel
                    occupancy_logits = ((1-gate)*occupancy_logits+free_read)
            if self.config.occupancy_support_crossing:
                occupancy_logits = support_crossing_shift(occupancy_logits, lattice, valid, rows, columns,
                                                         self.config.visible_rows)
            if self.config.occupancy_column_step_crossing:
                # declared m43 decision rule: each column is decided at its own sharpest step, one
                # constant per column, so the cells above a column's run lose the offset they were
                # carrying without any sample moving and without touching the order inside a column.
                occupancy_logits = column_step_crossing(occupancy_logits, self.config.visible_rows)
            if self.config.occupancy_stack_monotone:
                # Declared structural option: the read loses the freedom to scatter its per-column profile, so the
                # crossing of `0.0` is the column's height rather than a level a term has to place.
                occupancy_logits = stack_contiguous(occupancy_logits, self.config.visible_rows)
            if self.config.occupancy_pixel_query == 10:
                # Declared m36 form: the same contrast features and projection, read through the stack's own
                # shape. A locked stack rests on the floor, so a column's occupancy is one contiguous run from
                # row zero upward; this makes every column cross the unchanged boundary at most once, at its
                # height. It is the domain's own constraint, carried inside the form rather than declared as a
                # second selector beside it: nothing is fitted, and no parameter is added.
                occupancy_logits = stack_contiguous(occupancy_logits, self.config.visible_rows)
            if self.config.occupancy_centre:
                # Declared structural centring: the read loses its additive mode inside the head, before
                # the objective or any scorer sees it, so no supervision has to charge a shift that can
                # no longer exist. Relative cell structure is untouched.
                occupancy_logits = centre_board(occupancy_logits, self.config.visible_rows)
            if self.config.occupancy_crossing_threshold:
                # Declared decision rule, applied last: the board decides at the level its own read puts between its two
                # groups, so `0.0` downstream is that board's crossing rather than a fixed number no read chose.
                occupancy_logits = otsu_board(occupancy_logits, self.config.visible_rows)
            if self.config.occupancy_skyline_recovery:
                # Declared joint decision, applied last: the board's ten heights are chosen as one skyline rather than
                # ten independent crossings, so `0.0` downstream is a coherent state instead of ten coincidences.
                occupancy_logits = skyline_shift(occupancy_logits, self.config.visible_rows)
            if self.config.occupancy_normalise:
                # Declared parameterisation: the read the objective sees and the read a scorer sees
                # are the same tensor, so the `0.0` boundary the loss optimises is the boundary every
                # consumer applies, and a board-wide additive shift cancels exactly.
                occupancy_logits = normalise_board(occupancy_logits, self.config.visible_rows)
            stages.append({"lattice": lattice, "occupancy": occupancy_logits,
                           "semantic": self.semantic(cells).reshape(batch, rows, columns, 8),
                           "observability": self.observability(cells).reshape(batch, rows, columns),
                           "registration": self.registration(board[:, 0]).squeeze(-1),
                           "layer_type": self.layer_type(layers), "layer_known": self.layer_known(layers).squeeze(-1),
                           "pose_rotation": self.pose_rotation(layers), "pose_column": self.pose_column(layers),
                           "pose_row": self.pose_row(layers), "sample_points": points, "sample_offsets": offsets})
            if occupancy_parts is not None:
                stages[-1]["occupancy_parts"] = occupancy_parts
            if occupancy_deform_offsets is not None:
                stages[-1]["occupancy_deform_offsets"] = occupancy_deform_offsets
            if occupancy_applied_offsets is not None:
                stages[-1]["occupancy_applied_offsets"] = occupancy_applied_offsets
            if layer_cells is not None:
                stages[-1]["layer_cells"] = layer_cells
            if self.components is not None:
                stages[-1]["components"] = self.components(combined, combined_valid, board, capacity=self.config.component_capacity)
        if refinement is not None:
            stages[-1]["board_refinement"] = refinement
        if refinement is not None:
            stages[-1]["board_refinement"] = refinement
        return {"stages": stages, "final": stages[-1]}
