"""Read a clean screenshot of a game that looks unlike the ones `clean.py` was built on.

`clean.py` names a cell by what it looks like: a mino has a bright fill, an empty cell is dark, a
ghost is a dimmed mino.  A game with a white playfield, grey minos or a ghost drawn as white
squares breaks those rules.  This reader knows no colour.  It uses only what holds in every game:

* the playfield is a frame ten cells wide and twenty high (cells need not be square);
* empty cells look alike, and a taken cell does not look like an empty one;
* the falling piece is four joined cells with nothing under them, and its landing mark is the same
  shape straight below it, resting on something, drawn alike in all its cells;
* a preview is a blob of four cells beside the playfield.

Where the playfield lies is settled by a linear score over measured properties of each candidate
frame; its weights are fitted (EXP-250), not chosen.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .clean import _label_runs, _piece_type_from_color
from .shapes import SHAPES, normalize, rotated_shape
from .state import Board, Cell, FallingPiece, Icon, Lattice, Queue, VisionState

COLUMNS, ROWS = 10, 20
CELLS = ROWS * COLUMNS
SHAPE_NAMES = {normalize(rotated_shape(piece, turn)): piece for piece in SHAPES for turn in range(4)}
PREVIEW_GRIDS = ((2, 2), (3, 2), (2, 3), (4, 1), (1, 4))
PATCH = 8  # samples along each side of a cell
MAX_HEIGHT, MAX_WIDTH = 900, 1400  # the frame is sought on a picture no larger than this
SHORTLIST, BOXES = 16, 8  # frames measured in full: of those on a grid, and of plain boxes
RUNS = 80  # straight edges looked at
LEADERS = 3  # frames whose cells are read
RANK_SHARE, MOST_SCORE = 0.2, 4.0  # what a frame's rank counts beside the score of its cells
# When this reader's result replaces a doubtful one.  Set on development pictures (EXP-250).
LEAST_RANK, LEAST_SCORE, LEAST_SCORE_WORSE_FRAME, WORSE_FRAME = 15.0, 2.6, 1.0, 12.0
LEAST_SCORE_WEAK = 5.0  # asked where nothing but these leads to doubt and the new read says less
# These say that something is missing or at rest.  Previews read block by block are no weak doubt: they
# show that the first read has the size of a block wrong.
WEAK_DOUBTS = {"landed", "no-queue", "few-previews"}
CLEARLY_BETTER = 6.0  # in rank, for a frame that leaves out blocks of the first read
FEW_PREVIEWS, HOLLOW = 3, 4  # previews, and locked cells like empty ones, that lead to doubt
# Least gap between a piece and its mark, as a share of the gap between the piece and an empty
# cell.  Over 130 true marks of development pictures the smallest is 0.48.
LEAST_MARK = 0.3
SAME_PAINT = 45.0  # largest distance between two blocks of one game that count as alike
GREY = 15.0  # largest gap between the channels of a grey
UNLIKE_EMPTY = 15.0  # levels by which a part of a cell differs from an empty one
LEAST_FILL, FILLED = 0.6, 0.85  # share of a cell that differs: at most for lettering, usual for blocks

# Fitted on the edges alone, to shorten the list of candidate frames.
EDGE_WEIGHTS = {
    "inx": 9.8721, "iny": 10.2305, "left": -0.5567, "right": 1.2200, "bottom": 4.6450,
    "top": 1.7916, "midx": -18.8328, "midy": -25.7898, "height": 5.6812, "aspect": -27.3219,
    "wide": 7.2293, "side_min": 7.2742,
}
# Fitted on all properties.
FRAME_WEIGHTS = {
    "inx": 7.4976, "iny": 6.2426, "left": 0.3430, "right": 1.4688, "bottom": 4.8512,
    "top": 0.0008, "midx": -12.2157, "midy": -13.9555, "k": 2.2015, "lone": -3.1609,
    "cost": -7.7685, "contrast": 1.0853, "filled": -3.2733, "low": 2.5238, "legal": 0.2826,
    "top_empty": 3.6948, "height": 5.2579, "aspect": -24.8974, "out_l": -0.3852, "out_r": 0.4230,
    "out_b": 2.6871, "out_same": -7.2040, "ledge": 3.6857, "piece": 0.8690, "uniform": 2.4428,
    "wide": 7.6548, "side_min": 3.5039, "fullrows": -1.3550,
}


def _piece(cells):
    return SHAPE_NAMES.get(normalize(cells)) if len(cells) == 4 else None


def _groups(cells):
    """Groups of cells joined along an edge."""
    left, groups = set(cells), []
    while left:
        group = [left.pop()]
        for x, y in group:
            for near in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if near in left:
                    left.remove(near)
                    group.append(near)
        groups.append(frozenset(group))
    return groups


# ---------------------------------------------------------------- where the playfield is

def _shrink(array):
    """The picture averaged down to a workable size, and the factor."""
    factor = max(1, int(np.ceil(max(array.shape[0] / MAX_HEIGHT, array.shape[1] / MAX_WIDTH))))
    if factor == 1:
        return array.astype(np.float32), 1
    height, width = array.shape[0] // factor * factor, array.shape[1] // factor * factor
    small = array[:height, :width].reshape(height // factor, factor, width // factor, factor, 3)
    return small.mean((1, 3), dtype=np.float32), factor


def _summed(array, kind=np.float64):
    """Summed-area table with a leading row and column of zeros."""
    table = np.zeros((array.shape[0] + 1, array.shape[1] + 1) + array.shape[2:], kind)
    inner = table[1:, 1:]
    np.cumsum(array, 1, dtype=kind, out=inner)
    for row in range(1, len(inner)):  # adding whole rows is quicker than summing down columns
        inner[row] += inner[row - 1]
    return table


def _long_edges(edges, length):
    """Edge pixels that belong to a straight vertical edge at least `length` pixels long."""
    height, width = edges.shape
    if height <= length:
        return edges
    count = np.zeros((height + 1, width), np.int32)
    np.cumsum(edges, 0, dtype=np.int32, out=count[1:])
    full = (count[length:] - count[:-length]) >= length - 1
    cover = np.zeros((height + 1, width), np.int32)
    cover[:len(full)] += full
    cover[length:length + len(full)] -= full
    return np.cumsum(cover, 0)[:-1] > 0


def _combs(profile, low, high, teeth, top, step=0.25):
    """The `top` best placings of `teeth` equal gaps on the edges of a profile: start and pitch."""
    wide = np.maximum(profile, np.maximum(np.r_[0, profile[:-1]], np.r_[profile[1:], 0]))
    length = len(wide)
    padded = np.r_[np.zeros(4), wide, np.zeros(length + 12)].astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(padded, length + 4)
    found = []
    for pitch in np.arange(low, min(high, (length + 3) / teeth), step):
        starts = int(length - teeth * pitch) + 4
        if starts < 1:
            continue
        lines = np.round(np.arange(teeth + 1) * pitch).astype(int) + 2
        middles = np.round((np.arange(teeth) + 0.5) * pitch).astype(int) + 2
        score = (windows[lines[1:-1], :starts].sum(0) * (1.0 / (teeth - 1))
                 + 0.35 * (windows[lines[0], :starts] + windows[lines[-1], :starts])
                 - windows[middles, :starts].sum(0) * (0.6 / teeth))
        reach = int(0.3 * pitch)
        for _ in range(2):
            best = int(score.argmax())
            found.append((float(score[best]), float(best - 2), float(pitch)))
            score[max(0, best - reach):best + reach + 1] = -1e9
    found.sort(reverse=True)
    keep = []
    for item in found:
        near = max(1.5, 0.12 * item[2])
        if all(abs(item[1] - other[1]) > near
               or abs(item[1] + teeth * item[2] - other[1] - teeth * other[2]) > near
               for other in keep):
            keep.append(item)
            if len(keep) == top:
                break
    return keep


def _settle(profile, start, pitch, teeth, aside=0.7):
    """The start and pitch near the given ones whose inner lines hold most edges, middles fewest."""
    wide = np.maximum(profile, np.maximum(np.r_[0, profile[:-1]], np.r_[profile[1:], 0]))
    best = (-np.inf, start, pitch)
    reach = aside * pitch  # how far the middle of the field may move
    offsets = np.arange(-reach, reach + 0.01, 0.5)
    for size in np.arange(pitch * (1 - 1.2 / teeth), pitch * (1 + 0.3 / teeth), 0.5 / teeth):
        first = start + offsets + (teeth * (pitch - size)) / 2
        lines = np.round(first[:, None] + np.arange(1, teeth) * size).astype(int)
        middles = np.round(first[:, None] + (np.arange(teeth) + 0.5) * size).astype(int)
        inside = (first >= start - 0.1 * pitch) & (first + teeth * size
                                                   <= start + (teeth + 0.1) * pitch)
        score = (wide[np.clip(lines, 0, len(wide) - 1)].mean(1)
                 - wide[np.clip(middles, 0, len(wide) - 1)].mean(1))
        score = np.where(inside, score, -np.inf)
        index = int(score.argmax())
        if score[index] > best[0]:
            best = (float(score[index]), float(first[index]), float(size))
    return best[1], best[2]


def _candidates(across, down):
    """Frames `(left, bottom, cell width, cell height)` proposed by long evenly spaced edges."""
    height, width = across.shape
    smallest = max(7, min(height / 60, width / 90))
    frames, tried = [], []
    for length in (6, 16):
        upright = np.zeros((height + 1, width), np.int32)
        np.cumsum(_long_edges(across, length), 0, dtype=np.int32, out=upright[1:])
        level = np.zeros((width + 1, height), np.int32)
        np.cumsum(_long_edges(down.T, length), 0, dtype=np.int32, out=level[1:])
        bands = [(0, height)]
        if length == 16:
            bands += [(0, height // 2), (height // 2, height)]
        for top, bottom in bands:
            for _, left, pitch in _combs((upright[bottom] - upright[top]).astype(np.float32),
                                         smallest, min(height / 14, width / 9.5), COLUMNS, 14):
                sides = (length, left, left + COLUMNS * pitch)
                if any(sides[0] == other[0] and abs(sides[1] - other[1]) < 1.1
                       and abs(sides[2] - other[2]) < 1.1 for other in tried):
                    continue  # the same columns, proposed by another band
                tried.append(sides)
                x0, x1 = int(max(0, left)), int(min(width, left + COLUMNS * pitch))
                for _, start, tall in _combs((level[x1] - level[x0]).astype(np.float32),
                                             0.72 * pitch, 1.35 * pitch, ROWS, 3):
                    frames.append((left, start + ROWS * tall, pitch, tall))
    return frames


def _runs(edges, least):
    """Straight vertical edges at least `least` pixels long: column, first row, row after the last."""
    ends = np.zeros((edges.shape[1], edges.shape[0] + 2), np.int8)
    ends[:, 1:-1] = _long_edges(edges, least).T
    turn = np.diff(ends, axis=1)
    column, first = np.nonzero(turn == 1)
    runs = np.stack([column, first, np.nonzero(turn == -1)[1]], 1).astype(float)
    return runs[np.argsort(runs[:, 1] - runs[:, 2], kind="stable")][:RUNS]


def _boxes(across, down):
    """Frames proposed by the straight sides of a box about twice as high as wide.

    A border or a flat field shows no evenly spaced lines, only its sides.  Two upright sides that
    begin and end together make a box, so do two level ones, and a level one can be the floor of a
    well of square cells without a lid.
    """
    height, width = across.shape
    upright = _runs(across, int(max(60, 0.2 * height)))
    level = _runs(down.T, int(max(35, 0.08 * width)))
    frames = []
    for runs, low, high in ((upright, 1.4, 2.8), (level, 1 / 2.8, 1 / 1.4)):
        if not len(runs):
            continue
        at, first, last = runs.T
        apart = at[None] - at[:, None]
        length = np.maximum(last[None], last[:, None]) - np.minimum(first[None], first[:, None])
        slack = 0.03 * length + 3
        paired = ((apart > 0) & (length >= low * apart) & (length <= high * apart)
                  & (np.abs(first[None] - first[:, None]) <= slack)
                  & (np.abs(last[None] - last[:, None]) <= slack))
        for one, two in np.argwhere(paired):
            start, end = (first[one] + first[two]) / 2, (last[one] + last[two]) / 2
            if runs is upright:
                frames.append((at[one], end, (at[two] - at[one]) / COLUMNS, (end - start) / ROWS))
            else:
                frames.append((start, at[two], (end - start) / COLUMNS, (at[two] - at[one]) / ROWS))
    for floor, first, last in level[:RUNS // 2]:
        if floor > 2 * (last - first) - 0.03 * height:
            frames.append((first, floor, (last - first) / COLUMNS, (last - first) / COLUMNS))
    return frames


def _samples(table, frame, side, low=0.08, high=0.92):
    """Mean colour of `side` x `side` parts of each cell, cells in rows from the bottom."""
    left, bottom, wide, tall = frame
    height, width = table.shape[0] - 1, table.shape[1] - 1
    cuts = np.linspace(low, high, side + 1)
    ys = np.round(bottom - (np.arange(ROWS)[:, None] + 1) * tall + cuts * tall).astype(int)
    xs = np.round(left + np.arange(COLUMNS)[:, None] * wide + cuts * wide).astype(int)
    y0, x0 = np.clip(ys[:, :-1], 0, height - 1).ravel(), np.clip(xs[:, :-1], 0, width - 1).ravel()
    y1 = np.clip(np.maximum(ys[:, 1:], ys[:, :-1] + 1), 1, height).ravel()
    x1 = np.clip(np.maximum(xs[:, 1:], xs[:, :-1] + 1), 1, width).ravel()
    lower, upper = table[y1], table[y0]
    total = lower[:, x1] - lower[:, x0] - upper[:, x1] + upper[:, x0]
    total /= ((y1 - y0)[:, None] * (x1 - x0)[None])[..., None]
    return (total.reshape(ROWS, side, COLUMNS, side, 3).transpose(0, 2, 1, 3, 4)
            .reshape(CELLS, side, side, 3).astype(np.float32))


def _distance(first, second):
    """How unlike two cells look: the largest channel gap, averaged over the cell."""
    gap = np.abs(first - second)  # three plain maxima are quicker than one along a short axis
    return np.maximum(np.maximum(gap[..., 0], gap[..., 1]), gap[..., 2]).mean((-1, -2))


def _alike(looks, near, most=CELLS):
    """Cells grouped by look, from the top row down."""
    left, groups = np.ones(CELLS, bool), []
    while left.any() and len(groups) < most:
        first = int(np.flatnonzero(left)[-1])
        gap = _distance(looks, looks[first])
        group = (gap < near) & left
        if group.sum() > 2:
            gap = _distance(looks, np.median(looks[group], 0))
            centred = (gap < near) & left
            if centred[first]:
                group = centred
        groups.append((np.flatnonzero(group), float(gap[group].sum())))
        left &= ~group
    return groups


def _emptiest(groups):
    """The group that fills most of the field, cells near the top counting more."""
    return int(np.argmax([(1 + (group // COLUMNS) / 3.0).sum() for group in groups]))


class _Frames:
    """The measured properties of a candidate frame, and its score."""

    def __init__(self, array):
        self.height, self.width = array.shape[:2]
        across, down = np.zeros(array.shape[:2], bool), np.zeros(array.shape[:2], bool)
        across[:, 1:] = np.abs(array[:, 1:] - array[:, :-1]).max(-1) > 7.0
        down[1:] = np.abs(array[1:] - array[:-1]).max(-1) > 7.0
        self.across, self.down = across, down
        self.table = _summed(array)
        self.upright = np.zeros((self.height + 1, self.width), np.int32)
        np.cumsum(across | np.roll(across, 1, 1) | np.roll(across, -1, 1), 0, dtype=np.int32,
                  out=self.upright[1:])
        self.level = np.zeros((self.height, self.width + 1), np.int32)
        np.cumsum(down | np.roll(down, 1, 0) | np.roll(down, -1, 0), 1, dtype=np.int32,
                  out=self.level[:, 1:])

    def outside(self, frame):
        left, bottom, wide, tall = frame
        return (left < -0.4 * wide or left + COLUMNS * wide > self.width + 0.4 * wide or wide < 6
                or bottom > self.height + 0.4 * tall or bottom - ROWS * tall < -0.6 * tall)

    def edges(self, frame):
        """Share of edge pixels along the lines of the frame, and between them."""
        left, bottom, wide, tall = frame
        y0, y1 = int(max(0, round(bottom - ROWS * tall))), int(min(self.height, round(bottom)))
        x0, x1 = int(max(0, round(left))), int(min(self.width, round(left + COLUMNS * wide)))

        def upright(at):
            at = np.clip(np.round(at).astype(int), 0, self.width - 1)
            return (self.upright[y1, at] - self.upright[y0, at]) / (y1 - y0)

        def level(at):
            at = np.clip(np.round(at).astype(int), 0, self.height - 1)
            return (self.level[at, x1] - self.level[at, x0]) / (x1 - x0)

        columns = upright(left + np.arange(COLUMNS + 1) * wide)
        rows = level(bottom - np.arange(ROWS + 1) * tall)
        if left <= 1.5:
            columns[0] = 1
        if left + COLUMNS * wide >= self.width - 2.5:
            columns[-1] = 1
        if bottom >= self.height - 2.5:
            rows[0] = 1
        return dict(inx=columns[1:-1].mean(), iny=rows[1:-1].mean(), left=columns[0],
                    right=columns[-1], bottom=rows[0], top=rows[-1],
                    midx=upright(left + (np.arange(COLUMNS) + 0.5) * wide).mean(),
                    midy=level(bottom - (np.arange(ROWS) + 0.5) * tall).mean(),
                    height=ROWS * tall / self.height, aspect=abs(np.log(tall / wide)),
                    wide=COLUMNS * wide / self.width, side_min=min(columns[0], columns[-1]),
                    ledge=min(columns[0], columns[-1], rows[0]))

    def cells(self, frame, near=9.0):
        """How well the cells of the frame fall into groups, and what lies just outside it."""
        left, bottom, wide, tall = frame
        looks = _samples(self.table, frame, 5)
        groups = _alike(looks, near, 40)
        many = [(group, cost) for group, cost in groups if len(group) > 1][:14]
        if not many:
            return None
        lone = CELLS - sum(len(group) for group, _ in many)
        medians = np.stack([np.median(looks[group], 0) for group, _ in many])
        empty = _emptiest([group for group, _ in many])
        taken = np.ones(CELLS, bool)
        taken[many[empty][0]] = False
        count = int(taken.sum())
        board = taken.reshape(ROWS, COLUMNS)
        around = np.zeros((ROWS + 2, COLUMNS + 2), int)
        around[1:-1, 1:-1] = board
        beside = around[:-2, 1:-1] + around[2:, 1:-1] + around[1:-1, :-2] + around[1:-1, 2:]
        cells = np.arange(CELLS).reshape(ROWS, COLUMNS)
        ring = []
        for shifted, line in (((left - wide, bottom, wide, tall), cells[:, 0]),
                              ((left + wide, bottom, wide, tall), cells[:, -1]),
                              ((left, bottom + tall, wide, tall), cells[0])):
            if (shifted[0] < -0.5 * wide or shifted[0] + COLUMNS * wide > self.width + 0.5 * wide
                    or shifted[1] > self.height + 0.5 * tall):
                ring.append((0.0, 0.0))
                continue
            beyond = _samples(self.table, shifted, 5)[line]
            known = np.stack([_distance(beyond, look) for look in medians]) < near
            ring.append((float(known.any(0).mean()), float(known[empty].mean())))
        single = sum(len(group) == 4 and min(y for _, y in group) > 0
                     for group in _groups({(int(c), int(r)) for r, c in np.argwhere(board)}))
        return dict(k=len(many) / 14, lone=min(lone, 50) / 50,
                    cost=sum(cost for _, cost in many) / CELLS / near,
                    contrast=min(float(_distance(medians, medians[empty]).max()), 120.0) / 120,
                    filled=count / CELLS, low=float(board[:10].sum() / count) if count else 0.0,
                    legal=float((board & (beside > 0)).sum() / count) if count else 0.0,
                    top_empty=float((~board[-3:]).mean()), out_l=ring[0][1], out_r=ring[1][1],
                    out_b=ring[2][1], out_same=sum(item[0] for item in ring) / 3,
                    piece=float(single in (1, 2)), uniform=len(many[empty][0]) / CELLS,
                    fullrows=float(board.all(1).sum()) / 5)

    def settled(self, frame):
        """The frame moved onto the edges of the blocks: a border may stand off from the cells."""
        left, bottom, wide, tall = frame
        top, right = bottom - ROWS * tall, left + COLUMNS * wide
        y0, y1 = int(max(0, top)), int(min(self.height, bottom))
        x0, x1 = int(max(0, left)), int(min(self.width, right))
        # Counting each edge once per cell of its length keeps one long line from deciding.
        upright = np.minimum(self.across[y0:y1].sum(0), 0.6 * (y1 - y0)).astype(np.float32)
        level = np.minimum(self.down[:, x0:x1].sum(1), 0.6 * (x1 - x0)).astype(np.float32)
        spot, wide = _settle(upright, left, wide, COLUMNS, 0.2)
        start, tall = _settle(level, top, tall, ROWS)
        return spot, start + ROWS * tall, wide, tall

    def rank(self, frame, edges=None):
        """The score of one frame, or `None` where it holds no field."""
        cells = None if self.outside(frame) else self.cells(frame)
        if cells is None:
            return None
        edges = edges or self.edges(frame)
        return float(sum(FRAME_WEIGHTS[name] * value for name, value in {**edges, **cells}.items()))

    def ranked(self):
        """Candidate frames with their scores, the best first."""
        scored = []
        for frames, most in ((_candidates(self.across, self.down), SHORTLIST),
                             (_boxes(self.across, self.down), BOXES)):
            frames = [frame for frame in frames if not self.outside(frame)]
            lines = [self.edges(frame) for frame in frames]
            first = [sum(weight * item[name] for name, weight in EDGE_WEIGHTS.items())
                     for item in lines]
            for index in np.argsort(-np.array(first))[:most]:
                rank = self.rank(frames[index], lines[index])
                if rank is not None:
                    scored.append((rank, frames[index]))
        return sorted(scored, reverse=True)


# ---------------------------------------------------------------- what the cells hold

def _shadow(looks, shaded):
    """The shade that a frame casts on the top rows, as levels to add to an empty cell, or `None`.

    It is the same all along a row, and it fades from row to row until nothing is left of it.
    """
    apart = (looks - shaded).reshape(ROWS, COLUMNS, *looks.shape[1:])
    cast, last = np.zeros_like(apart), None
    for row in range(ROWS - 1, ROWS - 5, -1):
        # A block, or the glow around one, stands out further than the shade does.
        faint = np.argsort(np.abs(apart[row]).max(-1).mean((-1, -2)))[:COLUMNS // 2]
        shade = np.median(apart[row][faint], 0).mean(1, keepdims=True)
        depth = float(np.abs(shade).max(-1).mean())
        if last is not None and depth < 3:
            return cast.reshape(looks.shape) if row < ROWS - 2 else None
        alike = _distance(apart[row], shade[None]) < 9
        if alike.sum() < COLUMNS // 2 - 1 or (last is not None and depth > 0.7 * last):
            return None
        cast[row], last = shade, depth
    return None


def _empty_look(looks, seen):
    """Distance of every cell to the look of an empty cell, the share of each cell that differs
    from it, and which cells are plainly empty.

    A field may shade slowly from one side to the other, so the look is one pattern plus a slope.
    Its frame may cast a shadow on the top rows as well.
    """
    groups = [group[seen[group]] for group, _ in _alike(looks, 9.0)]
    empty = np.zeros(CELLS, bool)
    empty[groups[_emptiest(groups)]] = True
    look = np.median(looks[empty], 0)
    shaded = look
    gap = _distance(looks, look)
    row, column = np.divmod(np.arange(CELLS), COLUMNS)
    slope = np.stack([np.ones(CELLS), row / 10 - 1, column / 5 - 1, (row / 10 - 1) ** 2], 1)
    for _ in range(3):
        if empty.sum() < 30:
            break
        shift = (looks - look).mean((1, 2))
        part = slope[empty]
        fit = np.linalg.solve(part.T @ part + np.diag([0.01, 4, 4, 4]), part.T @ shift[empty])
        shaded = look + (slope @ fit)[:, None, None, :].astype(np.float32)
        gap = _distance(looks, shaded)
        look = look + 0.5 * np.median((looks - shaded)[empty], 0)
        again = (gap < max(6.0, 3 * np.median(gap[empty]))) & seen
        if (again == empty).all():
            break
        empty = again
    if seen.all():
        cast = _shadow(looks, shaded)
        if cast is not None:
            shaded = shaded + cast
            gap = _distance(looks, shaded)
    share = (np.abs(looks - shaded).max(-1) > UNLIKE_EMPTY).mean((1, 2))
    return np.where(seen, gap, 0.0), share, empty


def _fall(piece, taken):
    """How far a piece can fall."""
    drop = 0
    while all(y > drop and (x, y - drop - 1) not in taken for x, y in piece):
        drop += 1
    return drop


def _lower(piece, drop):
    return frozenset((x, y - drop) for x, y in piece)


def _outline(rim, cells, taken):
    """Contrast along the outer edges of a shape."""
    found = []
    for x, y in cells:
        edge = rim[y, x]
        for dx, dy, line in ((-1, 0, edge[:, 0]), (1, 0, edge[:, -1]), (0, 1, edge[0]),
                             (0, -1, edge[-1])):
            if (x + dx, y + dy) not in cells and (x + dx, y + dy) not in taken:
                found.append(float(np.median(line)))
    return found


def _faint_mark(gap, rim, landing, piece, taken):
    """Whether the landing cells differ from all other empty cells, by their fill or outline."""
    marks = landing - piece
    if not marks or marks & taken:
        return False
    close = {(x + dx, y + dy) for x, y in landing | taken for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    others = [(x, y) for x in range(COLUMNS) for y in range(ROWS) if (x, y) not in close]
    if len(others) <= 12:
        return False
    least = min(gap[y, x] for x, y in marks)
    usual = np.sort([gap[y, x] for x, y in others])[-3]
    if least > 1.5 and least > 1.5 * usual + 1.0:
        return True
    edges = _outline(rim, marks, taken)
    plain = np.sort([value for cell in others for value in _outline(rim, {cell}, taken)])
    usual = plain[int(0.97 * (len(plain) - 1))]
    return (len(edges) >= 2 and np.median(edges) > 4 and np.median(edges) > 1.5 * usual + 1.5
            and np.mean([value > 1.2 * usual + 1 for value in edges]) > 0.75)


def _piece_and_mark(looks, gap, rim, cut, thin):
    """The falling piece and its landing mark among the cells unlike an empty one.

    `thin` cells hold lettering; they are no blocks and nothing rests on them.
    """
    look = looks.reshape(ROWS, COLUMNS, PATCH, PATCH, 3)
    taken = {(int(c), int(r)) for r, c in np.argwhere(gap > cut)}
    colour = {(x, y): look[y, x].mean((0, 1)) for x, y in taken}

    def at(cells):
        return np.stack([look[y, x] for x, y in cells])

    def apart(first, second):
        return float(_distance(at(first)[:, None], at(second)[None]).min())

    root = {cell: cell for cell in taken}

    def find(cell):
        while root[cell] != cell:
            cell = root[cell]
        return cell

    for x, y in taken:
        for near in ((x + 1, y), (x, y + 1)):
            if near in taken and np.abs(colour[near] - colour[(x, y)]).max() < 14:
                root[find(near)] = find((x, y))
    tinted = {}
    for cell in taken:
        tinted.setdefault(find(cell), set()).add(cell)
    shapes = ({group for group in _groups(taken) if _piece(group)}
              | {frozenset(group) for group in tinted.values() if _piece(group)})
    best = (0.0, None, None, taken - thin)
    for piece in sorted(shapes, key=sorted):
        others = taken - piece - thin
        shades = np.stack([colour[cell] for cell in piece])  # a bevel may differ, the paint not
        ragged = min(float(np.abs(shades[:, None] - shades[None]).max()), 60.0) / 15
        covered = any((x, y + 1) in others for x, y in piece)
        height = min(y for _, y in piece)
        for drop in range(1, height + 1):
            landing = _lower(piece, drop)
            mark = landing - piece
            if not mark <= taken:
                continue
            locked = taken - piece - mark - thin
            if any((x, y - step) in locked for x, y in piece for step in range(1, drop + 1)):
                break
            if not any(y == 0 or (x, y - 1) in locked for x, y in landing):
                continue
            cells = at(mark)
            uneven = float(_distance(cells[:, None], cells[None]).max())
            unlike = min(apart(mark, piece), 200.0)
            # A mark is fainter than its piece or of another colour.  Two locked blocks of one
            # shape, one a little darker, are not a piece and its mark.
            lit = float(np.median([gap[y, x] for x, y in piece]))
            if unlike < max(8.0, LEAST_MARK * lit) or uneven > 0.5 * unlike + 12:
                continue
            if (2 * lit
                    < np.median([gap[y, x] for x, y in mark])):
                continue  # a glow above a locked piece, not a piece above its mark
            same = min((apart(mark, {cell}) for cell in locked), default=99.0)
            touching = sum((x + dx, y + dy) in locked for x, y in piece
                           for dx, dy in ((1, 0), (-1, 0), (0, -1)))
            score = (min(len(mark), 3) + min(same, 30) / 20 - uneven / 40 - 0.15 * touching
                     - 0.8 * covered + 0.03 * height - 2.5 * (same < 12) - ragged)
            if score > best[0]:
                best = (score, piece, landing, locked)
        drop = _fall(piece, others)
        # Garbage is grey among coloured blocks, and it can float.  Only a mark makes it a piece.
        garbage = (np.ptp(shades.mean(0)) < GREY
                   and any(np.ptp(colour[cell]) > 3 * GREY for cell in others))
        if drop and not covered:
            landing = _lower(piece, drop)
            marked = _faint_mark(gap, rim, landing, piece, taken)
            score = 1.2 + 0.05 * height + 1.5 * marked - ragged
            if score > best[0] and (marked or not garbage):
                best = (score, piece, landing if marked else None, others)
    return best


def _read_cells(table, frame):
    """Locked cells, falling piece and landing mark at a frame, with a score of how well they fit."""
    looks = _samples(table, frame, PATCH)
    left, bottom, wide, tall = frame
    seen = (bottom - (np.arange(ROWS) + 1) * tall >= -0.35 * tall).repeat(COLUMNS)
    gap, share, empty = _empty_look(looks, seen)
    share = share.reshape(ROWS, COLUMNS)
    rims = _samples(table, frame, PATCH, -0.04, 1.04)
    rim = np.abs(rims - np.median(rims[empty], 0)).max(-1).reshape(ROWS, COLUMNS, PATCH, PATCH)
    ordered = np.sort(gap[seen])
    step = np.log(ordered[1:] + 4) - np.log(ordered[:-1] + 4)
    good = ((np.arange(1, len(ordered)) >= 0.1 * len(ordered)) & (ordered[1:] > 4)
            & (ordered[:-1] < 60) & (step > 0.12))
    gap = gap.reshape(ROWS, COLUMNS)
    best = None
    for index in np.argsort(-np.where(good, step, -1.0))[:6]:
        if not good[index]:
            break
        cut = float(ordered[index] + ordered[index + 1]) / 2
        on = gap > cut
        # Where most taken cells are filled, one that is filled in part holds a letter.
        thin = (on & (share < LEAST_FILL)) if np.median(share[on]) > FILLED else np.zeros_like(on)
        thin = {(int(c), int(r)) for r, c in np.argwhere(thin)}
        score, piece, mark, locked = _piece_and_mark(looks, gap, rim, cut, thin)
        score += min(float(step[index]), 1.6)
        score -= 0.06 * min(int(((gap > 0.75 * cut) & (gap < 1.3 * cut)).sum()), 20)
        score -= 0.12 * sum(len(group) for group in _groups(locked)
                            if len(group) < 4 and min(y for _, y in group) > 0)
        score -= 0.5 * sum(all((x, y) in locked for x in range(COLUMNS)) for y in range(ROWS))
        if best is None or score > best[0]:
            best = (score, piece, mark, locked)
    if best is None:
        return None
    colours = looks.mean((1, 2)).reshape(ROWS, COLUMNS, 3)
    score, piece, mark, locked = best
    return dict(score=float(score), active=piece, ghost=mark, locked=frozenset(locked),
                colours={cell: colours[cell[1], cell[0]] for cell in locked | (piece or set())})


# ---------------------------------------------------------------- previews

FEW_COLOURS = 6


def _flat_colours(region, most=8):
    """The colours that cover most of a region."""
    coarse = region.astype(int) >> 4
    key = coarse[..., 0] * 256 + coarse[..., 1] * 16 + coarse[..., 2]
    count = np.bincount(key.ravel(), minlength=4096)
    found = []
    for index in np.argsort(-count)[:4 * most]:
        if count[index] < 0.006 * key.size or len(found) == most:
            break
        colour = region[key == index].mean(0)
        if all(np.abs(colour - other).max() > 12 for other in found):
            found.append(colour)
    return found


def _blobs(mask, gap):
    """Bounding boxes of the joined parts of a mask, parts up to `gap` pixels apart counting as one."""
    if gap:
        wide = mask.copy()
        for step in range(1, gap + 1):
            wide[:, step:] |= mask[:, :-step]
        mask = wide.copy()
        for step in range(1, gap + 1):
            mask[step:] |= wide[:-step]
    rows, x0, x1, label = _label_runs(mask)
    if not len(rows):
        return np.zeros((0, 4), int)
    order = np.argsort(label, kind="stable")
    split = np.flatnonzero(np.r_[True, np.diff(label[order]) != 0])
    return np.stack((np.minimum.reduceat(x0[order], split), np.minimum.reduceat(rows[order], split),
                     np.maximum.reduceat(x1[order], split) - gap,
                     np.maximum.reduceat(rows[order], split) + 1 - gap), 1)


def _icon(piece, region, mask, box, size, quality, cells):
    """A preview: its piece, place, cell size, how cleanly its cells are filled, and its paint."""
    shades = [region[y0:y1, x0:x1].mean((0, 1)) for x0, y0, x1, y1 in cells]
    x0, y0, x1, y1 = box
    return dict(piece=piece, box=box, size=size, quality=quality,
                uneven=float(np.ptp(np.stack(shades), 0).max()),
                colour=region[y0:y1, x0:x1][mask[y0:y1, x0:x1]].mean(0))


def _split_icons(region, mask, boxes, unit, aspect):
    """Previews drawn as four separate cells, square or shaped like those of the field."""
    size = boxes[:, 2:] - boxes[:, :2]
    square = ((size >= max(4, 0.2 * unit)) & (size <= 1.5 * unit * np.array([1, max(1, aspect)]))).all(1)
    shape = np.log(np.maximum(size[:, 1], 1) / np.maximum(size[:, 0], 1))
    square &= np.minimum(np.abs(shape), np.abs(shape - np.log(aspect))) < 0.35
    boxes = boxes[square][:400]
    if len(boxes) < 4:
        return []
    size = (boxes[:, 2:] - boxes[:, :2]).astype(float)
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2.0
    apart = centre[None] - centre[:, None]
    slack = np.maximum(1.5, 0.12 * size)[:, None]
    same = (np.abs(size[None] - size[:, None]) <= slack).all(-1)
    shade = np.stack([region[(y0 + y1) // 2, (x0 + x1) // 2] for x0, y0, x1, y1 in boxes])
    same &= np.abs(shade[None] - shade[:, None]).max(-1) < 90  # not a frame made of cells beside it
    steps = apart / size[:, None]
    level, straight = np.abs(apart) <= slack, (steps > 0.9) & (steps < 2.1)
    right = same & straight[..., 0] & level[..., 1]
    down = same & straight[..., 1] & level[..., 0]
    joined = right | down
    joined |= joined.T
    seen, icons = np.zeros(len(boxes), bool), []
    for first in range(len(boxes)):
        if seen[first]:
            continue
        group = [first]
        seen[first] = True
        for member in group:
            for near in np.flatnonzero(joined[member] & ~seen):
                seen[near] = True
                group.append(int(near))
        if len(group) != 4:
            continue
        pair = np.ix_(group, group)
        across, below = apart[pair][right[pair], 0], apart[pair][down[pair], 1]
        ratio = float(np.median(size[group, 1] / size[group, 0]))  # an empty direction has no step
        pitch = float(np.median(across if len(across) else below / max(ratio, 1)))
        fall = float(np.median(below)) if len(below) else pitch
        cells = np.round((centre[group] - centre[group].min(0)) / (pitch, fall)).astype(int)
        piece = _piece({(int(x), -int(y)) for x, y in cells})
        if piece:
            box = (*boxes[group, :2].min(0).tolist(), *boxes[group, 2:].max(0).tolist())
            icons.append(_icon(piece, region, mask, box, pitch, 1.5,
                               boxes[group].tolist()))
    return icons


def _solid_icons(region, mask, boxes, unit, aspect):
    """Previews that are one blob, filled in exactly four cells of a small grid."""
    size = boxes[:, 2:] - boxes[:, :2]
    fits = (size.min(1) >= max(4, 0.22 * unit)) & (size.max(1) <= 6 * unit)
    icons = []
    table = None
    for x0, y0, x1, y1 in boxes[fits].tolist():
        for columns, rows in PREVIEW_GRIDS:
            wide, tall = (x1 - x0) / columns, (y1 - y0) / rows
            if not 0.25 * unit <= wide <= 1.6 * unit:
                continue
            shape = np.log(tall / wide)
            if abs(shape) > 0.2 and abs(shape - np.log(aspect)) > 0.2:
                continue
            if table is None:
                table = _summed(mask, np.int32)
            xs = x0 + (np.arange(columns)[:, None] + np.array([0.12, 0.88])) * wide
            ys = y0 + (np.arange(rows)[:, None] + np.array([0.12, 0.88])) * tall
            xs, ys = np.round(xs).astype(int), np.round(ys).astype(int)
            xs[:, 1], ys[:, 1] = np.maximum(xs[:, 1], xs[:, 0] + 1), np.maximum(ys[:, 1], ys[:, 0] + 1)
            low, high = table[ys[:, 1]], table[ys[:, 0]]
            fill = (low[:, xs[:, 1]] - low[:, xs[:, 0]] - high[:, xs[:, 1]] + high[:, xs[:, 0]])
            fill = fill / ((ys[:, 1] - ys[:, 0])[:, None] * (xs[:, 1] - xs[:, 0])[None])
            on = fill > 0.5
            clear = float(fill[~on].max()) if not on.all() else 0.0
            if on.sum() != 4 or fill[on].min() < 0.6 or clear > 0.2:
                continue
            piece = _piece({(int(c), rows - 1 - int(r)) for r, c in np.argwhere(on)})
            if piece:
                cells = [(xs[c, 0], ys[r, 0], xs[c, 1], ys[r, 1]) for r, c in np.argwhere(on)]
                icons.append(_icon(piece, region, mask, (x0, y0, x1, y1), wide,
                                   float(fill[on].min()) - clear, cells))
    return icons


def _region_icons(region, unit, aspect):
    """Blobs of a region shaped like a piece, whatever they are drawn on."""
    if min(region.shape[:2]) < 4:
        return []
    colours = _flat_colours(region)
    away = [np.abs(region - colour).max(-1) for colour in colours]
    masks = [gap > 18 for gap in away] + [gap > 48 for gap in away[:2]]
    masks += [gap < 14 for gap, colour in zip(away[1:], colours[1:])
              if colour.max() - colour.min() > 50]
    icons = []
    for index, mask in enumerate(masks):
        found = []
        for gap in (0, max(1, int(round(0.1 * unit)))):
            boxes = _blobs(mask, gap)
            if not gap:
                found += _split_icons(region, mask, boxes, unit, aspect)
            found += _solid_icons(region, mask, boxes, unit, aspect)
        if FEW_COLOURS <= index < len(away):  # against a rare colour, lettering may look like cells
            found = [icon for icon in found if icon["colour"].max() - icon["colour"].min() > 60]
        icons += found
    # A bar or a square may be the box around a preview.
    icons.sort(key=lambda icon: (0.3 * (icon["piece"] in "IO") - icon["quality"]
                                 - 1e-4 * (icon["box"][2] - icon["box"][0])))
    keep = []
    for icon in icons:
        a = icon["box"]
        for other in keep:
            b = other["box"]
            wide, tall = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            least = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if wide > 0 and tall > 0 and wide * tall > 0.3 * least:
                break
        else:
            keep.append(icon)
    return keep


def _icons(picture, frame, wider=False):
    """Piece-shaped blobs left and right of the playfield, or above it when it fills the width.

    `wider` looks across the whole picture beside the playfield.
    """
    left, bottom, wide, tall = frame
    height, width = picture.shape[:2]
    top = bottom - ROWS * tall
    regions = {"left": (left - 9 * wide, bottom - 22.5 * tall, left - 0.15 * wide, bottom + 2.5 * tall),
               "right": (left + 10.15 * wide, bottom - 22.5 * tall, left + 24 * wide,
                         bottom + 2.5 * tall)}
    if wider:
        regions = {"left": (0, bottom - 26 * tall, left - 0.15 * wide, bottom + 4 * tall),
                   "right": (left + 10.15 * wide, bottom - 26 * tall, width, bottom + 4 * tall)}
    if left < 3.2 * wide and width - left - 10 * wide < 3.2 * wide and top > 2 * wide:
        regions["above"] = (left - 2 * wide, top - 7.1 * tall, left + 12 * wide, top - 0.1 * tall)
    found = {}
    for side, (x0, y0, x1, y1) in regions.items():
        outer = x0 if side == "left" else x1
        x0, x1 = int(max(0, x0)), int(max(0, min(width, x1)))
        y0, y1 = int(max(0, y0)), int(max(0, min(height, y1)))
        icons = _region_icons(picture[y0:y1, x0:x1], wide, tall / wide) if x1 - x0 > 0.8 * wide else []
        for icon in icons:
            box = icon["box"]
            icon["cut"] = side == "left" and outer > 0 and box[0] < 2 or (
                side == "right" and outer < width and box[2] > x1 - x0 - 2)
            icon["x"] = ((box[0] + box[2]) / 2 + x0 - left) / wide
            icon["y"] = (bottom - (box[1] + box[3]) / 2 - y0) / tall
            icon["size"] /= wide
        icons = [icon for icon in icons if not icon["cut"]]  # by the end of the region
        found[side] = sorted(icons, key=lambda icon: -icon["y"])
    return found


def _belief(icon, colours):
    """How sure it is that a blob is a piece: a bar or a square can be anything."""
    shade = icon["colour"]
    return ((0.15 if icon["piece"] in "IO" else 1.0) + 0.5 * (shade.max() - shade.min() > 60)
            + 0.45 * (abs(icon["size"] - 1) < 0.045)
            + 0.5 * any(np.abs(shade - colour).max() < 25 for colour in colours)
            - 0.5 * (icon["size"] < 0.32) + 0.25 * (icon["quality"] > 1.2)
            - 0.4 * (icon["quality"] < 0.85) - 0.4 * (icon["quality"] < 0.6)
            - 0.4 * (icon["uneven"] > 30)
            - 0.7 * (icon["quality"] > 1.2 and icon["uneven"] > 18)  # four letters, not four cells
            - 2.0 * (icon["uneven"] > 60))


def _follows(icon, last, first, chain, up, icons):
    """Whether a preview continues a column of previews below `last` (or above it, with `up`)."""
    gap = (icon["y"] - last["y"]) if up else (last["y"] - icon["y"])
    aside = abs(icon["x"] - last["x"])
    sure, bar = icon["belief"] > 0.75, icon["piece"] in "IO"
    ratio = icon["size"] / (first if last["piece"] == "I" else last)["size"]
    if aside > 1.1 or not 1.05 * min(icon["size"], 1) <= gap <= 6.2:
        return False
    if gap > 5.2 and not any(  # a long way, unless another preview stands as far on
            other["belief"] > 0.75 and abs(other["x"] - last["x"]) < 0.6
            and 0.87 < other["size"] / last["size"] < 1.15
            and min(abs(abs(other["y"] - end["y"]) - gap) for end in (icon, last)) < 0.1 * gap
            for other in icons if other is not icon and other is not last):
        return False
    if not sure and (not bar or icon["belief"] < 0.1 or aside > 0.6 or icon["uneven"] > 30
                     or not 0.85 <= icon["quality"] <= 1.2 and icon["uneven"] > 18):
        return False
    if (icon["piece"] == "I" and icon["quality"] > 1.2 and np.ptp(icon["colour"]) < 60
            and np.ptp(last["colour"]) > 60):
        return False  # four grey letters under coloured previews
    if icon["piece"] == "I" and not (icon["quality"] > 1.2 and icon["uneven"] > 18):
        fits = 0.6 < ratio < 1.6
    else:  # the next piece can be drawn larger than those after it
        fits = (0.87 < ratio < 1.15 or up and 1 < ratio < 2.05
                or not up and len(chain) == 1 and 0.5 < ratio < 1 and sure)
    if not fits:
        return False
    if len(chain) > 1:
        usual = float(np.median([a["y"] - b["y"] for a, b in zip(chain, chain[1:])]))
        return gap <= 1.7 * usual and (sure or abs(gap - usual) <= 0.45 * usual)
    if sure or float(icon["colour"].max() - icon["colour"].min()) >= 60:
        return True
    # A grey bar or square counts when a surer piece of its size follows at the same distance.
    return any(other["belief"] > 0.75 and abs(other["x"] - last["x"]) < 1.1
               and 0.87 < other["size"] / last["size"] < 1.15
               and abs(abs(other["y"] - icon["y"]) - gap) < 0.3 * gap
               and (other["y"] > icon["y"]) == up for other in icons)


def _columns(icons):
    """Previews that stand below each other in one style."""
    used, found = set(), []
    for start in sorted(range(len(icons)), key=lambda index: -icons[index]["belief"]):
        if start in used or icons[start]["belief"] <= 0.75:
            continue
        used.add(start)
        chain = [icons[start]]
        for up in (False, True):
            while True:
                last = chain[0] if up else chain[-1]
                near = [(abs(icon["y"] - last["y"]), index) for index, icon in enumerate(icons)
                        if index not in used and _follows(icon, last, icons[start], chain, up,
                                                       icons)]
                if not near:
                    break
                index = min(near)[1]
                used.add(index)
                chain = [icons[index]] + chain if up else chain + [icons[index]]
        steps = [a["y"] - b["y"] for a, b in zip(chain, chain[1:])]
        if len(steps) > 1 and steps[-1] > 1.7 * max(steps[:-1]):
            used.discard(next(i for i, icon in enumerate(icons) if icon is chain[-1]))
            chain = chain[:-1]  # it stands apart: a hold below the queue
        found.append(chain)
    return found


def _in_rows(queue, icons):
    """The queue with the previews that stand beside its own in further columns, row by row.

    Rows are full but for the last one, so one more preview beside the first is a hold.  A first
    preview drawn larger than the others stands alone.  Three or more at one distance in a single
    line are a queue too.
    """
    head = queue[:1] if len(queue) > 1 and queue[0]["size"] > 1.15 * queue[1]["size"] else []
    column = queue[len(head):]
    size = column[0]["size"]
    rows = [[icon] for icon in column]
    for icon in icons:
        if icon["belief"] <= 0.1 or not 0.9 < icon["size"] / size < 1.1:
            continue
        near = min(range(len(rows)), key=lambda index: abs(column[index]["y"] - icon["y"]))
        if icon is not column[near] and abs(column[near]["y"] - icon["y"]) < 0.7 * size:
            rows[near].append(icon)
    counts = [len(row) for row in rows]
    if not head and counts[0] > 2 and len(rows) == 1:
        line = sorted(rows[0], key=lambda icon: icon["x"])
        steps = np.diff([icon["x"] for icon in line])
        alone = counts[0] == len({icon["piece"] for icon in line}) == len(SHAPES)  # a table of counts
        return line if np.ptp(steps) < 1.2 * size and steps.max() < 8 * size and not alone else queue
    full = counts if head and len(rows) == 1 else counts[:-1]
    if not full or min(full) < 2 or len(set(full)) > 1 or counts[-1] > full[0]:
        return queue
    rows = [sorted(row, key=lambda icon: icon["x"]) for row in rows]
    if any(max(icon["x"] for icon in line) - min(icon["x"] for icon in line) > 0.8 * size + 0.5
           for line in zip(*rows[:len(full)])):
        return queue
    return head + [icon for row in rows for icon in row]


def _previews(picture, frame, colours):
    """Queue, hold, their icons, and whether the queue goes on below the field.

    The queue is the longest column, on the right when in doubt.
    """
    found = _chosen_previews(_icons(picture, frame), colours)
    if not found[0] and (frame[0] > 9 * frame[2]
                         or picture.shape[1] - frame[0] - 10 * frame[2] > 10 * frame[2]):
        found = _chosen_previews(_icons(picture, frame, wider=True), colours)
    return found


def _chosen_previews(everything, colours):
    """Queue and hold among the blobs beside a playfield."""
    for icons in everything.values():
        for icon in icons:
            icon["belief"] = _belief(icon, colours)
    sides = {side: [icon for icon in icons if icon["y"] > -0.6] for side, icons in everything.items()}
    chains = [(side, chain) for side, icons in sides.items() for chain in _columns(icons)]
    # One of each piece in a column, with previews elsewhere, is a table of counts.
    counts = [chain for _, chain in chains
              if len(chain) >= 6 and len({icon["piece"] for icon in chain}) == len(chain)]
    if counts and (len(chains) > 1 or any(len(chain) == 6 for chain in counts)):
        elsewhere = [item for item in chains if not any(item[1] is chain for chain in counts)]
        chains = elsewhere or chains
    if not chains:
        return [], None, [], False
    counted = {id(icon) for chain in counts for icon in chain}
    side, queue = max(chains, key=lambda item: (
        min(len(item[1]), 3) if len(item[1]) > 1 else 0,
        0.6 * (item[0] == "right") + min(sum(icon["belief"] for icon in item[1]), 2.0)
        + 0.03 * item[1][0]["y"]))
    runs_on = any(icon["y"] <= -0.6 and _follows(icon, queue[-1], queue[0], queue, False, [])
                  for icon in everything[side])
    column = queue
    queue = _in_rows(queue, sides[side])
    spent = (counted | {id(icon) for icon in queue}
             | {id(icon) for _, chain in chains if len(chain) > 2 or chain is column for icon in chain})
    best = None
    for where, icons in sides.items():
        for icon in icons:
            if id(icon) in spent or icon["size"] <= 0.45 * queue[0]["size"]:
                continue
            across = where != side
            belief = (icon["belief"] + 0.2 * across
                      + 0.45 * any(abs(icon["size"] / other["size"] - 1) < 0.05 for other in queue))
            vivid = icon["colour"].max() - icon["colour"].min() > 60
            if not (across or vivid) and icon["quality"] > 1.2 and icon["uneven"] > 10:
                continue  # letters
            if belief <= (0.95 if across else 1.45) or (
                    icon["piece"] in "IO" and not (vivid and (across or icon["quality"] > 0.9))):
                continue
            if best is None or belief + 0.5 * across > best[0]:
                best = (belief + 0.5 * across, icon["piece"], icon)
    icons = list(queue) + ([best[2]] if best else [])
    return [icon["piece"] for icon in queue], best[1] if best else None, icons, runs_on


def _stands_on_border(table, frame):
    """Whether the lowest row of a frame is the border under the field.

    It is when all its cells look alike, unlike the row above, and like what lies left and right.
    """
    left, bottom, wide, tall = frame
    height, width = table.shape[0] - 1, table.shape[1] - 1
    if left < wide or left + (COLUMNS + 1) * wide > width or bottom > height + 1:
        return False
    row = _samples(table, frame, 3)[:2 * COLUMNS]
    beside = np.stack([_samples(table, (left + aside * wide, *frame[1:]), 3)[cell]
                       for aside, cell in ((-1, 0), (1, COLUMNS - 1))])
    border = np.median(row[:COLUMNS], 0)
    return bool(_distance(row[:COLUMNS], border).max() < 6 and _distance(beside, border).max() < 6
                and np.median(_distance(row[COLUMNS:], border)) > 15)


def _corners_apart(first, second):
    """Largest distance between the corners of two frames, in cells of the second."""
    wide, tall = second[2:]
    return max(abs(first[0] - second[0]) / wide, abs(first[1] - second[1]) / tall,
               abs(first[0] + COLUMNS * first[2] - second[0] - COLUMNS * wide) / wide,
               abs(first[1] - ROWS * first[3] - second[1] + ROWS * tall) / tall)


def _leaders(ranked):
    """The best few frames that are not nearly the same one."""
    kept = []
    for rank, frame in ranked:
        if all(_corners_apart(frame, other) > 0.12 for _, other in kept):
            kept.append((rank, frame))
            if len(kept) == LEADERS:
                break
    return kept


def _worth(rank, score):
    """How well a frame fits, by its place and by the cells read in it."""
    return RANK_SHARE * rank + min(score, MOST_SCORE)


def read_open(array, other=None):
    """Frame, cells and previews of a screenshot, or `None` where no playfield is found.

    `other` is a frame another reader used, `(left, bottom, cell width, cell height)` in pixels.
    It is one more frame to choose from, and its rank is returned beside the rank of the frame
    chosen here.
    """
    small, factor = _shrink(array)
    frames = _Frames(small)
    ranked = frames.ranked()
    other_rank = None
    if other is not None:
        given = tuple(float(value / factor) for value in other)
        other_rank = frames.rank(given)
        if other_rank is not None:
            ranked = sorted(ranked + [(other_rank, given)], reverse=True)
    if not ranked:
        return None
    picture = array.astype(np.float32)
    table = _summed(array)
    best = None
    for rank, first in _leaders(ranked):
        options = [first, frames.settled(first)]
        if _stands_on_border(frames.table, first):
            options = [(option[0], option[1] - first[3], *option[2:]) for option in options]
        for option in options:
            option = tuple(float(value * factor) for value in option)
            found = _read_cells(table, option)
            if found is not None:
                worth = _worth(rank, found["score"])
                if best is None or worth > best[0]:
                    best = (worth, rank, option, found)
    if best is None:
        return None
    _, rank, frame, cells = best
    queue, hold, icons, runs_on = _previews(picture, frame, list(cells["colours"].values()))
    return dict(cells, frame=frame, rank=rank, other_rank=other_rank, queue=queue, hold=hold,
                icons=icons, runs_on=runs_on)


def _same_frame(first, second):
    """Whether two frames put every corner within 0.4 of a cell of each other."""
    return _corners_apart(first, second) < 0.4


def _landing(state):
    taken = {(column, row) for row, line in enumerate(state.board.rows)
             for column, cell in enumerate(line) if cell.occupied}
    return _lower(state.active.cells, _fall(state.active.cells, taken))


def _against_the_picture(array, state, frame):
    """Whether the ghost of a read looks like the empty cells around it, how many of its locked
    cells do, and how many of its empty cells look like its blocks instead.

    Where something covers the field the empty cells do not look alike and nothing is claimed.
    """
    left, bottom, wide, tall = frame
    tops = bottom - (np.arange(ROWS)[:, None] + 1) * tall
    lefts = left + np.arange(COLUMNS)[:, None] * wide

    def looks(spots):
        spots = np.array(spots)
        rows = np.clip(np.round(tops + spots * tall).astype(int), 0, array.shape[0] - 1)
        columns = np.clip(np.round(lefts + spots * wide).astype(int), 0, array.shape[1] - 1)
        look = array[rows.ravel()][:, columns.ravel()]
        look = look.reshape(ROWS, len(spots), COLUMNS, len(spots), 3)
        return look.transpose(0, 2, 1, 3, 4).astype(np.float32)

    look = looks([0.03, 0.14, 0.32, 0.5, 0.68, 0.86, 0.97])
    locked = np.array([[bool(cell.occupied) for cell in line] for line in state.board.rows[:ROWS]])
    taken, mark = locked.copy(), np.zeros_like(locked)
    for kept, piece in ((mark, state.ghost), (taken, state.active)):
        for column, row in piece.cells:
            if 0 <= row < ROWS and 0 <= column < COLUMNS:
                kept[row, column] = True
    mark &= ~taken
    seen = np.round(tops + 0.03 * tall) >= 0
    empty = ~taken & ~mark & seen
    if empty.sum() < 12:
        return False, 0, 0
    usual_look = np.median(look[empty], 0)
    left_out = 0
    if locked.any():
        inner = looks([0.24, 0.32, 0.41, 0.5, 0.59, 0.68, 0.76])  # clear of grid lines and gaps
        bare = np.median(inner[empty], 0)
        unlike = _distance(inner, bare)
        least = max(UNLIKE_EMPTY, float(np.median(unlike[locked])) / 2,
                    3 * float(np.percentile(unlike[empty], 75)))
        # A digit or a letter over the field fills its cells in part and looks like no block.
        full = (np.abs(inner - bare).max(-1) > UNLIKE_EMPTY).mean((-1, -2)) > 0.7
        left_out = sum(float(_distance(inner[row, column][None], inner[locked]).min()) < SAME_PAINT
                       for row, column in np.argwhere(empty & full & (unlike > least)))
    gap = _distance(look, usual_look)
    usual = float(np.percentile(gap[empty], 90))
    if usual >= 12:
        return False, 0, left_out
    unseen = bool(mark.any()) and float(np.median(gap[mark])) < max(3.0, 1.5 * usual)
    return unseen, int((locked & seen & (gap < 5)).sum()), left_out


def doubts(array, state, info):
    """What makes a read by appearance unlikely to be a whole one, or an empty list."""
    if state is None:
        return ["no-read"]
    lattice = state.board.lattice
    if abs(lattice.u[1]) > 0.01 * lattice.u[0] or info.get("frameless_diagram"):
        return []  # this reader knows upright games only
    frame = (*lattice.origin, lattice.u[0], -lattice.v[1])
    found = []
    unseen, hollow, left_out = _against_the_picture(array, state, frame)
    if state.ghost.status != "observed":
        found.append("no-ghost")
    elif len(state.active.cells) == 4 and max(row for _, row in state.active.cells) < ROWS:
        # A piece still above the field, or partly so, says little about where its ghost belongs.
        if frozenset(state.ghost.cells) != _landing(state):
            found.append("ghost-elsewhere")
        elif set(state.ghost.cells) == set(state.active.cells):
            found.append("landed")  # a piece at rest, or a mark taken for the piece
        elif unseen:
            found.append("ghost-unseen")
    if hollow >= HOLLOW:
        found.append("locked-like-empty")
    if left_out:
        found.append("blocks-left-out")
    pieces = [icon.piece for icon in state.queue.items]
    room = (info.get("features") or {}).get("right_room_cells", 0.0)
    if not pieces and (not info.get("board_only") or room > 4):
        found.append("no-queue")
    elif any(pieces[index:index + 3] == ["O"] * 3 for index in range(len(pieces))):
        found.append("blocks-for-pieces")  # the four cells of one preview, each read as a square
    elif len(pieces) == len(set(pieces)) == len(SHAPES):
        found.append("counts-for-previews")  # one of each piece may be a table of counts
    if len(pieces) < FEW_PREVIEWS:
        found.append("few-previews")  # the games the first reader knows show more
    return found


def _leaves_out(state, frame):
    """The rows in which a frame leaves out blocks of a read, each with the number it leaves out."""
    left, bottom, wide, tall = frame
    lattice, rows = state.board.lattice, {}
    for row, line in enumerate(state.board.rows[:ROWS]):
        for column, cell in enumerate(line):
            x = lattice.origin[0] + (column + 0.5) * lattice.u[0]
            y = lattice.origin[1] + (row + 0.5) * lattice.v[1]
            if cell.occupied and not (left < x < left + COLUMNS * wide
                                      and bottom - ROWS * tall < y < bottom):
                rows[row] = rows.get(row, 0) + 1
    return rows


def _shown_above(array, frame, piece):
    """Whether a preview of this piece stands above the field, where this reader seldom looks."""
    left, bottom, wide, tall = frame
    top = int(bottom - ROWS * tall)
    strip = array[int(max(0, top - 4 * tall)):max(0, top),
                  int(max(0, left - wide)):int(max(0, left + (COLUMNS + 3) * wide))]
    return any(icon["piece"] == piece and _belief(icon, []) > 0.75
               for icon in _region_icons(strip.astype(np.float32), wide, tall / wide))


def _part_of(pieces, queue):
    """Whether previews of more than one kind are all in the first read's queue, side by side."""
    first = [icon.piece for icon in queue.items]
    return len(set(pieces)) > 1 and any(first[index:index + len(pieces)] == pieces
                                        for index in range(len(first)))


def _as_returned(info, state):
    """The facts about a read with those that the confidence rule asks of its pieces brought up to date.

    The rule must judge the read that is returned, not the one it replaces.
    """
    if not info.get("features"):
        return info
    active, ghost = bool(state.active.cells), bool(state.ghost.cells)
    return dict(info, features=dict(
        info["features"], queue_len=float(len(state.queue.items)),
        hold_present=float(state.hold.piece is not None), board_only=0.0,
        active_present=float(active), ghost_present=float(ghost),
        ghost_without_active=float(ghost and not active),
        queue_missing=float(not state.queue.items)))


def second_opinion(array, state, info):
    """Replace a doubtful read by appearance with this reader's, where that one fits better."""
    reasons = doubts(array, state, info)
    if not reasons:
        return state, info
    frame = None
    if state is not None:
        lattice = state.board.lattice
        frame = (*lattice.origin, lattice.u[0], -lattice.v[1])
    read = read_open(array, frame)
    if read is None or read["rank"] < LEAST_RANK:
        return state, info
    same = frame is not None and _same_frame(frame, read["frame"])
    # Where the first read stands on a much worse frame, less is asked of this one.
    worse = frame is None or (not same and read["other_rank"] is not None
                              and read["rank"] - read["other_rank"] > WORSE_FRAME)
    other = open_state(read)
    note = dict(open_read=dict(reasons=reasons, score=read["score"], rank=read["rank"]))
    # A first read whose piece and ghost fit is not given up for one that sees no ghost, nor because
    # the piece lies on its own mark.  It is in three cases: it took this reader's falling piece for
    # locked blocks; few previews come with a piece at rest that this reader does not see; or few
    # previews come with a ghost that this reader misses although it sees the very same cells.
    floats = state is not None and bool(read["active"]) and all(
        state.board.rows[row][column].occupied for column, row in read["active"])
    one_piece = same and set(state.active.cells) == set(read["active"] or ())
    apart = read["locked"] ^ {(column, row) for row, line in enumerate(state.board.rows)
                              for column, cell in enumerate(line) if cell.occupied} if same else ()
    agrees = one_piece and not apart
    weak = (set(reasons) <= WEAK_DOUBTS and not floats
            and not (agrees and "few-previews" in reasons and "landed" not in reasons)
            and (reasons == ["landed"] or not read["ghost"])
            and (one_piece and len(apart) <= COLUMNS or not {"landed", "few-previews"} <= set(reasons)))
    # In a game that looks familiar, a frame that fits less well than the first one needs sure cells.
    poorer = ("few-previews" not in reasons and read["other_rank"] is not None
              and read["rank"] < read["other_rank"] - 1.0)
    least = (LEAST_SCORE_WORSE_FRAME if worse else LEAST_SCORE_WEAK if weak or poorer
             else LEAST_SCORE)
    # Few previews say nothing against a board whose piece and ghost this reader confirms: what
    # else it sees there may be lettering.
    confirmed = (one_piece and not agrees and set(reasons) <= WEAK_DOUBTS and bool(read["ghost"])
                 and set(state.ghost.cells) == set(read["ghost"]))
    # A frame that leaves out blocks of the first read must fit clearly better.  The border under a
    # field is no block, but it runs all the way across, and there the first read finds no whole ghost.
    lost = _leaves_out(state, read["frame"]) if frame is not None and not same else {}
    drops = (bool(lost) and read["other_rank"] is not None
             and read["rank"] - read["other_rank"] < CLEARLY_BETTER
             and (set(reasons) <= WEAK_DOUBTS or min(lost.values()) < COLUMNS))
    # Nor does a reader that sees the same board and no preview speak against one above the field.
    nothing_new = (agrees and not read["queue"] and bool(state.queue.items)
                   and not {"blocks-for-pieces", "counts-for-previews"} & set(reasons)
                   and _shown_above(array, frame, state.queue.items[0].piece))
    if read["score"] >= least and not confirmed and not drops and not nothing_new:
        kept = dict(info) if same else {}  # what was measured on another frame says nothing here
        queue, hold = read["queue"], read["hold"] or "empty"
        if (state is not None and "blocks-for-pieces" not in reasons
                and len(queue) < len(state.queue.items) and _part_of(queue, state.queue)):
            # This reader follows one column; a queue on several lines is longer than what it sees.
            other = replace(other, queue=state.queue, hold=state.hold)
            queue, hold = [icon.piece for icon in state.queue.items], state.hold.piece or "empty"
        return other, dict(_as_returned(kept, other), **note, lattice=other.board.lattice,
                           board_only=False, queue=queue, hold=hold)
    if (same and {"no-queue", "blocks-for-pieces"} & set(reasons) and read["queue"]
            and not read["runs_on"] and not _part_of(read["queue"], state.queue)):
        state = replace(state, queue=other.queue, hold=other.hold)
        return state, dict(_as_returned(info, state), **note, board_only=False,
                           queue=read["queue"], hold=read["hold"] or "empty")
    return state, info


def open_state(read):
    """The `VisionState` of a read made by `read_open`."""
    left, bottom, wide, tall = read["frame"]
    shades = [(icon["piece"], icon["colour"]) for icon in read["icons"]]
    active = _piece(read["active"]) if read["active"] else None
    if active:
        shades.append((active, np.mean([read["colours"][cell] for cell in read["active"]], 0)))

    def cell(column, row):
        taken = (column, row) in read["locked"]
        return Cell(taken, semantic=_piece_type_from_color(read["colours"][(column, row)], shades)
                    if taken else None)

    rows = tuple(tuple(cell(column, row) for column in range(COLUMNS)) for row in range(ROWS))
    pieces = tuple(Icon("observed", piece) for piece in read["queue"])

    def falling(cells):
        return (FallingPiece("observed", active, tuple(sorted(cells))) if cells
                else FallingPiece("absent"))

    return VisionState(Board(rows, Lattice((left, bottom), (wide, 0.0), (0.0, -tall))),
                       falling(read["active"]), falling(read["ghost"]),
                       Queue(pieces, "visible", bool(pieces), bool(pieces)),
                       Icon("observed", read["hold"]) if read["hold"] else Icon("empty"),
                       "needs_review", producer="clean-structure", model_id=None)
