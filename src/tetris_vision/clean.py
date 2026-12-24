"""Structural read of clean, unrotated screenshots.

Real clean screenshots have a fixed 10 x 20 square-cell playfield drawn as a rectangle, blocks
filled inside cells, ghost and active pieces drawn as piece shapes, and hold/queue pieces drawn
as tetromino shapes beside the playfield.  This module reads that structure directly, without a
trained head, and returns `None` when the structure is not found cleanly so the learned read
remains the fallback for blurry, rotated, cropped or otherwise unclear images.

Every rule here is image-generic: it uses the detected lattice, per-cell fill statistics, and
tetromino shape matching (`tetris_vision.shapes`).  There are no per-image constants.
"""
from __future__ import annotations

import math
import threading
from dataclasses import replace

import numpy as np
from PIL import Image, ImageFilter

from .shapes import SHAPES, normalize, rotated_shape
from .state import Board, Cell, FallingPiece, Icon, Lattice, Queue, VisionState

COLUMNS, ROWS = 10, 20
ABOVE_ROWS = 5
PIECE_NAMES = tuple("IOTSZJL")
# A cell is a "solid" fill when its colour is saturated and bright (a coloured mino) or when its
# centre is a uniform dark grey fill (garbage).  Ghost outlines have a dark centre and a ring.
COLOR_SAT = 0.30
COLOR_VALUE = 45.0
COLOR_FILL = 0.65
SOLID_FILL = 0.96
SOLID_COLOR = 0.30
NEUTRAL_GARBAGE = 0.32
GARBAGE_CENTRE = 30.0
GARBAGE_FILL = 0.94
GARBAGE_STRONG = 0.35
GARBAGE_STRONG_FILL = 0.40
GARBAGE_TOP_FILL = 0.05
GHOST_CENTRE = 25.0
GHOST_STRONG = 0.25
GHOST_GROUP_FILL = 0.40
DIM_GHOST_CENTRE_MAX = 95.0
ACTIVE_BRIGHT_CENTRE = 90.0
EDGE_BRIGHT = 0.08
# Panel piece cells are bright saturated fills.  Dark outline and anti-aliased edge pixels also
# have saturation, so a brightness floor is needed to keep them from joining adjacent cells or a
# highlighted panel slot into one large component.
PANEL_COLOR_VALUE = 110.0
PANEL_NEUTRAL_FLOOR = 40.0
PANEL_DIM_NEUTRAL_FLOOR = 30.0
PANEL_BLACK_NEUTRAL_FLOOR = 18.0
PANEL_NEUTRAL_CEIL = 215.0
# Playfield search.  The usual search expects the board to fill much of the frame, and below 60%
# of the frame height it needs a near-complete border near the centre.  When that finds nothing,
# the `anywhere` search accepts a small playfield in any place, with interior grid evidence or a
# complete border (a queue panel has neither).
USUAL_BOARD_HEIGHT = 0.45
USUAL_SHORT_BORDER = 0.96
MIN_BOARD_HEIGHT = 0.20
SHORT_BOARD_BORDER = 0.90
SHORT_BOARD_COMPLETE = 0.97
SHORT_BOARD_SCORE = 1.40
FULL_BORDER = 0.95
DOUBTFUL_BORDER = 0.90
LARGER_BOARD_RATIO = 1.60
LARGER_BOARD_SLACK = 0.50
# A rectangle scoring this much has its own visible cell grid and is never set aside for size.
GRID_CONFIRMED_SCORE = 1.70
# An empty playfield that is not near black: at most this share of near-black cells, one flat colour
# over this share of the board and of its upper rows, and the colour distance that still is field.
FIELD_BLACK = 20.0
FIELD_BLACK_SHARE = 0.10
FIELD_MIN_LEVEL = 20.0
FIELD_SPREAD = 12.0
FIELD_SHARE = 0.30
FIELD_UPPER_SHARE = 0.60
FIELD_KEY = 6.0
FIELD_KEY_RAMP = 6.0
# An inset block face: no quarter reaches this fill, how evenly the four quarters are lit and how solid the middle is.
INSET_FULL_QUARTER = 0.97
INSET_IMBALANCE = 0.45
INSET_CORE_LEVEL = 40.0
INSET_CORE_FILL = 0.97
INSET_SQUARE = 0.93
# A thinly painted ghost: its share of the piece colour, and the colour error of that mix.
LIT_CELL_FIELD = 30.0  # A field darker than this makes an evenly lit cell on it a block.
LIT_CELL_STEP = 30.0
# How far above the usual unlit level a flat unlit cell may sit and still be the field.
FIELD_GLOW = 12.0
GHOST_BLEND_MIN = 0.20
GHOST_BLEND_MAX = 0.62
GHOST_BLEND_ERROR = 20.0
# Refit of the grid to its own cell borders: search range in cells and pitch share, and the edge
# level and gain over the frame's answer that it must reach.
GRID_REACH = 0.18
GRID_STRETCH = 0.015
GRID_REFIT_LEVEL = 4.0
GRID_REFIT_GAIN = 1.30
GRID_SHIFT = 0.15  # A grid this share of a cell off is corrected even when the piece was found.
ROW_STRETCH = 0.25  # How far from square a cell may be, as a share of its width.
# Neighbouring pixels of a flat panel area differ by at most this much in every channel.
SLOT_FLAT = 7.0
SLOT_CONTRAST = 28.0
# Mean level difference between the four cells of one preview.  Drawn cells measured at most 21,
# slices of a short word at least 32.
SLOT_REPEAT = 26.0
SKEW_LIMIT = 15.0
SKEW_MIN = 0.35
SKEW_UPRIGHT = 0.5
# Piece-type colour matching: a locked cell is typed only when its sampled colour is close to
# one panel/active palette colour and clearly closer than to any other palette colour.  An
# unknown type stays None; it is never guessed from a close second colour or from shape.
PIECE_COLOR_LIMIT = 36.0
PIECE_COLOR_MARGIN = 8.0
PIECE_CLUSTER_DISTANCE = 26.0
PIECE_PANEL_LIMIT = 36.0
PIECE_PANEL_MARGIN = 8.0
PIECE_PRIOR_LIMIT = 150.0
FROST_STEPS = (0.0, 0.08, 0.16, 0.24, 0.32, 0.40)
# Clean panel icons are matched more conservatively than frosted board cells: a heavy
# white blend turns a blue J icon into cyan I, so direct panel matching allows only a
# small frost step; unmatched clusters still go to the fitted prior with the full range.
PANEL_FROST_STEPS = (0.0, 0.08)
# The generator zoo's default TETR.IO-like palette (`clients._BASE`).  It is only a prior:
# per-image panel and active colours come first, and a missing type is predicted from this
# prior through a colour map fitted to the frame's own observed pieces only when those
# observed colours are distinct and the fit is well conditioned.  A client with a shared
# or non-identifiable palette gets no prior rather than a guess.
PIECE_PRIOR_RGB = {
    "I": (32, 216, 216), "O": (232, 208, 32), "T": (160, 80, 216),
    "S": (56, 200, 72), "Z": (224, 64, 64), "J": (56, 88, 216),
    "L": (232, 136, 48),
}


class _Planes:
    """Per-pixel planes of one image, each computed at most once.

    Every stage of the read looks at the same brightness, chroma and edge planes.  Arrays hold
    integer pixel values, so summing three channels is exact in any order.
    """

    def __init__(self, array):
        self.array = array
        self.memo = {}

    def _get(self, name, build):
        value = self.memo.get(name)
        if value is None:
            value = self.memo[name] = build()
        return value

    def _channels(self):
        return self._get("rgb", lambda: tuple(self.array[..., k].copy() for k in range(3)))

    def _lum(self):
        if self.array.dtype != np.float32:
            return self.array.mean(2)
        red, green, blue = self._channels()
        total = red + green
        total += blue
        total /= np.float32(3.0)
        return total

    def _extreme(self, function):
        red, green, blue = self._channels()
        value = function(red, green)
        return function(value, blue, out=value)

    def _sat(self):
        value = self.mx - self.mn
        value /= np.maximum(self.mx, np.float32(1.0))
        return value

    def _step(self, axis):
        value = np.zeros(self.lum.shape, dtype=np.float32)
        inner = value[:, :-1] if axis == 1 else value[:-1]
        if inner.size:
            first, second = ((self.lum[:, :-1], self.lum[:, 1:]) if axis == 1
                             else (self.lum[:-1], self.lum[1:]))
            np.subtract(second, first, out=inner)
            np.abs(inner, out=inner)
        return value

    @property
    def lum(self):
        return self._get("lum", self._lum)

    @property
    def mx(self):
        return self._get("mx", lambda: self._extreme(np.maximum))

    @property
    def mn(self):
        return self._get("mn", lambda: self._extreme(np.minimum))

    @property
    def sat(self):
        return self._get("sat", self._sat)

    @property
    def dx(self):
        """Brightness step to the next column; the last column is zero."""
        return self._get("dx", lambda: self._step(1))

    @property
    def dy(self):
        """Brightness step to the next row; the last row is zero."""
        return self._get("dy", lambda: self._step(0))

    @property
    def fill(self):
        return self._get("fill", lambda: _measure_fill_color(self.array))

    def distance(self, color):
        """Euclidean RGB distance of every pixel to one colour."""
        total = None
        for plane, level in zip(self._channels(), np.asarray(color, dtype=np.float32)):
            step = plane - level
            step *= step
            total = step if total is None else np.add(total, step, out=total)
        return np.sqrt(total, out=total)


_READ = threading.local()
_KEPT_PLANES = 3


def _planes(array):
    """The planes of `array`, shared inside one `read_clean` call and never kept after it."""
    kept = getattr(_READ, "planes", None)
    if kept is None:
        return _Planes(array)
    for index, planes in enumerate(kept):
        if planes.array is array:
            kept.append(kept.pop(index))
            return planes
    kept.append(_Planes(array))
    if len(kept) > _KEPT_PLANES:
        kept.pop(0)
    return kept[-1]


def _rgb(image):
    array = np.asarray(image.convert("RGB")).astype(np.float32)
    return array


def _fill_color(array):
    return _planes(array).fill


def _measure_fill_color(array):
    border = np.concatenate((array[0], array[-1], array[:, 0], array[:, -1]), axis=0)
    median = np.median(border, axis=0)
    return tuple(int(round(float(v))) for v in median)


def _rotate_array(array, angle, fill=None):
    if fill is None:
        fill = _fill_color(array)
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")
    rotated = image.rotate(float(angle), resample=Image.BICUBIC, expand=False, fillcolor=fill)
    return np.asarray(rotated).astype(np.float32)


def _skew_search(array):
    """Estimate the deskew angle plus measurable sharpness diagnostics."""
    gray = np.clip(_planes(array).lum, 0, 255).astype(np.uint8)
    height, width = gray.shape
    scale = min(1.0, 520.0 / max(1, height, width))
    image = Image.fromarray(gray, mode="L")
    if scale < 1.0:
        image = image.resize((max(8, int(round(width * scale))), max(8, int(round(height * scale)))),
                             Image.BILINEAR)
    arr = np.asarray(image).astype(np.float32)
    fill = int(np.median(np.concatenate((arr[0], arr[-1], arr[:, 0], arr[:, -1]))))

    def sharpness(angle):
        rotated = image.rotate(float(angle), resample=Image.BILINEAR, expand=False, fillcolor=fill)
        values = np.asarray(rotated).astype(np.float32)
        dx = np.abs(np.diff(values, axis=1)).sum(0)
        dy = np.abs(np.diff(values, axis=0)).sum(1)
        top_x = np.sort(dx)[-12:].astype(np.float64)
        top_y = np.sort(dy)[-12:].astype(np.float64)
        return float(top_x.dot(top_x) + top_y.dot(top_y))

    best_angle = 0.0
    initial = sharpness(0.0)
    # An upright screenshot stacks each straight edge into one row or column, and a turn of one
    # degree either way smears it.  When both neighbours keep less than half of the sharpness, no
    # farther angle has ever come close to it, so the full sweep would only return zero again.
    if max(sharpness(-1.0), sharpness(1.0)) < SKEW_UPRIGHT * initial:
        return {"angle": 0.0, "raw_angle": 0.0, "peak_ratio": 0.0, "clamped": False}
    best_score = initial
    for angle in np.arange(-SKEW_LIMIT, SKEW_LIMIT + 0.01, 1.0):
        score = sharpness(angle)
        if score > best_score:
            best_score, best_angle = score, float(angle)
    coarse = best_angle
    for angle in np.arange(coarse - 1.0, coarse + 1.01, 0.1):
        score = sharpness(angle)
        if score > best_score:
            best_score, best_angle = score, float(angle)
    clamped = abs(best_angle) >= SKEW_LIMIT - 0.01
    applied = 0.0 if abs(best_angle) < SKEW_MIN else float(best_angle)
    return {"angle": applied, "raw_angle": float(best_angle),
            "peak_ratio": float(best_score / max(initial, 1.0) - 1.0),
            "clamped": bool(clamped)}


def _upscale_array(array, factor):
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")
    width, height = image.size
    resized = image.resize((int(round(width * factor)), int(round(height * factor))),
                           Image.LANCZOS)
    return np.asarray(resized).astype(np.float32)


def _same_board(first, second):
    """Whether two axis-aligned lattices are one board, with all sides within half a cell."""
    if first is None:
        return False
    reach = 0.5 * abs(second.u[0])
    return all(abs(a - b) <= reach for a, b in (
        (first.origin[0], second.origin[0]), (first.origin[1], second.origin[1]),
        (first.origin[0] + COLUMNS * first.u[0], second.origin[0] + COLUMNS * second.u[0]),
        (first.origin[1] + ROWS * first.v[1], second.origin[1] + ROWS * second.v[1])))


def _detect_work_lattice(array, skew, anywhere=False):
    """Deskew and recover a lattice on small/downscaled frames before cell sampling."""
    base = _rotate_array(array, skew) if skew != 0.0 else array
    work = base
    factor = 1.0
    work_lattice, confidence = _detect_lattice_array(work, use_strength=abs(skew) > 0.15,
                                             deskewed=abs(skew) > 0.15, anywhere=anywhere)
    if confidence < DOUBTFUL_BORDER and abs(skew) <= 0.15:
        # A playfield edge only a few levels away from the page is too faint to count as an edge,
        # and then a sharper side panel wins with a broken border.  Look again with the dark tones
        # spread out, and take that answer only when its frame is complete and it is another board:
        # the spread also moves the edges of the same board by a few pixels.
        stretched = np.round(255.0 * np.sqrt(np.clip(work, 0.0, 255.0) / 255.0)).astype(np.float32)
        second, second_confidence = _detect_lattice_array(stretched, anywhere=anywhere)
        if (second is not None and second_confidence >= max(FULL_BORDER, confidence + 0.05)
                and not _same_board(work_lattice, second)):
            work_lattice, confidence = second, second_confidence
    pitch = abs(work_lattice.u[0]) if work_lattice is not None else 0.0
    frameless = False
    if work_lattice is None or pitch < 22.0:
        best = None
        for candidate_factor in (2.0, 3.0, 4.0, 6.0):
            if max(base.shape[:2]) * candidate_factor > 2600:
                break
            scaled = _upscale_array(base, candidate_factor)
            candidate, cconf = _detect_lattice_array(scaled, use_strength=True,
                                                     deskewed=abs(skew) > 0.15,
                                                     anywhere=anywhere)
            weak = candidate is None
            if candidate is not None:
                try:
                    support = float(_grid_diagnostics(scaled, candidate).get("grid_support", 0.0))
                except Exception:
                    support = 0.0
                weak = support < 0.75
            if weak:
                diagram = _frameless_grid(scaled)
                if diagram is not None:
                    dlat, dconf = diagram
                    return scaled, dlat, dconf, candidate_factor, True
            if candidate is None:
                continue
            cpit = abs(candidate.u[0])
            if best is None or cpit > best[0]:
                best = (cpit, candidate, cconf, scaled, candidate_factor)
            if cpit >= 22.0:
                break
        if best is not None:
            _, work_lattice, confidence, work, factor = best
    return work, work_lattice, confidence, factor, frameless


def _skew_angle(array):
    """Estimate the rotation angle that makes the dominant grid lines axis-aligned.

    A small downscaled grayscale copy is rotated through candidate angles; the angle that
    maximises the peakiness of the horizontal/vertical edge projections has the sharpest
    axis-aligned lines.  Rotation of the full image is done only when the angle is outside the
    unrotated tolerance, so unrotated frames take the unchanged path.
    """
    return _skew_search(array)["angle"]


def _scale_lattice(lattice, factor):
    return Lattice((lattice.origin[0] / factor, lattice.origin[1] / factor),
                   (lattice.u[0] / factor, lattice.u[1] / factor),
                   (lattice.v[0] / factor, lattice.v[1] / factor))


def _map_lattice_back(lattice, skew, width, height):
    """Map a lattice detected on the deskewed image back to the original image coordinates."""
    theta = math.radians(skew)
    cos, sin = math.cos(theta), math.sin(theta)
    cx, cy = width / 2.0, height / 2.0
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v

    def back(x, y, is_vector=False):
        dx, dy = x, y
        if not is_vector:
            dx, dy = x - cx, y - cy
        rx = dx * cos - dy * sin
        ry = dx * sin + dy * cos
        if not is_vector:
            rx, ry = rx + cx, ry + cy
        return rx, ry

    origin = back(ox, oy)
    u = back(ux, uy, True)
    v = back(vx, vy, True)
    return Lattice(origin, u, v)


def _line_profiles(array):
    planes = _planes(array)
    wide = planes.dx.copy()
    np.maximum(wide[:, 1:], planes.dx[:, :-1], out=wide[:, 1:])
    tall = planes.dy.copy()
    np.maximum(tall[1:], planes.dy[:-1], out=tall[1:])
    return wide.sum(0), tall.sum(1)


def _peaks(profile, count, separation=3):
    order = np.argsort(profile)[::-1]
    chosen = []
    for index in order:
        index = int(index)
        if all(abs(index - other) >= separation for other in chosen):
            chosen.append(index)
        if len(chosen) >= count:
            break
    return sorted(chosen)


def _frameless_grid(array):
    """Recover a bare 10 x 20 cell grid with no game frame (solver/analysis card).

    A board diagram draws all cell borders as thin grid lines, so the outer boundary is a
    normal cell line and has no frame support.  Accept a short lattice only when all nine
    internal column lines and all nineteen internal row lines carry edge support over the
    full board span and the floor line is supported, then fit every line position by least
    squares to remove peak quantisation.  Returns `(lattice, confidence)` or `None`.
    """
    height, width, _ = array.shape
    vertical, horizontal = _edge_support(array)
    vx, hy = _line_profiles(array)
    xpeaks = _peaks(vx, 36)
    ypeaks = _peaks(hy, 48)

    def col_support(x, y0, y1):
        best = 0.0
        for xx in range(max(0, x - 2), min(width, x + 3)):
            value = (vertical[y1, xx] - vertical[y0, xx]) / max(1, y1 - y0)
            if value > best:
                best = value
        return best

    def row_support(y, x0, x1):
        best = 0.0
        left, right = max(0, x0), min(width, x1)
        if right <= left:
            return 0.0
        for yy in range(max(0, y - 1), min(height, y + 2)):
            value = (horizontal[yy, right] - horizontal[yy, left]) / max(1, right - left)
            if value > best:
                best = value
        return best

    best = None
    for ai in range(len(xpeaks)):
        for bi in range(ai + 1, len(xpeaks)):
            xl, xr = xpeaks[ai], xpeaks[bi]
            span = xr - xl
            if span < 120 or span > 0.95 * width:
                continue
            pitch = span / 10.0
            height_ratio = 20 * pitch / height
            if height_ratio < 0.42 or height_ratio > 0.68:
                continue
            for yb in ypeaks:
                yt = yb - 2 * span
                if yt < 0 or yb >= height:
                    continue
                bottom = (horizontal[yb, xr] - horizontal[yb, xl]) / span
                if bottom < 0.5:
                    continue
                cols = [col_support(int(round(xl + k * span / 10.0)), yt, yb)
                        for k in range(1, 10)]
                if min(cols) < 0.25:
                    continue
                rows = [row_support(int(round(yb - k * span / 10.0)), xl, xr)
                        for k in range(1, 20)]
                if min(rows) < 0.25:
                    continue
                score = sum(cols) / 9.0 + sum(rows) / 19.0 + bottom
                if best is None or score > best[0]:
                    best = (score, xl, xr, yt, yb, span)
    if best is None:
        return None
    score, xl, xr, yt, yb, span = best

    def best_vertical(k):
        expect = xl + k * span / 10.0
        lo = max(1, int(round(expect)) - 2)
        hi = min(width - 2, int(round(expect)) + 2)
        best_x, best_value = expect, 0.0
        for xx in range(lo, hi + 1):
            value = (vertical[yb, xx] - vertical[yt, xx]) / max(1, yb - yt)
            if value > best_value:
                best_value, best_x = value, xx
        return float(best_x)

    def best_horizontal(k):
        expect = yb - k * span / 10.0
        lo = max(0, int(round(expect)) - 2)
        hi = min(height - 1, int(round(expect)) + 2)
        best_y, best_value = expect, 0.0
        for yy in range(lo, hi + 1):
            value = (horizontal[yy, xr] - horizontal[yy, xl]) / max(1, xr - xl)
            if value > best_value:
                best_value, best_y = value, yy
        return float(best_y)

    ks = np.arange(11, dtype=np.float64)
    xs = np.array([best_vertical(k) for k in range(11)], dtype=np.float64)
    step_x, origin_x = np.polyfit(ks, xs, 1)
    kk = np.arange(21, dtype=np.float64)
    ys = np.array([best_horizontal(k) for k in range(21)], dtype=np.float64)
    slope_y, bottom_y = np.polyfit(kk, ys, 1)
    step_y = -slope_y
    if not all(np.isfinite([step_x, step_y, origin_x, bottom_y])):
        return None
    if step_x <= 0.0 or step_y <= 0.0:
        return None
    if abs(step_x - step_y) > 0.08 * max(step_x, step_y):
        return None
    if (float(np.max(np.abs(xs - (origin_x + ks * step_x)))) > 2.5
            or float(np.max(np.abs(ys - (bottom_y + kk * slope_y)))) > 2.5):
        return None
    lattice = Lattice((float(origin_x), float(bottom_y)), (float(step_x), 0.0),
                      (0.0, -float(step_y)))
    return lattice, float(min(1.0, score / 3.0))


EDGE_THRESHOLD = 10.0


def _edge_support(array, radius=2):
    """Prefix tables of local horizontal and vertical edge support.

    `vertical` counts rows with a vertical edge in a small window around each x; `horizontal`
    counts columns with a horizontal edge in a small window around each y.  A line's support
    over a span is then the fraction of that span holding an edge, which ignores panel borders
    and text outside the span and survives a playfield whose top or bottom frame is cropped.
    """
    height, width, _ = array.shape
    planes = _planes(array)
    dx, dy = planes.dx > EDGE_THRESHOLD, planes.dy > EDGE_THRESHOLD
    near_x, near_y = dx.copy(), dy.copy()
    for shift in range(1, radius + 1):
        near_x[:, shift:] |= dx[:, :-shift]
        near_x[:, :-shift] |= dx[:, shift:]
        near_y[shift:] |= dy[:-shift]
        near_y[:-shift] |= dy[shift:]
    vertical = np.zeros((height + 1, width), dtype=np.int32)
    np.cumsum(near_x, axis=0, dtype=np.int32, out=vertical[1:])
    horizontal = np.zeros((height, width + 1), dtype=np.int32)
    np.cumsum(near_y, axis=1, dtype=np.int32, out=horizontal[:, 1:])
    return vertical, horizontal


def _inner_floor(horizontal, xl, xr, yb, step, height, vertical=None):
    """Move a chosen floor line from the outside of a thick bottom frame to its inner edge.

    A thick bottom frame gives two horizontal lines: the inner line bounds the cells and the
    outer line bounds the frame.  The strongest line can be either one, so look up to three
    quarters of a cell above `yb` for two supported horizontal edge groups separated by a clear
    gap and take the inner group.  A strong ringing chain climbs as before; a single weak inner
    floor line (support above 0.30 but below 0.50) is kept when it sits a fraction of a cell
    above the chosen floor, while close ringing and full-cell grid lines stay below it.
    """
    span = xr - xl
    low = max(0, yb - int(round(1.10 * step)))
    high = min(height - 1, yb + int(round(0.25 * step)))
    rows = np.arange(low, high + 1)
    support = (horizontal[rows, xr] - horizontal[rows, xl]) / span
    groups = []
    index = 0
    while index < len(rows):
        if support[index] > 0.5:
            start = index
            end = index
            while end + 1 < len(rows) and (support[end + 1] > 0.5
                                           or (end + 2 < len(rows) and support[end + 2] > 0.5)):
                end += 1
            if end - start + 1 >= 3:
                groups.append((int(rows[start]), int(rows[end])))
            index = end + 1
        else:
            index += 1
    def all_sides_continue(y0, y1):
        return y1 - y0 >= 4 and all(
            max(float(vertical[y1, x] - vertical[y0, x])
                for x in range(max(0, edge - 3), min(vertical.shape[1], edge + 4))) > 0.90 * (y1 - y0)
            for edge in (xl, xr))

    lower = None
    for order, group in enumerate(groups):
        if group[0] <= yb <= group[1]:
            lower = order
            break
    if lower is not None:
        order = lower
        while order > 0:
            previous = groups[order - 1]
            gap = groups[order][0] - previous[1]
            if gap < max(3, int(round(0.12 * step))) or gap > int(round(0.50 * step)):
                break
            previous_center = (previous[0] + previous[1]) / 2.0
            if yb - previous_center > 0.90 * step:
                # A full-cell interior grid line sits about one cell above the outer frame;
                # only compression ringing close to the floor belongs to the frame edge.
                break
            if (vertical is not None and yb - previous_center > 0.75 * step
                    and all_sides_continue(previous[1] + 2, yb - 2)):
                # Beveled blocks fill that cell with short lines, which hides the gap.  The side
                # frames of a real floor stop there; beside an interior line they run on.
                break
            order -= 1
        floor = groups[lower]
        floor_center = (floor[0] + floor[1]) / 2.0

        def comb(base):
            # Row lines above a true floor repeat once per cell.  A bevel line drawn inside the
            # bottom minos is not a floor: the rows counted from it miss the real cell borders.
            total = 0.0
            for k in range(1, 13):
                y = int(round(base - k * step))
                if y < 2:
                    break
                near = np.arange(y - 1, min(height, y + 2))
                total += float(((horizontal[near, xr] - horizontal[near, xl]) / span).max())
            return total

        # A badge or banner hanging under the board draws a partial line below the real floor.  A
        # line that spans the whole board within about one cell above it is that floor, provided the
        # side frames end there too.
        def strength(group):
            return float(support[group[0] - low:group[1] - low + 1].max())

        def sides_continue(y0, y1):
            if y1 - y0 < 4:
                return True
            return max(float((vertical[y1, x] - vertical[y0, x]).max()) / (y1 - y0)
                       for x in (np.arange(max(0, edge - 2), min(vertical.shape[1], edge + 3))
                                 for edge in (xl, xr))) > 0.60

        if vertical is not None and strength(floor) <= 0.85:
            linked = lower
            while linked > 0 and groups[linked][0] - groups[linked - 1][1] <= int(round(0.50 * step)):
                linked -= 1
                if (strength(groups[linked]) >= 0.97
                        and not sides_continue(groups[linked][1] + 3, floor[0] - 3)):
                    return (groups[linked][0] + groups[linked][1]) // 2

        needed_comb = 0.90 * comb(floor_center)
        if order < lower:
            climbed = (groups[order][0] + groups[order][1]) // 2
            if comb(climbed) >= needed_comb:
                return climbed
        limit = max(0, int(round(floor[0] - 0.75 * step)))
        weak = []
        index = len(rows) - 1
        while index >= 0 and rows[index] >= limit:
            if rows[index] < floor[0] and support[index] > 0.30:
                end = index
                start_idx = index
                while start_idx > 0 and rows[start_idx - 1] >= limit and support[start_idx - 1] > 0.30:
                    start_idx -= 1
                length = end - start_idx + 1
                if length >= 2:
                    weak.append((int(rows[start_idx]), int(rows[end]), start_idx, end))
                index = start_idx - 1
            else:
                index -= 1
        min_gap = max(3, int(round(0.15 * step)))
        for start_row, end_row, start_idx, end_idx in weak:
            center = (start_row + end_row) / 2.0
            distance = floor_center - center
            if floor[0] - end_row < min_gap:
                continue
            if 0.25 * step <= distance <= 0.60 * step:
                values = support[start_idx:end_idx + 1].astype(np.float64)
                if values.sum() > 0.0:
                    positions = rows[start_idx:end_idx + 1].astype(np.float64)
                    center = float(np.dot(positions, values) / values.sum())
                if comb(center) >= needed_comb:
                    return int(round(center))
    return yb


def _compression_blockiness(array):
    """Ratio of 8-pixel block-boundary gradients to others (JPEG quantisation cue)."""
    height, width, _ = array.shape
    if height <= 16 or width <= 16:
        return 1.0
    planes = _planes(array)
    dx, dy = planes.dx[:, :-1], planes.dy[:-1]
    boundary_x = dx[:, 7::8].mean()
    other_x = np.delete(dx, np.s_[7::8], axis=1).mean()
    boundary_y = dy[7::8, :].mean()
    other_y = np.delete(dy, np.s_[7::8], axis=0).mean()
    return float((boundary_x / max(other_x, 1e-3) + boundary_y / max(other_y, 1e-3)) / 2.0)


def _row_pitch(array, xl, xr, yb, step, use_comb=False):
    """Measure the row pitch from the length of the vertical frame lines.

    The frame lines run the board's full 20 rows, so a vertical edge run ending at the floor
    gives the row pitch even when cells are taller or shorter than they are wide.  A run cut by
    the image top cannot measure 20 rows and is skipped.  When no side gives a plausible length
    (between 0.92 and 1.07 of the column pitch), the square fallback `step` is returned.
    """
    height, width, _ = array.shape
    planes = _planes(array)
    gx_raw, gy_raw = planes.dx[:, :-1], planes.dy[:-1]

    def border_extent(xc):
        lo, hi = max(0, xc - 5), min(width - 1, xc + 6)
        strength = gx_raw[:, lo:hi].max(1)
        strip = strength > EDGE_THRESHOLD
        anchor = None
        for distance in range(0, int(round(0.50 * step)) + 1):
            for yy in (yb - distance, yb + distance):
                if 0 <= yy < height and strip[yy]:
                    anchor = yy
                    break
            if anchor is not None:
                break
        if anchor is None:
            return None
        top, gap, yy = anchor, 0, anchor
        while yy > 0:
            yy -= 1
            if strip[yy]:
                top, gap = yy, 0
            else:
                gap += 1
                if gap > 2:
                    break
        end, gap, yy = anchor, 0, anchor
        while yy < height - 1:
            yy += 1
            if strip[yy]:
                end, gap = yy, 0
            else:
                gap += 1
                if gap > 2:
                    break
        return top, end

    estimates = []
    for xc in (xl, xr):
        extent = border_extent(xc)
        if extent is None or extent[0] <= 1:
            continue  # a frame cut by the image top cannot measure all 20 rows
        value = (extent[1] - extent[0]) / 20.0
        if 0.92 * step <= value <= 1.07 * step:
            estimates.append(value)
    pitch = min(estimates) if estimates else step
    # Compression ringing can extend the vertical frame run a few pixels past the real frame,
    # overstating the row pitch until the predicted top of the board lies above the image even
    # though the top frame is visible.  When that happens, measure the visible top frame line
    # instead and derive the pitch from it.
    if yb - 20.0 * pitch < -0.5:
        predicted_top = yb - 20.0 * pitch
        low = max(0, int(math.floor(predicted_top - 0.5 * step)))
        high = min(height - 2, int(math.ceil(predicted_top + 0.5 * step)))
        x0, x1 = max(0, int(math.ceil(xl))), min(width, int(math.ceil(xr)))
        if high >= low and x1 - x0 >= 4:
            edge_rows = gy_raw[:, x0:x1]
            support = (edge_rows > EDGE_THRESHOLD).mean(1)
            candidate = support[low:high + 1]
            if len(candidate) and float(candidate.max()) > 0.60:
                y_top = low + int(np.argmax(candidate))
                adjusted = (yb - y_top) / 20.0
                if 0.92 * step <= adjusted <= 1.07 * step:
                    pitch = adjusted
    # Fit the row pitch to the full comb of horizontal grid lines inside the board interior.
    # A clipped side frame can shorten a vertical edge run (for example on a deskewed rotation),
    # while all interior horizontal lines still share one pitch across the full height.  A side
    # frame can also run past the board top/bottom (scenery, panel border, compression tail),
    # overstating its 20-row span; when the always-measured comb disagrees strongly with the
    # frame-run estimate, the comb is authoritative.  Small disagreements keep the frame-run
    # estimate because downscale blur can bias the comb slightly.
    comb_pitch = None
    x0, x1 = max(0, int(math.ceil(xl + 0.15 * (xr - xl)))), min(
        width, int(math.floor(xr - 0.15 * (xr - xl))))
    if x1 - x0 >= 4:
        profile = gy_raw[:, x0:x1].mean(1)
        median = float(np.median(profile)) if len(profile) else 0.0
        candidates = np.linspace(0.90 * step, 1.08 * step, 181)
        near = profile.astype(np.float64)
        near[1:] = np.maximum(near[1:], profile[:-1])
        near[:-1] = np.maximum(near[:-1], profile[1:])
        lines = np.rint(yb - np.arange(21)[None, :] * candidates[:, None]).astype(int) - 1
        inside = (lines >= 0) & (lines < len(profile))
        values = np.where(inside, near[np.clip(lines, 0, len(profile) - 1)], 0.0)
        counts = inside.sum(1)
        usable = (counts >= 15) & ((values > max(3.0, 2.0 * median)).sum(1) >= 8)
        if usable.any():
            scores = np.where(usable, values.sum(1) / np.maximum(counts, 1), -1.0)
            best = int(np.argmax(scores))
            if scores[best] > max(2.0, 1.5 * median):
                comb_pitch = float(candidates[best])
    if comb_pitch is not None:
        # Two agreeing side-frame runs that match the square column pitch are authoritative;
        # a single or non-square frame run that disagrees strongly loses to the comb.
        square_confirmed = (len(estimates) >= 2
                            and max(abs(e - step) for e in estimates) <= 0.02 * step
                            and max(estimates) - min(estimates) <= 0.02 * step)
        if (use_comb or not estimates
                or (not square_confirmed
                    and abs(comb_pitch - pitch) > max(0.03 * step, 0.60))):
            pitch = comb_pitch
        # A thick frame or a header strip lengthens the side runs by a few pixels, which is a
        # third of a cell by the top row.  When the interior lines and the column pitch agree
        # with each other and not with the frame, they are two measurements against one.
        # A larger difference is perspective, which the rectification needs to see.
        elif (max(0.25, 0.006 * step) < abs(pitch - step) <= 0.015 * step
              and abs(comb_pitch - step) <= 0.35 * abs(pitch - step)):
            pitch = comb_pitch
    return pitch


def _first_content(view, fill):
    """Index of the first line of `view` with a pixel off the flat colour `fill`."""
    for start in range(0, len(view), 32):
        lines = (np.abs(view[start:start + 32] - fill) > 6.0).any((1, 2))
        if lines.any():
            return start + int(np.argmax(lines))
    return None


def _window_box(array):
    """The box of a window pasted on one flat colour, or `None` when the frame has no such margin.

    A flat strip counts as a margin only when a straight edge ends it: the first line inside must
    differ from the strip over almost its whole length.  A dark game background fading into its
    own dark border therefore stays part of the frame.
    """
    height, width, _ = array.shape
    box = [0, 0, width, height]
    for side in (0, 1, 2, 3):
        view = array[box[1]:box[3], box[0]:box[2]]
        view = view if side in (1, 3) else view.transpose(1, 0, 2)
        view = view if side in (0, 1) else view[::-1]
        fill = np.median(view[0], axis=0)
        first = _first_content(view, fill)
        if first is None or first < 8:
            continue
        # The content spans at least what its first lines span, so a broken edge there is final.
        edge = (np.abs(view[first:first + 3] - fill).max(2) > 6.0).any(0)
        seen = np.flatnonzero(edge)
        if len(seen) < 0.95 * (seen[-1] - seen[0] + 1):
            continue
        differs = np.abs(view - fill).max(2) > 6.0
        # The neighbouring sides may still carry their own margins, so measure the edge over
        # the span the content occupies.
        inside = np.flatnonzero(differs.any(0))
        if edge[inside[0]:inside[-1] + 1].mean() < 0.95:
            continue
        if side < 2:
            box[side] += first
        else:
            box[side] -= first
    if box[2] - box[0] < 120 or box[3] - box[1] < 120:
        return None
    # One straight edge alone can be a tall side panel of the game; a window shows at least two.
    if sum(value != full for value, full in zip(box, (0, 0, width, height))) < 2:
        return None
    # A thin flat strip can belong to the game (a plain page below the floor line, whose edge is
    # needed to find the floor); only a margin that is a real share of the frame is a desktop.
    if (box[2] - box[0]) * (box[3] - box[1]) > 0.85 * width * height:
        return None
    # A bare ten-by-twenty playfield is not a window: its outer frame line is only visible
    # against what surrounds it, so it is read in place.
    if abs((box[2] - box[0]) / (box[3] - box[1]) - 0.50) < 0.03:
        return None
    return tuple(box)


# Numbers and letters over the board: how white, how black, how wide their soft rim is in cells, and
# the part of a cell that must stay in sight to judge it.
STROKE_WHITE = 185.0
STROKE_BLACK = 45.0
STROKE_RIM = 0.12
STROKE_VISIBLE = 0.06
STROKE_MIN_PITCH = 10.0
WORD_LIT = 60.0
WORD_MIN_PITCH = 14.0
WORD_MOST = 400
# Two bags: no game shows more previews, and a longer row of shapes is a pattern in the picture.
MAX_PREVIEWS = 14
# Straight edges of a window on a picture: the step that counts as an edge, how far apart the
# samples along a line are, the most lines tried per direction, and the size limits of a window
# as shares of the frame.
WINDOW_EDGE = 8.0
WINDOW_STEP = 4
WINDOW_LINES = 24
WINDOW_SHARE = (0.12, 0.85)


def _edge_lines(view):
    """Positions of the longest straight edges between lines of `view`, with their running sums."""
    steps = np.ascontiguousarray(view[:, ::WINDOW_STEP])
    edge = np.zeros(steps.shape, dtype=bool)
    edge[1:] = np.abs(steps[1:] - steps[:-1]) > WINDOW_EDGE
    exact = edge.sum(1)
    edge[1:] |= edge[:-1].copy()  # a resized edge is spread over two lines
    support = edge.sum(1)
    kept = []
    for line in np.argsort(-support, kind="stable"):
        if support[line] < 0.25 * edge.shape[1] or len(kept) >= WINDOW_LINES:
            break
        if all(abs(line - other) > 3 for other in kept):
            kept.append(int(line))
    kept.sort()
    places = [line - 1 if line and exact[line - 1] >= exact[line] else line for line in kept]
    sums = np.zeros((len(kept), edge.shape[1] + 1), dtype=np.int64)
    np.cumsum(edge[kept], axis=1, out=sums[:, 1:])
    return [0] + places + [len(view)], sums


def _edge_spans(sums, across):
    """`spans[line, i, j]`: 2 when the edge runs from `across[i]` to `across[j]` and ends at both.

    1 marks an edge seen over most of that length: one side of a window may blend into what is
    behind it.  The frame's own two sides, first and last, always count as whole.
    """
    total = sums.shape[1] - 1
    marks = [min(total, round(value / WINDOW_STEP)) for value in across]
    spans = np.full((len(sums) + 2, len(marks), len(marks)), 2, dtype=np.int8)
    spans[1:-1] = 0
    first, second = np.nonzero(np.subtract.outer(marks, marks).T >= 26)
    if not len(sums) or not len(first):
        return spans
    marks = np.asarray(marks)
    low, high = marks[first] + 1, marks[second] - 1
    end = np.maximum(4, (high - low) // 12)

    def share(start, stop):
        return (sums[:, stop] - sums[:, start]) / (stop - start)

    def beyond(start, stop):
        """The edge does not run on past its end, where the frame leaves room to see that."""
        room = (start >= 0) & (stop <= total)
        return ~room | (share(np.where(room, start, 0), np.where(room, stop, 1)) <= 0.6)

    seen = share(low, high)
    good = ((seen >= 0.88) & (share(low, low + end) >= 0.5) & (share(high - end, high) >= 0.5)
            & beyond(low - 2 - end, low - 2) & beyond(high + 2, high + 2 + end))
    spans[1:-1, first, second] = np.where(good, 2, seen >= 0.60)
    return spans


def _picture_window_box(array):
    """The box of a window lying on a picture or on other windows and whether all its edges are
    whole, or `None`.

    The box is made of straight edges that stop at each other's ends; one or two of its sides may
    be the frame's own.  A tall box is a playfield with its frame, not a game window.
    """
    lum = _planes(array).lum
    height, width = lum.shape
    columns, column_sums = _edge_lines(lum.T)
    rows, row_sums = _edge_lines(lum)
    if len(columns) + len(rows) < 6:
        return None
    upright = _edge_spans(column_sums, rows)
    level = _edge_spans(row_sums, columns)
    found = []
    for i, x0 in enumerate(columns):
        for j in range(i + 1, len(columns)):
            wide = columns[j] - x0
            for p, q in np.argwhere(upright[i] + upright[j] >= 3):
                tall = rows[q] - rows[p]
                sides = (upright[i, p, q], upright[j, p, q], level[p, i, j], level[q, i, j])
                if q <= p or sum(sides) < 7:
                    continue
                share = wide * tall / (width * height)
                if (min(wide, tall) < 120 or wide < 0.70 * tall
                        or not WINDOW_SHARE[0] <= share <= WINDOW_SHARE[1]):
                    continue
                beside = (i > 0) + (j < len(columns) - 1)
                above = int(p > 0) + int(q < len(rows) - 1)
                # Two lines across the whole frame are a band of the game, and a weak edge beside
                # the frame's own is a panel's.
                whole = sum(sides) == 8
                if beside and above and (whole or beside + above == 4):
                    found.append(((whole, beside + above), share,
                                  (x0, rows[p], columns[j], rows[q])))
    if not found:
        return None
    found = [item for item in found if item[0][0]] or found
    largest = max(share for _, share, _ in found)
    (whole, _), _, box = max(item for item in found if item[1] >= 0.5 * largest)
    return box, bool(whole)


def detect_lattice(image):
    """Detect the playfield rectangle as a bottom-left Lattice.

    Returns `(lattice, confidence)` or `(None, 0.0)`.  The playfield is the 10 x 20 square-cell
    grid whose left, right and bottom frame lines (or top line when the bottom is cropped) hold
    edge support over most of their span, with interior cell-grid lines supporting it.  Support
    is measured only inside the candidate span, so a panel border or text cannot win a rectangle
    of its own.  Frames without a top border (empty boards) are handled because the top line is
    optional, and a candidate whose vertical borders continue well below its bottom line is
    rejected: that line is an interior stack edge, not the floor.  A slightly rotated frame is
    deskewed first and the detected lattice is mapped back to the original image coordinates.
    """
    array = _rgb(image)
    window = _window_box(array)
    if window is not None:
        x0, y0, x1, y1 = window
        lattice, confidence = _detect_source_lattice(array[y0:y1, x0:x1])
        return (None if lattice is None else _shift_lattice(lattice, x0, y0)), confidence
    return _detect_source_lattice(array)


def _detect_source_lattice(array):
    skew = _skew_angle(array)
    work, work_lattice, confidence, factor, _frameless = _detect_work_lattice(array, skew)
    if work_lattice is None:
        work, work_lattice, confidence, factor, _frameless = _detect_work_lattice(
            array, skew, anywhere=True)
    if work_lattice is None:
        return None, 0.0
    if factor != 1.0:
        work_lattice = _scale_lattice(work_lattice, factor)
    if skew != 0.0:
        return _map_lattice_back(work_lattice, skew, array.shape[1], array.shape[0]), confidence
    return work_lattice, confidence


def _detect_lattice_array(array, use_strength=False, deskewed=False, anywhere=False):
    height, width, _ = array.shape
    vertical, horizontal = _edge_support(array)
    if use_strength:
        planes = _planes(array)
        gx, gy = planes.dx[:, :-1], planes.dy[:-1]
        gx_local = gx.copy()
        for shift in range(1, 3):
            gx_local[:, shift:] = np.maximum(gx_local[:, shift:], gx[:, :-shift])
            gx_local[:, :-shift] = np.maximum(gx_local[:, :-shift], gx[:, shift:])
        gy_local = gy.copy()
        for shift in range(1, 3):
            gy_local[shift:, :] = np.maximum(gy_local[shift:, :], gy[:-shift, :])
            gy_local[:-shift, :] = np.maximum(gy_local[:-shift, :], gy[shift:, :])
        v_str = np.zeros((height + 1, gx.shape[1]), dtype=np.float32)
        v_str[1:] = np.cumsum(gx_local, axis=0)
        h_str = np.zeros((gy.shape[0], width + 1), dtype=np.float32)
        h_str[:, 1:] = np.cumsum(gy_local, axis=1)
    vx, hy = _line_profiles(array)
    xpeaks = _peaks(vx, 36)
    # The search reads whole columns of both tables, so keep them contiguous by column.
    column_edges = np.ascontiguousarray(vertical.T)
    row_edges = np.ascontiguousarray(horizontal.T)

    def col_support(x, y0, y1):
        near = column_edges[max(0, x - 2):min(width, x + 3)]
        count = (near.take(y1, axis=1) - near.take(y0, axis=1)).max(0)
        return (count / np.maximum(1, y1 - y0)).astype(np.float32)

    def col_strength(x, y0, y1):
        length = np.maximum(1, y1 - y0 + 1)
        result = np.zeros_like(y0, dtype=np.float32)
        for xx in range(max(0, x - 2), min(gx.shape[1] - 1, x + 2) + 1):
            values = (v_str[y1 + 1, xx] - v_str[y0, xx]) / length
            result = np.maximum(result, values.astype(np.float32))
        return result

    def row_strength(y, xl, xr):
        length = max(1, xr - xl + 1)
        values = (h_str[:, xr + 1] - h_str[:, xl]) / length
        base = np.clip(y, 0, gy.shape[0] - 1)
        result = values[base].astype(np.float32)
        for shift in (-2, -1, 1, 2):
            result = np.maximum(result, values[np.clip(base + shift, 0, gy.shape[0] - 1)].astype(np.float32))
        return result

    def evaluate(xl, xr, span, line, yt_arr, yb_arr, mode):
        # `line` is the share of the span that each image row covers with a horizontal edge.
        valid = (yt_arr >= -0.12 * height) & (yb_arr <= 1.02 * height)
        if not valid.any():
            return None
        # Candidates that fail a hard gate can never win, so they are dropped before the
        # expensive terms are measured; the order of the survivors (and so every tie) is kept.
        yt_arr, yb_arr = yt_arr[valid], yb_arr[valid]
        raw_yt = yt_arr
        yt_arr = np.clip(yt_arr, 0, height - 1)
        yb_arr = np.clip(yb_arr, 0, height - 1)
        if mode == "bottom":
            line_ok = line[yb_arr] > 0.4
        elif mode == "top":
            line_ok = (line[yt_arr] > 0.4) & (line[yb_arr] < 0.5) & (raw_yt >= 0)
        else:
            line_ok = None
        if line_ok is not None:
            if not line_ok.any():
                return None
            raw_yt, yt_arr, yb_arr = raw_yt[line_ok], yt_arr[line_ok], yb_arr[line_ok]
        # A thick bottom frame can be detected on its outer line while the cell grid is
        # anchored on the inner line.  Use the inner line for the row comb when a supported
        # horizontal line sits within three quarters of a cell above the candidate floor.
        row_base_arr = yb_arr
        if mode == "bottom" and not deskewed:
            step_guess = span / 10.0
            reach = max(2, int(round(0.75 * step_guess)))
            min_shift = max(2, int(round(0.30 * step_guess)))
            shifts = np.arange(min_shift, reach + 1)
            support = line[np.clip(yb_arr[None, :] - shifts[:, None], 0, height - 1)]
            best_line = support.max(0)
            best_shift = np.where(best_line > 0.0, shifts[support.argmax(0)], 0)
            floor_line = line[yb_arr]
            mid_line = line[np.clip(yb_arr - best_shift // 2, 0, height - 1)]
            use_inner = ((floor_line >= 0.85) & (best_line >= 0.30)
                         & (best_line <= 0.60) & (best_shift >= min_shift)
                         & (mid_line < 0.30))
            row_base_arr = yb_arr - np.where(use_inner, best_shift, 0)
        bottom = line[yb_arr]
        top = line[yt_arr]
        band = max(4, int(round(0.10 * span)))
        y_end = np.minimum(height - 1, yt_arr + band)
        if use_strength:
            # Rotation clipping erases the outer frame near corners, so measure the side
            # frames over the board interior and let either side confirm the top join.
            inset = max(2, int(round(0.15 * span)))
            side_top = np.minimum(yb_arr - 1, yt_arr + inset)
            side_bottom = np.maximum(side_top + 1, yb_arr - inset)
            left = col_support(xl, side_top, side_bottom)
            right = col_support(xr, side_top, side_bottom)
            gate = np.maximum(col_support(xl, yt_arr, y_end), col_support(xr, yt_arr, y_end))
        else:
            left = col_support(xl, yt_arr, yb_arr)
            right = col_support(xr, yt_arr, yb_arr)
            gate = np.minimum(col_support(xl, yt_arr, y_end), col_support(xr, yt_arr, y_end))
        # A real top frame joins a vertical frame, so a side frame must also be present just
        # under it.  This stops text or panel lines above the board from posing as the top edge.
        gate = np.clip((gate - 0.70) / 0.25, 0.0, 1.0)
        top = top * gate
        if mode == "bottom":
            keep = (left > 0.4) & (right > 0.4) & (bottom > 0.4)
        elif mode == "top":
            keep = (left > 0.4) & (right > 0.4) & (top > 0.4) & (bottom < 0.5) & (raw_yt >= 0)
        else:
            keep = (left > 0.7) & (right > 0.7)
        if not keep.any():
            return None
        yt_arr, yb_arr, row_base_arr = yt_arr[keep], yb_arr[keep], row_base_arr[keep]
        left, right, top, bottom = left[keep], right[keep], top[keep], bottom[keep]
        border = (left + right + bottom) / 3.0
        columns = np.zeros(len(yt_arr), dtype=np.float32)
        for k in range(1, 10):
            columns += (col_support(int(round(xl + k * span / 10.0)), yt_arr, yb_arr) > 0.25)
        comb = np.arange(1, 20) * span / 10.0
        comb = line[np.clip(np.round(row_base_arr[None, :] - comb[:, None]).astype(int), 0, height - 1)]
        rows = (comb > 0.25).sum(0).astype(np.float32)
        present = (columns / 9.0 + rows / 19.0) / 2.0
        score = border + 0.25 * top + 0.8 * present + 0.06 * (yb_arr / height)
        if use_strength:
            strength = ((col_strength(xl, yt_arr, yb_arr) + col_strength(xr, yt_arr, yb_arr)
                         + row_strength(yb_arr, xl, xr) + 0.5 * row_strength(yt_arr, xl, xr)) / 3.5)
            score = score + 0.0025 * strength
            col_cont = np.zeros(len(yt_arr), dtype=np.float32)
            for k in range(1, 10):
                col_cont += col_support(int(round(xl + k * span / 10.0)), yt_arr, yb_arr)
            row_cont = np.zeros(len(yt_arr), dtype=np.float32)
            for values in comb:
                row_cont += values.astype(np.float32)
            score = score + 0.40 * (row_cont / 19.0) + 0.10 * (col_cont / 9.0)
        if mode == "bottom":
            ok = np.ones(len(yt_arr), dtype=bool)
            lim = np.minimum(height - 1, yb_arr + max(1, int(round(span / 10.0 * 0.5))))
            start = np.minimum(height - 1, yb_arr + 2)
            below = lim > start
            for xx in (xl, xr):
                near = column_edges[max(0, xx - 2):min(width, xx + 3)]
                drop = ((near.take(lim, axis=1) - near.take(start, axis=1)).max(0)
                        / np.maximum(1, lim - start))
                # A real floor line can sit against a decorative side frame or health bar that
                # continues just below it, which lifts the vertical support after the floor
                # slightly; an interior grid line keeps stronger vertical support below it.
                ok = ok & (~below | (drop < 0.85))
            score = np.where(ok, score, -1)
        elif mode == "top":
            pass  # the gate above already holds for every remaining candidate
        else:
            score = ((left + right) / 2.0 + 0.25 * top + 0.8 * present
                     + 0.06 * (yb_arr / height))
        index = int(np.argmax(score))
        if score[index] <= 0:
            return None
        return (float(score[index]), float(border[index]), xl, xr,
                int(yb_arr[index]), int(yt_arr[index]))

    minimum = MIN_BOARD_HEIGHT if anywhere else USUAL_BOARD_HEIGHT
    yb_bottom = np.arange(int(round(minimum * height)), height)
    yt_top = np.arange(0, int(round((1.0 - minimum) * height)) + 1)

    edge = np.array([height - 1])
    best = None
    best_edge = None
    framed = []
    for ai in range(len(xpeaks)):
        for bi in range(ai + 1, len(xpeaks)):
            xl, xr = xpeaks[ai], xpeaks[bi]
            span = xr - xl
            if span < 120 or span > 0.95 * width:
                continue  # a tightly cropped board-only frame can fill almost the full width
            pitch = span / 10.0
            height_ratio = 20 * pitch / height
            if height_ratio < minimum or height_ratio > 1.15:
                continue
            short_board = height_ratio < 0.60
            line = (row_edges[xr] - row_edges[xl]) / span
            for mode, yt_arr, yb_arr in (
                    ("bottom", yb_bottom - 2 * span, yb_bottom),
                    ("top", yt_top, yt_top + 2 * span),
                    ("edge", edge - 2 * span, edge)):
                candidate = evaluate(xl, xr, span, line, yt_arr, yb_arr, mode)
                if candidate is None:
                    continue
                if short_board and anywhere:
                    if (candidate[1] < SHORT_BOARD_BORDER
                            or (candidate[1] < SHORT_BOARD_COMPLETE
                                and candidate[0] < SHORT_BOARD_SCORE)):
                        continue
                elif short_board and (candidate[1] < USUAL_SHORT_BORDER
                                      or not 0.30 <= (xl + xr) / (2.0 * width) <= 0.70):
                    continue
                if candidate[1] >= FULL_BORDER:
                    framed.append(candidate)
                if mode == "edge":
                    if best_edge is None or candidate[0] > best_edge[0]:
                        best_edge = candidate
                elif best is None or candidate[0] > best[0]:
                    best = candidate
    if best is None or (best_edge is not None and best[1] < 0.80 and best_edge[0] > best[0]):
        best = best_edge
    if best is None:
        return None, 0.0
    # Panels and sub-grids of a playfield are about half its size or less, and a plain empty
    # board has few interior lines to outscore them with.  A much larger rectangle with a
    # complete frame and a comparable score is therefore the playfield.
    # The step repeats because a frame can nest: a sub-grid, then a panel, then the playfield.
    floor_score = best[0] - LARGER_BOARD_SLACK
    while best[0] < GRID_CONFIRMED_SCORE:
        larger = [candidate for candidate in framed
                  if candidate[3] - candidate[2] >= LARGER_BOARD_RATIO * (best[3] - best[2])
                  and candidate[0] >= floor_score]
        if not larger:
            break
        best = max(larger, key=lambda candidate: candidate[0])
    score, border, xl, xr, yb, yt = best
    if border < 0.55:
        return None, 0.0

    def _snap_line(profile, position, radius, clusters=False, single=False):
        lo = max(0, int(round(position - radius)))
        hi = min(len(profile) - 1, int(round(position + radius)))
        if hi < lo:
            return float(position)
        segment = profile[lo:hi + 1]
        peak = float(segment.max())
        if peak <= 0:
            return float(position)
        strong = [i for i in range(lo, hi + 1) if profile[i] >= 0.5 * peak]
        runs = []
        for index in strong:
            if runs and index <= runs[-1][-1] + 1:
                runs[-1].append(index)
            else:
                runs.append([index])
        if single:
            # A horizontal floor line is one thick run.  Two separate runs are an interior
            # grid line plus a frame edge; averaging them moves an already aligned floor.
            if len(runs) != 1:
                return float(position)
            run = runs[0]
            if position < run[0] - 1 or position > run[-1] + 1:
                return float(position)
            strong = run
        elif clusters and len(runs) > 1:
            # A double border line pair can have two nearby peaks; keep the cluster that
            # contains or is nearest the candidate edge instead of averaging both.
            def run_distance(run):
                if run[0] <= position <= run[-1]:
                    return 0.0
                return min(abs(run[0] - position), abs(run[-1] - position))
            strong = min(runs, key=lambda run: (run_distance(run),
                                               abs(float(np.mean(run)) - position)))
        weights = np.array([profile[i] for i in strong], dtype=np.float64)
        return float(np.dot(np.array(strong, dtype=np.float64), weights) / weights.sum())

    span = xr - xl
    step = span / 10.0
    snap_xl = _snap_line(vx, xl, 0.20 * step, clusters=True)
    snap_xr = _snap_line(vx, xr, 0.20 * step, clusters=True)
    same_translation = (abs(snap_xl - xl) > 0.75 and abs(snap_xr - xr) > 0.75
                        and (snap_xl - xl) * (snap_xr - xr) > 0.0)
    snap_y = _snap_line(hy, yb, 0.20 * step, single=True)
    if abs(snap_y - yb) <= 0.20 * step:
        yb = int(round(snap_y))
    yb = _inner_floor(horizontal, xl, xr, yb, step, height, vertical)
    prefer_comb = deskewed or _compression_blockiness(array) >= 1.40
    row_step = _row_pitch(array, xl, xr, yb, step, use_comb=prefer_comb)
    snapped_pitch = (snap_xr - snap_xl) / 10.0
    # Do not let a border snap that locks onto the far edge of a thick frame line stretch
    # the columns away from the measured square row pitch; keep the snap only when it does
    # not worsen that mismatch beyond a small tolerance.
    square_ok = (abs(snapped_pitch - row_step)
                 <= max(abs(step - row_step) + 0.05, 0.20))
    if (square_ok and abs(snap_xl - xl) <= 0.20 * step and abs(snap_xr - xr) <= 0.20 * step
            and not same_translation
            and snap_xr - snap_xl >= span - 0.5 and snap_xr - snap_xl >= 120.0):
        xl, xr = int(round(snap_xl)), int(round(snap_xr))
        span = xr - xl
        step = span / 10.0
        yb = _inner_floor(horizontal, xl, xr, yb, step, height, vertical)
    lattice = Lattice((float(xl), float(yb)), (step, 0.0), (0.0, -row_step))
    return lattice, float(border)


def _fit_grid_line(edge_max, horizontal, slope_limit, fixed_range, mid, fixed_mid, span):
    """Fit one near-axis grid line by maximising its edge response over its full span."""
    if horizontal:
        lo, hi = fixed_mid - 0.38 * span, fixed_mid + 0.38 * span
        fixed = np.arange(max(0, int(lo)), min(edge_max.shape[1], int(hi) + 1), 2)
        if len(fixed) < 8:
            return None
        limit_hi = edge_max.shape[0] - 1
    else:
        lo, hi = fixed_mid - 0.36 * span, fixed_mid + 0.36 * span
        fixed = np.arange(max(0, int(lo)), min(edge_max.shape[0], int(hi) + 1), 2)
        if len(fixed) < 8:
            return None
        limit_hi = edge_max.shape[1] - 1
    mids = np.arange(max(0.0, fixed_range[0]), min(float(limit_hi), fixed_range[1]), 1.5)
    if not len(mids):
        return None
    best = (0.0, 0.0, float(mid))
    for slope in np.linspace(-slope_limit, slope_limit, 25):
        offsets = slope * (fixed - fixed_mid)
        if horizontal:
            coords = np.clip(np.round(mids[:, None] + offsets[None, :]).astype(int), 0, limit_hi - 1)
            values = edge_max[coords, fixed[None, :]].mean(axis=1)
        else:
            coords = np.clip(np.round(mids[:, None] + offsets[None, :]).astype(int), 0, limit_hi - 1)
            values = edge_max[fixed[None, :], coords].mean(axis=1)
        idx = int(np.argmax(values))
        if float(values[idx]) > best[0]:
            best = (float(values[idx]), float(slope), float(mids[idx]))
    score, slope, mid = best
    if score <= 0.0:
        return None
    for ds in np.linspace(-0.01, 0.01, 9):
        for dm in np.linspace(-1.5, 1.5, 7):
            s2, m2 = slope + ds, mid + dm
            offsets = s2 * (fixed - fixed_mid)
            if horizontal:
                coords = np.clip(np.round(m2 + offsets).astype(int), 0, limit_hi - 1)
                value = float(edge_max[coords, fixed].mean())
            else:
                coords = np.clip(np.round(m2 + offsets).astype(int), 0, limit_hi - 1)
                value = float(edge_max[fixed, coords].mean())
            if value > score:
                score, slope, mid = value, float(s2), float(m2)
    return score, slope, mid


def _homography_matrix(src, dst):
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.append(v)
    try:
        h = np.linalg.solve(np.array(rows, dtype=float), np.array(rhs, dtype=float))
    except np.linalg.LinAlgError:
        return None
    return np.append(h, 1.0).reshape(3, 3)


def _grid_alignment_score(H, gx_max, gy_max, height, width):
    def sample(edge, S, T, x_axis):
        X = H[0, 0] * S + H[0, 1] * T + H[0, 2]
        Y = H[1, 0] * S + H[1, 1] * T + H[1, 2]
        W = H[2, 0] * S + H[2, 1] * T + H[2, 2]
        xf = X / W
        yf = Y / W
        valid = (xf >= 0.0) & (xf <= width - 2.0) & (yf >= 0.0) & (yf <= height - 2.0)
        xi = np.clip(np.round(xf).astype(int), 0, width - 2)
        yi = np.clip(np.round(yf).astype(int), 0, height - 2)
        vals = edge[yi, xi] if x_axis else edge[yi, xi]
        return float(vals[valid].sum() / max(1, vals.size))

    ss = np.linspace(0.12, 9.88, 39)
    ts = np.arange(1.0, 20.0, 1.0)
    S, T = np.meshgrid(ss, ts)
    sh = sample(gy_max, S, T, False)
    tt = np.linspace(0.12, 19.88, 77)
    ss2 = np.arange(1.0, 10.0, 1.0)
    S, T = np.meshgrid(ss2, tt)
    sv = sample(gx_max, S, T, True)
    return sh + sv


def _fit_grid_homography(work, lattice):
    """Fit a projective 10x20 grid to the image by maximising edge support along all grid lines."""
    height, width, _ = work.shape
    step = abs(lattice.u[0])
    if step < 8.0:
        return None
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    planes = _planes(work)
    gx, gy = planes.dx[:, :-1], planes.dy[:-1]
    gx_pad = np.pad(gx, ((0, 0), (1, 1)), mode="edge")
    gx_max = np.maximum(np.maximum(gx_pad[:, :-2], gx_pad[:, 1:-1]), gx_pad[:, 2:])
    gy_pad = np.pad(gy, ((1, 1), (0, 0)), mode="edge")
    gy_max = np.maximum(np.maximum(gy_pad[:-2], gy_pad[1:-1]), gy_pad[2:])
    canon = [(0.0, 0.0), (10.0, 0.0), (10.0, 20.0), (0.0, 20.0)]
    corners = [np.array([ox, oy], float),
               np.array([ox + 10.0 * ux, oy + 10.0 * uy], float),
               np.array([ox + 10.0 * ux + 20.0 * vx, oy + 10.0 * uy + 20.0 * vy], float),
               np.array([ox + 20.0 * vx, oy + 20.0 * vy], float)]

    def make_H(cs):
        return _homography_matrix(canon, [tuple(c) for c in cs])

    def inside(cs):
        margin = 1.5 * step
        return all(-margin <= c[0] <= width - 1.0 + margin and -margin <= c[1] <= height - 1.0 + margin
                   for c in cs)

    H = make_H(corners)
    if H is None:
        return None
    start = _grid_alignment_score(H, gx_max, gy_max, height, width)
    best = start
    best_corners = [c.copy() for c in corners]
    for st in (0.45 * step, 0.22 * step, 0.11 * step, 0.055 * step):
        improved = True
        sweeps = 0
        while improved and sweeps < 5:
            improved = False
            sweeps += 1
            for ci in range(4):
                for axis in (0, 1):
                    for sign in (1, -1):
                        trial = [c.copy() for c in best_corners]
                        trial[ci][axis] += sign * st
                        if not inside(trial):
                            continue
                        Ht = make_H(trial)
                        if Ht is None:
                            continue
                        sc = _grid_alignment_score(Ht, gx_max, gy_max, height, width)
                        if sc > best + 1e-6:
                            best, best_corners = sc, trial
                            improved = True
            for axis in (0, 1):
                for sign in (1, -1):
                    trial = [c.copy() for c in best_corners]
                    for c in trial:
                        c[axis] += sign * st
                    Ht = make_H(trial) if inside(trial) else None
                    if Ht is not None:
                        sc = _grid_alignment_score(Ht, gx_max, gy_max, height, width)
                        if sc > best + 1e-6:
                            best, best_corners = sc, trial
                            improved = True
            cx = sum(c[0] for c in best_corners) / 4.0
            cy = sum(c[1] for c in best_corners) / 4.0
            for axis in (0, 1):
                for sign in (1, -1):
                    trial = [c.copy() for c in best_corners]
                    for c in trial:
                        if axis == 0:
                            c[0] = cx + (c[0] - cx) * (1.0 + sign * st / max(1.0, step))
                        else:
                            c[1] = cy + (c[1] - cy) * (1.0 + sign * st / max(1.0, step))
                    Ht = make_H(trial) if inside(trial) else None
                    if Ht is not None:
                        sc = _grid_alignment_score(Ht, gx_max, gy_max, height, width)
                        if sc > best + 1e-6:
                            best, best_corners = sc, trial
                            improved = True
    return make_H(best_corners), start, best, best_corners


def _sample_gradient(gx, gy, x, y):
    """Bilinear samples of both gradient planes at many points."""
    height, width = gx.shape
    x = np.clip(x, 0.0, width - 1.001)
    y = np.clip(y, 0.0, height - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    left, right = (1 - fx).astype(np.float32), fx.astype(np.float32)
    upper, lower = (1 - fy).astype(np.float32), fy.astype(np.float32)

    def bilinear(plane):
        return ((plane[y0, x0] * left + plane[y0, x0 + 1] * right) * upper
                + (plane[y0 + 1, x0] * left + plane[y0 + 1, x0 + 1] * right) * lower)

    return bilinear(gx), bilinear(gy)


def _fit_border_line(gx, gy, p0, p1, pitch):
    """Fit a straight border line near the approximate edge p0-p1 using gradient peaks."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    delta = p1 - p0
    length = float(np.linalg.norm(delta))
    if length < 4.0 * pitch:
        return None
    tangent = delta / length
    normal = np.array([-tangent[1], tangent[0]])
    span = 0.42 * pitch
    steps = np.linspace(-span, span, 25)
    points = []
    bases = p0 + np.linspace(0.10, 0.90, 41)[:, None] * delta
    vx, vy = _sample_gradient(gx, gy, bases[:, :1] + steps * normal[0], bases[:, 1:] + steps * normal[1])
    for base, vals in zip(bases, np.abs(vx * normal[0] + vy * normal[1])):
        k = int(np.argmax(vals))
        if vals[k] < 8.0:
            continue
        # Parabolic sub-pixel refinement around the maximum.
        off = steps[k]
        if 0 < k < len(steps) - 1:
            denom = vals[k - 1] - 2.0 * vals[k] + vals[k + 1]
            if abs(denom) > 1e-6:
                off += 0.5 * (vals[k - 1] - vals[k + 1]) / denom * (steps[1] - steps[0])
        points.append(base + off * normal)
    if len(points) < 12:
        return None
    pts = np.asarray(points, float)
    for _ in range(3):
        center = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
        line_normal = vt[-1]
        distances = np.abs((pts - center) @ line_normal)
        keep = distances <= max(1.0, 2.5 * float(np.median(distances)))
        if keep.sum() < 8:
            break
        pts = pts[keep]
    center = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    direction = vt[0]
    line_normal = np.array([-direction[1], direction[0]])
    return line_normal, float(line_normal @ center)


def _intersect_lines(line_a, line_b):
    na, ca = line_a
    nb, cb = line_b
    mat = np.array([na, nb], float)
    if abs(float(np.linalg.det(mat))) < 1e-6:
        return None
    return np.linalg.solve(mat, np.array([ca, cb], float))


def _detect_quad_corners(work, lattice):
    """Detect the playfield border quad from the four outer edge lines."""
    height, width, _ = work.shape
    pitch = float(abs(lattice.u[0]))
    if pitch < 8.0:
        return None
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    bl = np.array([ox, oy], float)
    br = np.array([ox + 10.0 * ux, oy + 10.0 * uy], float)
    tr = np.array([ox + 10.0 * ux + 20.0 * vx, oy + 10.0 * uy + 20.0 * vy], float)
    tl = np.array([ox + 20.0 * vx, oy + 20.0 * vy], float)
    gy, gx = np.gradient(_planes(work).lum)
    bottom = _fit_border_line(gx, gy, bl, br, pitch)
    right = _fit_border_line(gx, gy, br, tr, pitch)
    top = _fit_border_line(gx, gy, tr, tl, pitch)
    left = _fit_border_line(gx, gy, tl, bl, pitch)
    if any(line is None for line in (bottom, right, top, left)):
        return None
    corners = []
    for a, b in ((left, bottom), (bottom, right), (right, top), (top, left)):
        point = _intersect_lines(a, b)
        if point is None:
            return None
        corners.append(point)
    margin = 1.5 * pitch
    if any(not (-margin <= c[0] <= width - 1.0 + margin
                and -margin <= c[1] <= height - 1.0 + margin) for c in corners):
        return None
    return corners


def _rectify_perspective(work, lattice):
    """Rectify a keystoned playfield by fitting a projective 10x20 grid and warping it axis-aligned."""
    height, width, _ = work.shape
    step = abs(lattice.u[0])
    corners = _detect_quad_corners(work, lattice)
    if corners is None:
        return None
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    approx = [np.array([ox, oy], float),
              np.array([ox + 10.0 * ux, oy + 10.0 * uy], float),
              np.array([ox + 10.0 * ux + 20.0 * vx, oy + 10.0 * uy + 20.0 * vy], float),
              np.array([ox + 20.0 * vx, oy + 20.0 * vy], float)]
    canon = [(0.0, 0.0), (10.0, 0.0), (10.0, 20.0), (0.0, 20.0)]
    top_vec = corners[2] - corners[3]
    bottom_vec = corners[1] - corners[0]
    left_vec = corners[3] - corners[0]
    right_vec = corners[2] - corners[1]
    top_len = float(np.linalg.norm(top_vec))
    bottom_len = float(np.linalg.norm(bottom_vec))
    left_len = float(np.linalg.norm(left_vec))
    right_len = float(np.linalg.norm(right_vec))
    if min(top_len, bottom_len, left_len, right_len) < 1.0:
        return None
    length_diff = max(abs(top_len - bottom_len) / min(top_len, bottom_len),
                      abs(left_len - right_len) / min(left_len, right_len))
    def angle_between(a, b):
        cosine = float(np.dot(a, b)) / max(1e-6, float(np.linalg.norm(a) * np.linalg.norm(b)))
        return abs(math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0)))))
    angle_diff = max(angle_between(top_vec, bottom_vec), angle_between(left_vec, right_vec))
    if length_diff < 0.02 and angle_diff < 0.5:
        return None
    H_canon_work = _homography_matrix(canon, [tuple(c) for c in corners])
    if H_canon_work is None:
        return None
    H_approx = _homography_matrix(canon, [tuple(c) for c in approx])
    if H_approx is None:
        return None
    slope_y, slope_x = (np.abs(slope) for slope in np.gradient(_planes(work).lum))
    start_score = _grid_alignment_score(H_approx, slope_x, slope_y, height, width)
    best_score = _grid_alignment_score(H_canon_work, slope_x, slope_y, height, width)
    if start_score <= 0.0 or best_score / start_score < 1.55:
        return None
    bl, br, tr, tl = corners
    bottom_w = float(np.linalg.norm(br - bl))
    top_w = float(np.linalg.norm(tr - tl))
    left_h = float(np.linalg.norm(tl - bl))
    right_h = float(np.linalg.norm(tr - br))
    if min(bottom_w, top_w) < 7.0 * step or min(left_h, right_h) < 14.0 * step:
        return None
    aspect = ((bottom_w + top_w) * 0.5) / max(1.0, (left_h + right_h) * 0.5) * 2.0
    if not (0.72 <= aspect <= 1.28):
        return None
    cx = 0.25 * float(bl[0] + br[0] + tr[0] + tl[0])
    cy = 0.25 * float(bl[1] + br[1] + tr[1] + tl[1])
    target_w = 0.5 * (bottom_w + top_w)
    target_h = 0.5 * (left_h + right_h)
    # Target corners in rectified image space, same BL, BR, TR, TL order.
    target = [(cx - target_w / 2.0, cy + target_h / 2.0),
              (cx + target_w / 2.0, cy + target_h / 2.0),
              (cx + target_w / 2.0, cy - target_h / 2.0),
              (cx - target_w / 2.0, cy - target_h / 2.0)]
    canon = [(0.0, 0.0), (10.0, 0.0), (10.0, 20.0), (0.0, 20.0)]
    target_to_canon = _homography_matrix(target, canon)
    if target_to_canon is None:
        return None
    rect_to_work = H_canon_work @ target_to_canon
    rect_to_work = rect_to_work / rect_to_work[2, 2]
    coeffs = (rect_to_work[0, 0], rect_to_work[0, 1], rect_to_work[0, 2],
              rect_to_work[1, 0], rect_to_work[1, 1], rect_to_work[1, 2],
              rect_to_work[2, 0], rect_to_work[2, 1])
    border = tuple(int(v) for v in np.clip(_fill_color(work), 0, 255))
    warped = np.asarray(Image.fromarray(np.clip(work, 0, 255).astype(np.uint8), mode="RGB").transform(
        (width, height), Image.PERSPECTIVE, coeffs, resample=Image.BICUBIC,
        fillcolor=border)).astype(np.float32)
    rect_lattice = Lattice((cx - target_w / 2.0, cy + target_h / 2.0),
                           (target_w / 10.0, 0.0), (0.0, -target_h / 20.0))
    return warped, rect_lattice, rect_to_work, (bottom_w, top_w, left_h, right_h, aspect,
                                                float(best_score / start_score))


def _map_lattice_homography(lattice, matrix):
    def point(x, y):
        p = matrix @ np.array([x, y, 1.0])
        if abs(p[2]) < 1e-9:
            return (0.0, 0.0)
        return (float(p[0] / p[2]), float(p[1] / p[2]))
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    origin = point(ox, oy)
    br = point(ox + 10.0 * ux, oy + 10.0 * uy)
    tl = point(ox + 20.0 * vx, oy + 20.0 * vy)
    return Lattice(origin,
                   ((br[0] - origin[0]) / 10.0, (br[1] - origin[1]) / 10.0),
                   ((tl[0] - origin[0]) / 20.0, (tl[1] - origin[1]) / 20.0))


def _cell_box(lattice, column, row):
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    cx = ox + (column + 0.5) * ux
    cy = oy + (row + 0.5) * vy
    px = abs(ux) * 0.40
    py = abs(vy) * 0.40
    return cx - px, cy - py, cx + px, cy + py


def _field_color(array, lattice):
    """The colour of an empty playfield that is not close to black, or None.

    The cell rules measure brightness from black, which is how most games draw an empty cell.  A
    grey, pastel or white field, or a translucent one over a bright scene, breaks every one of
    them.  Such a field shows itself: almost no cell is near black, and one flat colour fills most
    of the upper playfield.
    """
    height, width, _ = array.shape
    middles, rows, noise = [], [], []
    reach = 0.30 * abs(lattice.u[0])
    for row in range(ROWS):
        for column in range(COLUMNS):
            x = lattice.origin[0] + (column + 0.5) * lattice.u[0]
            y = lattice.origin[1] + (row + 0.5) * lattice.v[1]
            patch = array[int(max(0, y - reach)):int(max(0, y + reach)) + 1,
                          int(max(0, x - reach)):int(max(0, x + reach)) + 1].reshape(-1, 3)
            if len(patch):
                middles.append(np.median(patch, axis=0))
                noise.append(float(patch.mean(1).std()))
                rows.append(row)
    if len(middles) < 0.8 * ROWS * COLUMNS:
        return None
    middles, rows = np.stack(middles), np.asarray(rows)
    if float((middles.mean(1) <= FIELD_BLACK).mean()) > FIELD_BLACK_SHARE:
        return None
    near = np.linalg.norm(middles[:, None] - middles[None], axis=2) <= FIELD_SPREAD
    member = near[int(near.sum(1).argmax())]
    upper = rows >= ROWS - 8
    color = np.median(middles[member], axis=0)
    if (float(color.mean()) < FIELD_MIN_LEVEL or float(member.mean()) < FIELD_SHARE
            or float(member[upper].mean()) < FIELD_UPPER_SHARE):
        return None
    return color.astype(np.float32), float(np.median(np.asarray(noise)[member]))


def _clear_field(array, lattice):
    """Paint the empty-field colour black, so the cell rules see the field they were written for.

    Returns the painted array and the colour that was painted over, or the array itself and None.
    """
    found = _field_color(array, lattice)
    if found is None:
        return array, None
    color, noise = found
    distance = np.sqrt(((array - color) ** 2).sum(2))
    start = FIELD_KEY + 2.0 * noise
    keep = np.clip((distance - start) / FIELD_KEY_RAMP, 0.0, 1.0)
    # Some games shade the spawn rows of the field.  There, an image row whose middle tone is a
    # lighter or darker version of the field colour is that shade, and is field as well.
    left = int(max(0, round(lattice.origin[0])))
    right = int(min(array.shape[1], round(lattice.origin[0] + COLUMNS * lattice.u[0])))
    top = int(max(0, round(lattice.origin[1] + ROWS * lattice.v[1])))
    bottom = int(max(0, round(lattice.origin[1] + (ROWS - 4) * lattice.v[1])))
    if right - left >= COLUMNS and bottom > top:
        band = array[top:bottom, left:right]
        tone = np.median(band, axis=1)
        gain = tone.dot(color) / float(color.dot(color))
        shade = ((gain >= 0.6) & (gain <= 1.4)
                 & (np.linalg.norm(tone - gain[:, None] * color, axis=1) <= FIELD_KEY))
        shaded = np.sqrt(((band - tone[:, None]) ** 2).sum(2))
        shaded = np.where(shade[:, None], np.clip((shaded - start) / FIELD_KEY_RAMP, 0.0, 1.0), 1.0)
        keep[top:bottom, left:right] = np.minimum(keep[top:bottom, left:right], shaded)
    return (array * keep[..., None]).astype(np.float32), color


def _is_drawn_square(lit):
    """Whether the lit shape round the middle of a cell is a filled rectangle, unlike a letter."""
    rows, columns = lit.shape
    middle_y, middle_x = rows // 2, columns // 2
    if not lit[middle_y, middle_x]:
        return False

    def span(line, start):
        dark = np.flatnonzero(~line)
        before, after = dark[dark < start], dark[dark > start]
        return (int(before[-1]) + 1 if len(before) else 0,
                int(after[0]) if len(after) else len(line))

    top, bottom = span(lit[:, middle_x], middle_y)
    left, right = span(lit[middle_y], middle_x)
    return float(lit[top:bottom, left:right].mean()) >= INSET_SQUARE


def _centred_quarters(lum, x0, y0, x1, y1):
    """Fill of the fullest and emptiest quarter once the box is moved over the lit face in it."""
    most, least = 1.0, 0.0
    reach = max(1, int(round(0.09 * (x1 - x0))))
    half_y, half_x = (y1 - y0) // 2, (x1 - x0) // 2
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if y0 + dy < 0 or x0 + dx < 0 or y1 + dy > lum.shape[0] or x1 + dx > lum.shape[1]:
                continue
            lit = lum[y0 + dy:y1 + dy, x0 + dx:x1 + dx] > 18.0
            shares = [float(part.mean()) for part in (
                lit[:half_y, :half_x], lit[:half_y, half_x:],
                lit[half_y:, :half_x], lit[half_y:, half_x:])]
            if max(shares) - min(shares) < most - least:
                most, least = max(shares), min(shares)
    return most, least


def _features(array, lattice, column, row, valid_mask=None):
    height, width, _ = array.shape
    x0, y0, x1, y1 = _cell_box(lattice, column, row)
    ix0, ix1 = int(round(x0)), int(round(x1))
    iy0, iy1 = int(round(y0)), int(round(y1))
    cx0, cx1 = max(0, ix0), min(width, ix1 + 1)
    cy0, cy1 = max(0, iy0), min(height, iy1 + 1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    valid = None
    if valid_mask is not None:
        valid = valid_mask[cy0:cy1, cx0:cx1]
    planes = _planes(array)

    def pixels(plane):
        patch = plane[cy0:cy1, cx0:cx1].reshape(-1)
        return patch if valid is None else patch[valid.reshape(-1)]

    def share(condition):
        return float(np.count_nonzero(condition) / condition.size)

    lum = pixels(planes.lum)
    if len(lum) < 0.05 * max(1, (ix1 - ix0 + 1) * (iy1 - iy0 + 1)):
        return None
    mx, mn, sat = pixels(planes.mx), pixels(planes.mn), pixels(planes.sat)
    colored = share((sat > COLOR_SAT) & (mx > COLOR_VALUE))
    neutral = share((sat < 0.20) & (lum > 18.0) & (lum < 170.0))
    grayish = share(((mx - mn) <= 12.0) & (lum > 18.0))
    fill = share(lum > 18.0)
    strong = share(lum > 60.0)
    # Fill of the emptiest quarter: a drawn block, inset or not, fills all four alike, while
    # a large glyph crossing the cell leaves some quarter mostly bare.
    quarter_fill = fill
    if valid is None and cy1 - cy0 >= 8 and cx1 - cx0 >= 8:
        lit = lum.reshape(cy1 - cy0, cx1 - cx0) > 18.0
        half_y, half_x = (cy1 - cy0) // 2, (cx1 - cx0) // 2
        quarter_fill = float(min(share(part) for part in (
            lit[:half_y, :half_x], lit[:half_y, half_x:], lit[half_y:, :half_x], lit[half_y:, half_x:])))
    # A block drawn inset - a solid face inside a dark or empty margin - has a completely lit
    # middle and four equally lit quarters.  Text, streaks and outlines fail one or the other.
    inset = False
    if valid is None and cy1 - cy0 >= 12 and cx1 - cx0 >= 12 and 0.40 <= fill <= SOLID_FILL:
        most = max(share(part) for part in (
            lit[:half_y, :half_x], lit[:half_y, half_x:], lit[half_y:, :half_x], lit[half_y:, half_x:]))
        if most > INSET_FULL_QUARTER or most - quarter_fill > INSET_IMBALANCE:
            # A lattice a pixel or two off cuts one margin away.  Look at the middle of the face.
            most, least = _centred_quarters(planes.lum, cx0, cy0, cx1, cy1)
        else:
            least = quarter_fill
        rows, columns = cy1 - cy0, cx1 - cx0
        core = planes.lum[cy0 + int(0.28 * rows):cy1 - int(0.28 * rows),
                          cx0 + int(0.28 * columns):cx1 - int(0.28 * columns)]
        inset = (least >= 0.35 and most <= INSET_FULL_QUARTER
                 and most - least <= INSET_IMBALANCE
                 and share(core > INSET_CORE_LEVEL) >= INSET_CORE_FILL and _is_drawn_square(lit))
    # A real block fills the cell from its top edge down.  A UI banner lying across a cell can
    # leave the top strip empty even when its lower part has block-like brightness.
    top_rows = min(cy1 - cy0, max(1, (cy1 - cy0) // 4))
    top_region = planes.lum[cy0:cy0 + top_rows, cx0:cx1]
    if valid is not None and valid[:top_rows].any():
        top_region = top_region[valid[:top_rows]]
    top_fill = share(top_region > 18.0) if top_region.size else 0.0
    my0 = max(0, cy0 + int(0.30 * (cy1 - cy0)))
    my1 = min(cy1, max(cy0 + 1, cy1 - int(0.30 * (cy1 - cy0))))
    mx0 = max(0, cx0 + int(0.30 * (cx1 - cx0)))
    mx1 = min(cx1, max(cx0 + 1, cx1 - int(0.30 * (cx1 - cx0))))
    middle = array[my0:my1, mx0:mx1]
    if valid is not None:
        mid_valid = valid[my0 - cy0:my1 - cy0, mx0 - cx0:mx1 - cx0]
        middle = middle[mid_valid] if mid_valid.any() else array[cy0:cy1, cx0:cx1][valid]
    else:
        middle = middle.reshape(-1, 3)
    if middle.size == 0:
        center = 0.0
        center_std = 0.0
        color = np.zeros(3, dtype=np.float32)
    else:
        flat = middle
        center = float(flat.mean())
        center_std = float(flat.mean(1).std())
        peak = np.maximum(np.maximum(flat[:, 0], flat[:, 1]), flat[:, 2])
        low = np.minimum(np.minimum(flat[:, 0], flat[:, 1]), flat[:, 2])
        strong_px = flat[(peak > 70) & ((peak - low) / np.maximum(peak, 1.0) > 0.25)]
        color = strong_px.mean(0) if len(strong_px) else flat.mean(0)
    # Thin bright outline near the cell border (for clients that draw the ghost as an outline).
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    cx = ox + (column + 0.5) * ux
    cy = oy + (row + 0.5) * vy
    px, py = abs(ux), abs(vy)
    rx0 = int(max(0, np.floor(cx - 0.48 * px)))
    rx1 = int(min(width - 1, np.ceil(cx + 0.48 * px)))
    ry0 = int(max(0, np.floor(cy - 0.48 * py)))
    ry1 = int(min(height - 1, np.ceil(cy + 0.48 * py)))
    edge_bright = 0.0
    if rx1 >= rx0 and ry1 >= ry0:
        band = ((np.abs(np.arange(rx0, rx1 + 1) - cx) > 0.42 * px)
                | (np.abs(np.arange(ry0, ry1 + 1) - cy) > 0.42 * py)[:, None])
        ring = planes.mx[ry0:ry1 + 1, rx0:rx1 + 1][band]
        if ring.size:
            edge_bright = share(ring > 170.0)
    return {
        "colored": colored, "neutral": neutral, "grayish": grayish, "fill": fill, "strong": strong,
        "center": center, "center_std": center_std, "edge_bright": edge_bright,
        "top_fill": top_fill, "quarter_fill": quarter_fill, "inset": float(inset), "color": color, "visible": True,
    }


def _is_pale_background(features):
    """A bright cream/white board background cell, not a mino or a bright ghost."""
    color = features.get("color")
    if color is None or len(color) == 0:
        return False
    peak = max(float(np.max(color)), 1.0)
    return (peak > 150.0 and features["center"] > 180.0 and features["fill"] > 0.95
            and features["strong"] > 0.80 and features.get("colored", 0.0) < 0.50
            and (features.get("edge_bright", 0.0) >= 0.45
                 or features.get("center_std", 0.0) >= 15.0)
            and float(np.ptp(color)) < 0.20 * peak)


def _is_colored(features, soft=False):
    # A lit face with a dark margin all round is a drawn block, white ones included; the two pale
    # rules below are about cells that are lit from edge to edge.
    if (features.get("inset", 0.0) and features["center"] > ACTIVE_BRIGHT_CENTRE
            and features.get("neutral", 0.0) < 0.50):
        return True
    # A pale translucent ghost cell can have enough tinted pixels to pass the solid-colour
    # fraction on a bright panel; the bright-ghost gate distinguishes it from a solid mino.
    if _is_pale_background(features):
        return False
    if _is_bright_ghost(features):
        return False
    # A block with a thin gap to its neighbours: saturated, bright and even up to that gap.
    if (0.90 <= features["fill"] <= SOLID_FILL and features["colored"] >= 0.78
            and features.get("strong", 0.0) >= 0.78 and features["center"] > 110.0
            and features.get("center_std", 0.0) < 25.0
            and features.get("quarter_fill", 0.0) >= 0.80):
        return True
    # A dim, flat, low-chroma cell is a translucent ghost or dark panel tint, not a solid mino.
    color = features.get("color")
    if (color is not None and len(color) and features["center"] < 60.0
            and features.get("center_std", 0.0) < 8.0 and float(np.max(color)) > 1.0
            and float(np.ptp(color)) < 0.35 * float(np.max(color))):
        return False
    # A muted cell that is mostly neutral/grey pixels with no bright edge is a background or
    # ghost-shadow blend, not a solid coloured mino.
    if (features["center"] < 160.0 and features["colored"] < 0.70
            and features.get("edge_bright", 0.0) < 0.15
            and features.get("neutral", 0.0) + features.get("grayish", 0.0) > 0.45):
        return False
    # A diagonal particle streak or other saturated overlay crosses a cell without filling it
    # solidly: it keeps strong border brightening and low brightness, unlike a drawn mino.
    if (features["colored"] < 0.70 and features["edge_bright"] > 0.20
            and features["center"] < 110.0 and features.get("grayish", 0.0) > 0.25):
        return False
    # A solid mino fills the cell with saturated colour.  Score popups leave dark gaps, so
    # their glyphs (even saturated ones) have a lower fill fraction and stay empty.  A
    # saturated score glyph drawn over a neutral grey garbage cell leaves most of the cell
    # neutral, so it does not turn that cell into a coloured mino.  A real mino partly covered
    # by a bright score glyph or a bevel still keeps a saturated majority and a bright centre.
    soft_fill = (soft and features["fill"] > 0.82 and features["colored"] > 0.78
                 and features.get("strong", 0.0) > 0.78)
    overlay_solid = (features["fill"] > 0.78 and features["colored"] > 0.60
                     and features.get("strong", 0.0) > 0.70 and features["center"] > 110.0
                     and features["edge_bright"] > 0.45)
    # A frosted/pale mino skin (for example a washed-out cream face) fills the cell solidly
    # with a bright centre but has a lower chroma fraction than a saturated mino.
    pale_solid = (features["fill"] > 0.88 and 0.30 < features["colored"] <= 0.70
                  and features.get("strong", 0.0) > 0.70 and features["center"] > 110.0
                  and features.get("neutral", 0.0) < 0.30
                  and features.get("grayish", 0.0) < 0.30
                  and features.get("edge_bright", 0.0) < 0.45)
    if ((features["fill"] <= SOLID_FILL and not soft_fill and not overlay_solid and not pale_solid)
            or features["colored"] <= SOLID_COLOR):
        return False
    if features.get("neutral", 0.0) > NEUTRAL_GARBAGE and features["colored"] < 0.75:
        return False
    return True


def _is_garbage(features):
    # A full dark neutral/slate fill with a flat interior is a garbage block (for example a
    # winter-theme garbage fill); empty dark panel/checkerboard background has a higher
    # neutral fraction or a lower top fill and is removed by the background-clearing rule,
    # while saturated dark scenery is not neutral.
    if (18.0 < features["center"] <= 48.0 and features["fill"] > 0.80
            and features["center_std"] < 20.0 and features.get("strong", 0.0) < 0.10
            and features.get("colored", 0.0) < 0.60 and features.get("neutral", 0.0) < 0.30
            and features.get("top_fill", 1.0) > 0.85):
        return True
    if features["center"] <= GARBAGE_CENTRE:
        return False
    colored_glyph = (features.get("neutral", 0.0) > NEUTRAL_GARBAGE
                     and features["colored"] < 0.75)
    if features["colored"] > 0.15 and not colored_glyph:
        return False
    # A bright, unsaturated panel background is not garbage: garbage has neutral grey
    # fill (or a dim glyph-covered fill), never a bright background with no neutral pixels.
    if features.get("neutral", 0.0) < 0.50 and features["center"] > 150.0:
        # A bright neutral-gray garbage fill has no warm/cream tint; a bright panel background does.
        if features.get("grayish", 0.0) < 0.80 or features["colored"] > 0.05:
            return False
    if features["fill"] > GARBAGE_FILL:
        if features["strong"] > 0.50:
            return True
        if features.get("grayish", 0.0) > 0.80 and features["center_std"] < 12.0:
            return True
        # A dim cell fully covered by a saturated score/popup mark over a neutral fill keeps
        # both a coloured and a neutral fraction and has no bright centre; it is still occupied.
        return (features.get("colored", 0.0) >= 0.45 and features.get("neutral", 0.0) >= 0.20
                and features["center"] < 100.0 and features["center_std"] < 18.0)
    # A near-full neutral grey fill with a bright ornament near its border is still garbage
    # when the grey fill dominates and the cell texture stays moderate.
    if (features["fill"] > 0.88 and features.get("grayish", 0.0) > 0.80
            and features.get("neutral", 0.0) > 0.55 and features["center_std"] < 30.0
            and features.get("strong", 0.0) > 0.30):
        return True
    # A snow-capped neutral grey garbage cell keeps the same full grey fill and strong grey
    # response, while the bright cap raises the interior variance and edge brightness.
    if (features["fill"] > 0.88 and features.get("grayish", 0.0) > 0.85
            and features.get("neutral", 0.0) > 0.55 and features["strong"] > 0.55
            and features["center"] > 110.0):
        return True
    # A hollow gray UI glyph (for example a thin combo digit outline drawn over empty
    # cells) fills about half the cell with high variance but stays flat (low strong
    # texture); textured garbage at the same fill has a strong noisy edge response.
    if (features.get("neutral", 0.0) >= 0.30 and features.get("grayish", 0.0) >= 0.30
            and features["fill"] < 0.75 and features["center_std"] > 25.0
            and features.get("strong", 0.0) < 0.45):
        return False
    # A flat gray stroke of a large background glyph (for example a sprint timer drawn behind
    # the stack) reaches garbage brightness but covers the cell unevenly.
    if (features["fill"] < 0.90 and features["center_std"] < 6.0
            and features.get("quarter_fill", features["fill"]) < features["fill"] - 0.12):
        return False
    return (features["strong"] > GARBAGE_STRONG
            and features["fill"] > GARBAGE_STRONG_FILL
            and (features.get("top_fill", 1.0) > 0.25 or features["center"] > 95.0)
            and features["edge_bright"] < 0.25
            and features["center"] < 150.0)


def _is_partial_colored(features):
    """A coloured cell partly covered by a popup or overlay, not a solid mino."""
    return (features["colored"] > 0.35 and features["fill"] > 0.40
            and features["center"] > 40.0)


def _is_dim_colored(features):
    """A saturated mino cell darkened by a translucent header bar above the playfield."""
    color = features["color"]
    if len(color) == 0:
        return False
    peak = float(np.max(color))
    if peak <= 1.0:
        return False
    spread = float(np.ptp(color)) / peak
    return (features["fill"] > 0.80 and 18.0 < features["center"] < 60.0
            and features["center_std"] < 10.0
            and features.get("neutral", 0.0) < 0.30
            and features.get("grayish", 0.0) < 0.35
            and spread > 0.30 and peak >= 30.0 and float(np.ptp(color)) >= 18.0)


def _is_dim_colour_ghost(features, reference=None):
    """A flat saturated full-cell fill at half the active piece's brightness (dim ghost style)."""
    color = features.get("color") if features is not None else None
    if color is None or len(color) == 0:
        return False
    peak = float(np.max(color))
    if peak <= 1.0:
        return False
    spread = float(np.ptp(color)) / peak
    if not (features["fill"] > 0.90 and features["center_std"] < 10.0
            and features.get("colored", 0.0) > 0.85
            and features.get("neutral", 0.0) < 0.15
            and features.get("grayish", 0.0) < 0.20
            and 30.0 < features["center"] < DIM_GHOST_CENTRE_MAX
            and peak >= 40.0 and spread > 0.45):
        return False
    if reference is None:
        return True
    ref_color = np.asarray(reference.get("color", []), dtype=np.float32)
    if ref_color.size != 3:
        return False
    color_array = np.asarray(color, dtype=np.float32)
    norm = float(np.linalg.norm(color_array) * np.linalg.norm(ref_color))
    if norm <= 0.0:
        return False
    if float(np.dot(color_array, ref_color)) / norm < 0.97:
        return False
    ref_center = max(float(reference.get("center", 0.0)), 1.0)
    # A dim ghost blends to about half the active piece's brightness; a darker locked mino
    # in the same hue family (for example a dark purple stack cell) is well below that.
    return 0.44 * ref_center <= features["center"] <= 0.80 * ref_center


def _is_translucent_ghost(features, background):
    """A translucent ghost cell at the landing, brighter than the board background.

    A neutral gray ghost passes on its neutral pixel share; a bluish or tinted ghost blended
    with a dark panel has a low chroma spread instead.
    """
    if background is None:
        return False
    if not (features["fill"] > 0.90 and features["center_std"] < 25.0
            and background + 5.0 < features["center"] < min(background + 55.0, 100.0)
            and features["center"] >= 40.0):
        return False
    color = features.get("color")
    spread = 0.0
    if color is not None and len(color):
        peak = float(np.max(color))
        if peak > 1.0:
            spread = float(np.ptp(color)) / peak
    if features.get("neutral", 0.0) > 0.60 and features["colored"] < 0.30:
        return True
    return features["colored"] < 0.50 and spread < 0.35


def _is_bright_ghost(features):
    """A translucent coloured ghost drawn on a bright panel background."""
    return (150.0 < features["center"] < 235.0
            and features["fill"] > 0.90
            and features["strong"] > 0.80
            and features.get("neutral", 0.0) < 0.15
            and 0.005 < features["colored"] < 0.45
            and features["edge_bright"] > 0.50
            and features["center_std"] < 18.0)


def _is_ghost(features):
    if _is_bright_ghost(features):
        return True
    # A uniform dark full-cell fill with no outline or tint is an empty dark background/rock
    # texture, not a drawn ghost outline.
    if (features["fill"] > 0.98 and features["strong"] < 0.05
            and features.get("colored", 0.0) < 0.05 and features["center_std"] < 1.0):
        return False
    if features["center"] > GHOST_CENTRE:
        return False
    if features["strong"] > GHOST_STRONG:
        return True
    if features["fill"] > 0.30 and features["center_std"] < 10.0:
        return True
    # Coloured outline ghost style: a dim saturated fill or ring with a dark middle.  Faint
    # coloured UI text crossing a cell has an almost black middle or bright glyph pixels; it is
    # not a ghost cell.
    color_max = float(np.max(features["color"])) if len(features["color"]) else 0.0
    return (features["colored"] > 0.08 and features["fill"] > 0.10
            and features["center_std"] < 10.0 and features["center"] > 3.0
            and color_max < 60.0)


def _classify(features, soft=False, cleared=False):
    if features is None:
        return "out"
    if cleared and (
            (features.get("inset", 0.0) and features["center"] > INSET_CORE_LEVEL)
            or (features["fill"] >= 0.90 and features.get("strong", 0.0) >= 0.90
                and features.get("quarter_fill", 0.0) >= 0.80
                and features.get("neutral", 0.0) < 0.50)):
        # Once the field itself has been painted black, whatever still fills a cell is a block,
        # however pale it is.  Grey blocks keep the garbage rule below.
        return "colored"
    if _is_colored(features, soft=soft):
        return "colored"
    if _is_garbage(features):
        return "garbage"
    if _is_ghost(features):
        return "ghost"
    return "empty"


def _components(cells):
    cells = set(cells)
    seen = set()
    result = []
    for start in list(cells):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        group = []
        while stack:
            c, r = stack.pop()
            group.append((c, r))
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                other = (c + dc, r + dr)
                if other in cells and other not in seen:
                    seen.add(other)
                    stack.append(other)
        result.append(set(group))
    return result


def _color_components(colored_cells, colors):
    """Group coloured cells into touching monochrome groups (colour distance < 48)."""
    cells = set(colored_cells)
    seen = set()
    result = []
    for start in list(cells):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        group = []
        while stack:
            cell = stack.pop()
            group.append(cell)
            c, r = cell
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                other = (c + dc, r + dr)
                if other in cells and other not in seen:
                    delta = colors[cell] - colors[other]
                    if float(np.dot(delta, delta)) ** 0.5 < 48.0:
                        seen.add(other)
                        stack.append(other)
        result.append(set(group))
    return result


def piece_from_cells(cells):
    cells = set((int(c), int(r)) for c, r in cells)
    if len(cells) != 4:
        return None
    target = normalize(cells)
    for piece in SHAPES:
        for rotation in range(4):
            if rotated_shape(piece, rotation) == target:
                return piece
    return None


def _drop_background_glyphs(array, lattice, kinds, seen=frozenset()):
    """Clear garbage cells that are strokes of a large neutral glyph drawn behind the stack.

    A timer or counter on the playfield background can be as bright as a garbage block, but a
    block sits on the cell grid and a glyph does not: its bounding box misses the grid lines.
    """
    garbage = [cell for cell, kind in kinds.items()
               if kind == "garbage" and 0 <= cell[1] < ROWS and cell not in seen]
    if not garbage:
        return
    height, width, _ = array.shape
    pitch_x, pitch_y = abs(lattice.u[0]), abs(lattice.v[1])
    left, floor = lattice.origin
    x0, x1 = max(0, int(round(left))), min(width, int(round(left + COLUMNS * pitch_x)))
    y0, y1 = max(0, int(round(floor - ROWS * pitch_y))), min(height, int(round(floor)))
    if x1 - x0 < COLUMNS or y1 - y0 < ROWS:
        return
    planes = _planes(array)
    lum, mx, mn = (plane[y0:y1, x0:x1] for plane in (planes.lum, planes.mx, planes.mn))
    neutral = (mx - mn <= 0.20 * np.maximum(mx, 1.0)) & (lum > 25.0)

    def grid_error(value, pitch):
        return abs(value / pitch - round(value / pitch))

    glyphs = []
    marks = []
    fitted = []
    # Visible grid lines join a glyph to the whole grid, so brighter strokes are also traced alone.
    boxes = _run_components(neutral) + _run_components(neutral & (lum > 50.0))
    for bx0, by0, bx1, by1 in boxes:
        if (0.3 * pitch_y < by1 - by0 < 0.9 * pitch_y
                and 0.3 * pitch_x < bx1 - bx0 < 0.9 * pitch_x):
            marks.append((bx0 + x0, by0 + y0, bx1 + x0, by1 + y0))
        if by1 - by0 < 1.3 * pitch_y or by1 - by0 > 6.0 * pitch_y or bx1 - bx0 > 6.0 * pitch_x:
            continue
        sides = [bx0 + x0 - left, bx1 + x0 - left]
        rows = [floor - (by0 + y0), floor - (by1 + y0)]
        errors = [grid_error(value, pitch_x) for value in sides]
        errors += [grid_error(value, pitch_y) for value in rows]
        # Blocks with a small inset miss every line slightly but still span whole cells.
        extent = max(grid_error(bx1 - bx0, pitch_x), grid_error(by1 - by0, pitch_y))
        if (sum(error > 0.14 for error in errors) >= 2
                or (sum(error > 0.08 for error in errors) >= 3 and extent > 0.30)):
            glyphs.append((bx0 + x0, by0 + y0, bx1 + x0, by1 + y0))
        else:
            fitted.append((bx0 + x0, by0 + y0, bx1 + x0, by1 + y0))
    # A digit can happen to fit the grid; its neighbours on the same line of text do not.
    glyphs += [box for box in fitted
               if any(abs(box[1] - glyph[1]) <= 0.08 * pitch_y
                      and abs(box[3] - glyph[3]) <= 0.08 * pitch_y
                      and max(box[0] - glyph[2], glyph[0] - box[2]) < 1.5 * pitch_x
                      for glyph in glyphs)]
    # The dots of a colon belong to the digits they stand between.
    glyphs += [mark for mark in marks
               if any(mark[1] > glyph[1] and mark[3] < glyph[3]
                      and max(mark[0] - glyph[2], glyph[0] - mark[2]) < 1.5 * pitch_x
                      for glyph in glyphs)]
    for column, row in garbage:
        cx0, cy0, cx1, cy1 = _cell_box(lattice, column, row)
        behind = [(gx0, gy0, gx1, gy1) for gx0, gy0, gx1, gy1 in glyphs
                  if min(cx1, gx1) - max(cx0, gx0) > 0 and min(cy1, gy1) - max(cy0, gy0) > 0]
        if behind:
            # Keep a cell whose own box is filled edge to edge: a block drawn over the glyph.
            px0, py0 = max(0, int(round(cx0)) - x0), max(0, int(round(cy0)) - y0)
            patch = neutral[py0:max(0, int(round(cy1)) - y0), px0:max(0, int(round(cx1)) - x0)]
            if not patch.size:
                continue
            filled = float(patch.mean())
            if (0.93 <= filled < 0.985
                    and kinds.get((column, row - 1)) not in ("colored", "garbage", None)):
                # A wide stroke nearly fills a cell too, over an open field; it has the ink of
                # the rest of its glyph.
                tone = float(np.median(lum[py0:py0 + len(patch), px0:px0 + patch.shape[1]][patch]))
                for gx0, gy0, gx1, gy1 in behind:
                    box = (slice(gy0 - y0, gy1 - y0), slice(gx0 - x0, gx1 - x0))
                    if abs(float(np.median(lum[box][neutral[box]])) - tone) < 2.0:
                        filled = 0.0
            if filled < 0.93:
                kinds[(column, row)] = "empty"


def _lift_flat_cells(kinds, features):
    """Call up to four joined flat gray cells on a black field drawn, however dark they are.

    A flat landing marker can be hardly lighter than black.  A larger even patch is a cover.
    """
    centres = [feature["center"] for cell, feature in features.items()
               if feature is not None and 0 <= cell[1] < ROWS and feature["center"] < LIT_CELL_FIELD]
    if len(centres) < 0.25 * ROWS * COLUMNS or float(np.median(centres)) > 3.0:
        return
    flat = [cell for cell, kind in kinds.items()
            if kind == "empty" and features.get(cell) is not None and 0 <= cell[1] < ROWS
            and FIELD_GLOW + 3.0 <= features[cell]["center"] < LIT_CELL_FIELD
            and features[cell]["center_std"] < 1.0
            and min(features[cell][name] for name in ("fill", "quarter_fill", "neutral")) >= 0.98]
    for group in _components(flat):
        if len(group) <= 4:
            kinds.update((cell, "garbage") for cell in group)


def _drop_field_glow(kinds, features):
    """Clear "blocks" that are flat and barely lighter than the dark field around them.

    Scenery seen through a dark playfield, or a brightened capture of one, lifts some empty cells
    just over the unlit level.  A drawn block has a lit face well above its field.  Returns the
    cells whose only lit part is an outline.
    """
    centres = [feature["center"] for cell, feature in features.items()
               if feature is not None and 0 <= cell[1] < ROWS and feature["center"] < LIT_CELL_FIELD]
    if len(centres) < 0.25 * ROWS * COLUMNS:
        return set()
    level = float(np.median(centres)) + FIELD_GLOW
    outlined = set()
    for cell, kind in list(kinds.items()):
        feature = features.get(cell)
        if (kind not in ("colored", "garbage") or feature is None or not 0 <= cell[1] < ROWS
                or feature["center"] >= level):
            continue
        if feature["strong"] < 0.02:
            kinds[cell] = "empty"
        elif kind == "colored" and feature["strong"] < 0.40:
            kinds[cell] = "ghost"  # an outline around the field's own dark
            outlined.add(cell)
    return outlined


def _drop_tinted_strokes(kinds, features):
    """Clear garbage cells that hold less than half a cell of tinted, never neutral, strokes.

    Garbage is gray somewhere in its cell; a coloured caption over an empty cell is not.
    """
    for cell, kind in list(kinds.items()):
        feature = features.get(cell)
        if kind != "garbage" or feature is None or feature["fill"] >= 0.50:
            continue
        color = np.asarray(feature["color"], dtype=np.float32)
        if feature["neutral"] <= 0.02 and float(np.ptp(color)) > 0.20 * float(color.max()):
            kinds[cell] = "empty"


def _drop_flat_cover(array, lattice, kinds, features):
    """Clear dark gray cells hidden by one flat patch that shows no cell edge anywhere.

    Garbage blocks have a visible line or bevel between neighbours; a flat patch over several
    cells has none, so it covers the board instead of filling it.
    """
    flat = {cell for cell, kind in kinds.items()
            if kind == "garbage" and 0 <= cell[1] < ROWS and features.get(cell) is not None
            and features[cell]["center_std"] < 1.0 and features[cell]["center"] < 80.0
            and features[cell]["fill"] > 0.95}
    if len(flat) < 8:
        return
    lum = _planes(array).lum
    left, floor = lattice.origin
    pitch_x, pitch_y = abs(lattice.u[0]), abs(lattice.v[1])

    def seamless(a, b):
        x0, x1 = left + (min(a[0], b[0]) + 0.3) * pitch_x, left + (max(a[0], b[0]) + 0.7) * pitch_x
        y0, y1 = floor - (max(a[1], b[1]) + 0.7) * pitch_y, floor - (min(a[1], b[1]) + 0.3) * pitch_y
        patch = lum[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
        return patch.size > 0 and float(np.ptp(patch)) < 5.0

    remaining = set(flat)
    while remaining:
        group, stack = set(), [remaining.pop()]
        while stack:
            cell = stack.pop()
            group.add(cell)
            for other in ((cell[0] - 1, cell[1]), (cell[0] + 1, cell[1]),
                          (cell[0], cell[1] - 1), (cell[0], cell[1] + 1)):
                if other in remaining and seamless(cell, other):
                    remaining.discard(other)
                    stack.append(other)
        if len(group) >= 8:
            for cell in group:
                kinds[cell] = "empty"


def _repair_overlay_cells(kinds, features):
    """Repair overlay-damaged cells using same-colour stack support.

    A popup glyph or shadow over a locked mino keeps a complete saturated fill but breaks the
    solid-colour fraction; it is still a locked mino when at least two orthogonal neighbours
    are solid minos of the same colour.  An isolated particle streak over the empty board has
    no such support and is dropped from the solid layer; textured gray garbage is never
    dropped because real garbage cells carry ornaments and pixel texture.
    """
    def distance(a, b):
        delta = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
        return float(np.dot(delta, delta)) ** 0.5

    for cell, kind in list(kinds.items()):
        if kind in ("colored", "garbage") or not (0 <= cell[1] < ROWS):
            continue
        feature = features.get(cell)
        if feature is None:
            continue
        if not (feature["fill"] > 0.85 and feature["colored"] > 0.40
                and feature["strong"] > 0.30 and feature["center"] > 40.0):
            continue
        c, r = cell
        support = 0
        for other in ((c - 1, r), (c + 1, r), (c, r - 1), (c, r + 1)):
            if kinds.get(other) != "colored":
                continue
            ofeature = features.get(other)
            if ofeature is not None and distance(feature["color"], ofeature["color"]) < 75.0:
                support += 1
        if support >= 2:
            kinds[cell] = "colored"
    for cell, kind in list(kinds.items()):
        feature = features.get(cell)
        if feature is None or kind != "colored" or feature.get("inset", 0.0):
            continue
        if (feature["center_std"] <= 10.0 or feature["colored"] > 0.90
                or feature["edge_bright"] > 0.60):
            continue
        c, r = cell
        support = 0
        # A noisy/textured cell (for example low-contrast scenery) needs a clean neighbour;
        # a lightly blurred mino cell can share support with its equally soft neighbours.
        neighbour_limit = 25.0 if feature["center_std"] <= 25.0 else 10.0
        for other in ((c - 1, r), (c + 1, r), (c, r - 1), (c, r + 1)):
            if kinds.get(other) != kind:
                continue
            ofeature = features.get(other)
            if (ofeature is not None and ofeature["center_std"] <= neighbour_limit
                    and distance(feature["color"], ofeature["color"]) < 60.0):
                support += 1
        if support == 0:
            kinds[cell] = "empty"


def _find_ghost_pixels(kinds, features=None):
    ghost_cells = [cell for cell, kind in kinds.items()
                   if kind == "ghost" and 0 <= cell[0] < COLUMNS and 0 <= cell[1] < ROWS]
    best = None
    for group in _components(ghost_cells):
        if len(group) != 4:
            continue
        piece = piece_from_cells(group)
        if piece is None:
            continue
        if features is not None:
            mean_fill = float(np.mean([features.get(cell, {}).get("fill", 0.0)
                                       for cell in group]))
            if mean_fill < GHOST_GROUP_FILL:
                continue
        top = max(r for _, r in group)
        evidence = 0.0
        if features is not None:
            evidence = sum(features.get(cell, {}).get("fill", 0.0)
                           + features.get(cell, {}).get("strong", 0.0)
                           + features.get(cell, {}).get("colored", 0.0)
                           for cell in group)
        key = (round(evidence, 3), top)
        if best is None or key > best[0]:
            best = (key, piece, group)
    if best is None:
        return None, set()
    return best[1], best[2]


def _find_dim_ghost_pixels(kinds, features):
    """Find a floating tetromino of flat, saturated half-brightness cells (dim ghost style)."""
    cells = {cell for cell, kind in kinds.items()
             if kind == "colored" and 0 <= cell[0] < COLUMNS and 0 <= cell[1] < ROWS
             and cell in features and _is_dim_colour_ghost(features[cell])}
    best = None
    for group in _components(cells):
        if len(group) != 4:
            continue
        piece = piece_from_cells(group)
        if piece is None:
            continue
        colors = [np.asarray(features[cell]["color"], dtype=np.float32) for cell in group]
        if max(float(np.linalg.norm(a - b)) for a in colors for b in colors) > 60.0:
            continue
        evidence = float(np.mean([features[cell]["fill"] + features[cell]["colored"]
                                  for cell in group]))
        key = (round(evidence, 3), max(r for _, r in group))
        if best is None or key > best[0]:
            best = (key, piece, group)
    if best is None:
        return None, set()
    return best[1], set(best[2])


def _find_active(kinds, features, preferred_piece=None):
    """Find the falling piece as the best-scoring detached tetromino in the top zone.

    Thin fault crosses over the top rows score about half a solid cell, so a solid active piece
    wins over a cross shape even when the cross covers part of the piece.  When a ghost shape is
    visible in the image its piece type limits the search, which resolves pieces clipped at the
    screenshot edge.  A candidate must be one monochrome group and must not be part of a large
    coloured background region; an isolated interior piece is accepted when it is the only
    coloured shape on the board (clients that draw the active piece inside the stack).
    """
    solid = {cell for cell, kind in kinds.items()
             if kind in ("colored", "garbage") and 0 <= cell[1] < ROWS}
    # Flat dim-coloured cells (a dim ghost drawn under the active piece) do not support a
    # falling piece the way a locked stack cell does.
    dim_ghost_like = {
        cell for cell in solid
        if features.get(cell) is not None
        and features[cell].get("strong", 0.0) <= 0.20
        and _is_dim_colored(features[cell])
    }
    blocking = solid - dim_ghost_like
    colored_cells = {cell for cell, kind in kinds.items() if kind == "colored"}
    solid_colored = {cell for cell in colored_cells if cell in solid}
    colors = {cell: features[cell]["color"] for cell in colored_cells if cell in features}
    groups = _color_components(colored_cells, colors)
    group_of = {cell: index for index, group in enumerate(groups) for cell in group}
    other_colored = len(colored_cells)
    # Saturated scenery above the playfield (for example a blue sky behind the board) can
    # contain an isolated four-cell region once the active piece cuts it into pieces.  Estimate
    # its dominant colour and reject a candidate that is made of that background colour.
    above_colors = [colors[cell] for cell in colored_cells if cell[1] >= ROWS and cell in colors]
    above_background = None
    if len(above_colors) >= 8:
        above_array = np.asarray(above_colors, dtype=np.float32)
        median_above = np.median(above_array, axis=0)
        support = sum(1 for color in above_colors
                      if float(np.linalg.norm(color - median_above)) < 60.0)
        if support >= 6:
            above_background = median_above
    # Flat saturated scenery above the playfield (for example a blue page header) is
    # geometry only for a piece clipped at the board top, not part of the piece.
    above_background_cells = set()
    if above_background is not None:
        for cell in colored_cells:
            if cell[1] < ROWS:
                continue
            feature = features.get(cell)
            if feature is None or not _is_colored(feature):
                continue
            if (feature.get("center_std", 99.0) < 10.0
                    and float(np.linalg.norm(np.asarray(feature["color"], dtype=np.float32)
                                             - above_background)) < 60.0):
                above_background_cells.add(cell)
    best = None
    top_zone = ROWS - 2
    for piece in SHAPES:
        if preferred_piece is not None and piece != preferred_piece:
            continue
        for rotation in range(4):
            shape = rotated_shape(piece, rotation)
            shape_top = max(r for _, r in shape)
            shape_right = max(c for c, _ in shape)
            for c0 in range(0, COLUMNS - shape_right):
                for r0 in range(0, ROWS + ABOVE_ROWS):
                    candidate = {(c + c0, r + r0) for c, r in shape}
                    visible = [cell for cell in candidate if kinds.get(cell, "out") != "out"]
                    if len(visible) < 2:
                        continue
                    strong_visible = [cell for cell in visible
                                      if kinds.get(cell) == "colored"
                                      and cell not in above_background_cells]
                    partial = [cell for cell in visible if kinds.get(cell) != "colored"]
                    if (preferred_piece is None and strong_visible
                            and all(cell[1] >= ROWS for cell in strong_visible)
                            and all(features.get(cell, {}).get("center", 0.0) < ACTIVE_BRIGHT_CENTRE
                                    for cell in strong_visible)):
                        continue
                    top_visible = max(r for _, r in visible)
                    clipped_top = top_visible >= ROWS - 1
                    min_strong = 1 if clipped_top else 2
                    max_partial = 3 if clipped_top else 2
                    if len(strong_visible) < min_strong or len(partial) > max_partial:
                        continue
                    if partial:
                        # One cell of an active piece can be partly covered by a score popup or
                        # other UI mark while its colour is still visible.  Complete the piece
                        # only for a brightly coloured partial cell that matches the piece's
                        # palette; a dim saturated cell behind a translucent top header bar is
                        # also accepted, and up to two such dim cells can belong to one piece.
                        # A piece clipped by the top screenshot edge can keep only one solid
                        # cell and three partial cells that still match its colour.  When a
                        # visible ghost shape fixes the piece type, a hidden cell above the
                        # top border completes the same shape.
                        highest_solid = max(r for _, r in strong_visible)
                        hidden_above = {cell for cell in partial
                                        if clipped_top and preferred_piece is not None
                                        and cell[1] >= ROWS and cell[1] > highest_solid
                                        and kinds.get(cell) == "empty"}
                        partial_visible = [cell for cell in partial if cell not in hidden_above]
                        if partial_visible:
                            partial_features = [features.get(cell) for cell in partial_visible]
                            if any(feature is None for feature in partial_features):
                                continue
                            dims = [_is_dim_colored(feature) for feature in partial_features]
                            if len(partial_visible) > 1 and not all(dims) and not clipped_top:
                                continue
                            if not all(dims):
                                ok = True
                                for feature in partial_features:
                                    if not _is_partial_colored(feature):
                                        ok = False
                                        break
                                    partial_color = feature["color"]
                                    if not any(float(np.dot(partial_color - features[cell]["color"],
                                                           partial_color - features[cell]["color"])) ** 0.5 < 48.0
                                               for cell in strong_visible):
                                        ok = False
                                        break
                                if not ok:
                                    continue
                    group_ids = {group_of.get(cell) for cell in strong_visible}
                    if None in group_ids:
                        continue
                    if any(len(groups[gid]) > 8 for gid in group_ids):
                        continue  # part of a large coloured background/UI region
                    whole = set().union(*(groups[gid] for gid in group_ids))
                    # A candidate that uses part of a wider bright scenery region above the
                    # playfield (for example a saturated sky) is background, not a piece.
                    if above_background is not None:
                        background_extension = False
                        for gid in group_ids:
                            for cell in groups[gid]:
                                if cell[1] < ROWS or cell in candidate:
                                    continue
                                feature = features.get(cell)
                                if feature is None or feature["center"] <= 100.0:
                                    continue
                                if (float(np.linalg.norm(feature["color"] - above_background)) < 60.0):
                                    background_extension = True
                                    break
                            if background_extension:
                                break
                        if background_extension:
                            continue
                    # All but at most one cell must share a colour: a piece is monochrome,
                    # except where a thin fault cross overlays a single cell.
                    in_board_colors = [features[cell]["color"] for cell in strong_visible
                                       if cell[1] < ROWS]
                    if len(in_board_colors) >= 2:
                        # Inside the playfield a falling piece is strictly monochrome: a bright
                        # effect flare next to a locked cell is not one piece.  Above the board a
                        # thin fault cross can still tint one cell.
                        same_in = max(sum(1 for other in in_board_colors
                                          if float(np.dot(color - other, color - other)) ** 0.5 < 75.0)
                                      for color in in_board_colors)
                        if same_in < len(in_board_colors):
                            continue
                    palette = [features[cell]["color"] for cell in strong_visible]
                    same = max(sum(1 for other in palette
                                   if float(np.dot(color - other, color - other)) ** 0.5 < 75.0)
                               for color in palette)
                    if same < len(strong_visible) - 1:
                        continue
                    if above_background is not None and any(cell[1] >= ROWS for cell in strong_visible):
                        # Only bright saturated cells are evidence of a lit scenery background.
                        # Dark patterned backgrounds can share a hue with a dim active piece.
                        above_bright = np.asarray(
                            [features[cell]["color"] for cell in strong_visible
                             if cell[1] >= ROWS and features[cell]["center"] > 100.0],
                            dtype=np.float32)
                        if (len(above_bright) >= 2
                                and float(np.linalg.norm(above_bright.mean(0) - above_background)) < 30.0):
                            continue
                        dominant = max(palette, key=lambda color: sum(
                            1 for other in palette
                            if float(np.linalg.norm(color - other)) < 75.0))
                        background_cell = False
                        for cell in strong_visible:
                            if cell[1] < ROWS or features[cell]["center"] <= 100.0:
                                continue
                            cell_color = features[cell]["color"]
                            if (float(np.linalg.norm(cell_color - above_background))
                                    < float(np.linalg.norm(cell_color - dominant))):
                                background_cell = True
                                break
                        if background_cell:
                            continue
                    solo = whole == set(strong_visible) and other_colored <= len(visible) + 1
                    stack_top = max((r for (c, r) in solid if (c, r) not in candidate), default=-1)
                    above_stack_bright = (
                        min(r for _, r in candidate) > stack_top
                        and any(features.get(cell, {}).get("center", 0.0) >= ACTIVE_BRIGHT_CENTRE
                                for cell in strong_visible))
                    highlighted = False
                    if not solo:
                        # A bright active piece can rest on or beside a dimmer coloured stack.
                        # Accept such a piece only when its whole monochrome group is the
                        # candidate and it is much brighter than the rest of the stack.
                        others = [features[cell]["center"] for cell in solid_colored
                                  if cell not in visible]
                        if len(others) >= 2 and whole == set(strong_visible):
                            mean_center = float(np.mean([features[cell]["center"]
                                                         for cell in strong_visible]))
                            median_other = float(np.median(others))
                            highlighted = (mean_center > 80.0
                                           and mean_center > 1.35 * median_other)
                        detached = True
                        for c, r in candidate:
                            below = (c, r - 1)
                            if below in blocking and below not in candidate:
                                detached = False
                                break
                        if not detached and not highlighted:
                            continue
                    score = sum(max(features[cell]["colored"], features[cell].get("inset", 0.0))
                                for cell in visible
                                if cell in features and cell not in above_background_cells
                                and (kinds.get(cell) == "colored"
                                     or features[cell].get("strong", 0.0) > 0.20))
                    if score < 1.5:
                        continue
                    top = max(r for _, r in visible)
                    in_zone = top >= top_zone
                    if not in_zone and not solo and not above_stack_bright:
                        projected = _project_ghost(piece, candidate, blocking - candidate)
                        if projected == candidate:
                            if not highlighted:
                                continue
                        elif _ghost_evidence(projected, features) < 2:
                            continue
                    # A shape that borrows a cell from the flat background above the board
                    # (a sky/header strip that happens to complete the tetromino) is weaker
                    # than a shape whose extra cells match its own colour.
                    background_used = sum(1 for cell in candidate
                                          if cell in above_background_cells)
                    # Between equal scores a shape in one colour beats one that borrows a
                    # differently coloured cell, however much higher that cell is.
                    one_colour = same == len(strong_visible)
                    key = (in_zone, round(score * 2.0) / 2.0, -background_used, one_colour, top,
                           round(score, 3))
                    if best is None or key > best[0]:
                        best = (key, piece, candidate, set(visible))
    if best is None:
        return None, set(), set()
    return best[1], best[2], best[3]


def _project_ghost(piece, active_cells, solid):
    """Drop the active piece straight down until it touches the locked stack or the floor."""
    drop = None
    for c, r in active_cells:
        landing = 0
        for row in range(r - 1, -1, -1):
            if (c, row) in solid:
                landing = row + 1
                break
        available = r - landing
        drop = available if drop is None else min(drop, available)
    if drop is None:
        return set(active_cells)
    return {(c, r - drop) for c, r in active_cells}


def _ghost_evidence(ghost_cells, features, background=None):
    count = 0
    for cell in ghost_cells:
        feature = features.get(cell)
        if feature is None:
            continue
        if _is_translucent_ghost(feature, background):
            count += 1
            continue
        if _is_dim_colour_ghost(feature):
            count += 1
            continue
        if _is_colored(feature) or _is_garbage(feature):
            continue
        if _is_bright_ghost(feature):
            count += 1
            continue
        if feature["center"] > GHOST_CENTRE:
            continue
        if _is_ghost(feature):
            count += 1
        elif feature["edge_bright"] > EDGE_BRIGHT:
            # A single faint ring pixel on an otherwise empty near-black cell is noise; an
            # outline ghost either has fill/centre substance or a clearly brighter edge.
            if (feature["fill"] > 0.30 or feature["center"] > 20.0
                    or feature["edge_bright"] >= 0.20):
                count += 1
    return count


def _marked_landing(landing, active_cells, kinds, features):
    """Whether the landing cells carry one repeated mark that no other empty cell carries.

    Games draw the ghost in many ways - dots, hatching, a dark or a light outline.  All of them put
    the same amount of ink into each landing cell and none into the rest of the empty field.
    """
    visible = [cell for cell in landing if cell not in active_cells]
    if len(visible) < 3 or any(kinds.get(cell) not in ("empty", "ghost") or cell not in features
                               for cell in visible):
        return False
    ink = [features[cell]["fill"] for cell in visible]
    others = [features[cell]["fill"] for cell, kind in kinds.items()
              if kind in ("empty", "ghost") and 0 <= cell[1] < ROWS and cell not in landing
              and cell in features]
    return (len(others) >= 30 and min(ink) >= 0.10 and max(ink) - min(ink) <= 0.12
            and float(np.percentile(others, 95)) <= 0.5 * min(ink))


def _label_runs(mask):
    """Row runs of a boolean mask and the first run of the 4-connected component each is in."""
    height, width = mask.shape
    stride = width + 1
    flat = np.zeros(height * stride + 1, dtype=bool)
    flat[1:].reshape(height, stride)[:, :width] = mask
    changes = np.flatnonzero(flat[1:] != flat[:-1])
    starts, ends = changes[0::2], changes[1::2]
    rows = starts // stride
    label = np.arange(len(starts))
    # A run touches the runs of the row above that overlap it once they are moved down one row.
    first = np.searchsorted(ends + stride, starts, side="right")
    count = np.maximum(np.searchsorted(starts + stride, ends, side="left") - first, 0)
    lower = np.repeat(label, count)
    upper = np.repeat(first - (np.cumsum(count) - count), count) + np.arange(len(lower))
    joined = count > 0
    label[joined] = first[joined]
    while True:
        while True:
            jumped = label[label]
            if np.array_equal(jumped, label):
                break
            label = jumped
        a, b = label[lower], label[upper]
        apart = a != b
        if not apart.any():
            break
        lower, upper, a, b = lower[apart], upper[apart], a[apart], b[apart]
        np.minimum.at(label, np.maximum(a, b), np.minimum(a, b))
    return rows, starts - rows * stride, ends - rows * stride, label


def _run_components(mask):
    """Bounding boxes of the 4-connected components of a boolean mask, in reading order."""
    rows, x0, x1, label = _label_runs(mask)
    if not len(rows):
        return []
    order = np.argsort(label, kind="stable")
    split = np.flatnonzero(np.r_[True, np.diff(label[order]) != 0])
    return np.stack((np.minimum.reduceat(x0[order], split), np.minimum.reduceat(rows[order], split),
                     np.maximum.reduceat(x1[order], split), np.maximum.reduceat(rows[order], split) + 1),
                    axis=1).tolist()


def _panel_grid(aspect):
    """Grid of cells of a tetromino bounding box from its width/height ratio."""
    if 0.80 <= aspect <= 1.25:
        return 2, 2
    if 1.25 < aspect <= 1.95:
        return 3, 2
    if 0.51 <= aspect < 0.80:
        return 2, 3
    if 2.60 <= aspect <= 4.60:
        return 4, 1
    if 0.22 <= aspect < 0.40:
        return 1, 4
    return None


def _panel_piece(array, box, pitch, neutral_floor=PANEL_NEUTRAL_FLOOR):
    x0, y0, x1, y1 = box
    box_w, box_h = x1 - x0, y1 - y0
    min_dim, max_dim = min(box_w, box_h), max(box_w, box_h)
    if (max_dim < 0.55 * pitch or min_dim < 0.28 * pitch
            or (min_dim < 0.42 * pitch and max_dim < 1.15 * pitch)):
        return None
    original_max_dim = max(box_w, box_h)
    edge_clipped = (x0 <= 2 or y0 <= 2 or x1 >= array.shape[1] - 2
                    or y1 >= array.shape[0] - 2)
    long_preview = min_dim <= 1.6 * pitch
    base_limit = (4.8 if edge_clipped else 4.4) * pitch
    size_limit = max(base_limit, 5.25 if long_preview else 0.0) * pitch
    if box_w > size_limit or box_h > size_limit:
        return None
    patch = array[y0:y1, x0:x1]
    planes = _planes(array)
    lum, mx, mn, sat = (plane[y0:y1, x0:x1] for plane in (planes.lum, planes.mx, planes.mn, planes.sat))
    # A flat dark saturated bar is UI chrome; a flat dark neutral bar can be a gray
    # held-I preview, and bright flat fills are real flat-skin minos.
    if (float(mx.max()) < 180.0 and float(np.mean(sat)) > 0.25
            and float(patch.std(axis=(0, 1)).mean()) < 3.0):
        return None
    mask = ((sat > COLOR_SAT) & (mx > PANEL_COLOR_VALUE)) | ((sat < 0.20) & (lum > neutral_floor) & (lum < PANEL_NEUTRAL_CEIL))
    if neutral_floor < PANEL_NEUTRAL_FLOOR:
        # Near black, a tint of a few levels is a large relative saturation.
        mask |= (sat < 0.35) & (mx < 0.65 * PANEL_COLOR_VALUE) & (lum > neutral_floor)
    # The page/panel fill can be saturated (for example a yellow theme).  Remove it before
    # splitting the piece bounding box into cells so the empty part of the box is not counted.
    # A near-neutral light page fill is already excluded by the neutral ceiling and can be
    # close to a grey hold preview, so only a clearly coloured fill is removed here.
    border_color = np.asarray(_fill_color(array), dtype=np.float32)
    border_peak = float(border_color.max())
    border_sat = (border_peak - float(border_color.min())) / max(border_peak, 1.0)
    if border_sat > 0.30:
        mask &= np.linalg.norm(patch - border_color, axis=2) > 40.0
    mask_colored_fraction = 0.0
    if mask.any():
        mask_colored_fraction = float((sat[mask] > 0.25).mean())
    # A thin particle streak or UI line can touch an icon and stretch its component box.
    # Trim edge rows/columns with only sparse coverage before measuring the grid.
    trimmed = False
    while original_max_dim >= 1.8 * pitch and mask.shape[0] > 4 and mask.shape[1] > 4:
        row_cover = mask.mean(1)
        col_cover = mask.mean(0)
        top, bottom = 0, len(row_cover)
        while top < len(row_cover) - 1 and row_cover[top] < 0.15:
            top += 1
        while bottom > top + 1 and row_cover[bottom - 1] < 0.15:
            bottom -= 1
        left, right = 0, len(col_cover)
        while left < len(col_cover) - 1 and col_cover[left] < 0.08:
            left += 1
        while right > left + 1 and col_cover[right - 1] < 0.08:
            right -= 1
        if (top, bottom, left, right) == (0, len(row_cover), 0, len(col_cover)):
            break
        trimmed = True
        mask = mask[top:bottom, left:right]
    box_w, box_h = mask.shape[1], mask.shape[0]
    if box_w <= 0 or box_h <= 0:
        return None
    # Long strips past the ordinary preview limit are real 4x1 I previews with large cells;
    # a neutral header/panel bar of the same span is not a piece.
    if max(box_w, box_h) > base_limit and mask_colored_fraction < 0.20:
        return None
    aspect = box_w / max(1.0, float(box_h))
    if aspect < 0.22 or aspect > 4.60:
        return None
    # Small outlined preview icons can have a bounding box aspect distorted by their outline or
    # shadow.  Try each tetromino bounding grid and keep the best valid 4-cell interpretation.
    fill_floor = 0.45 if aspect > 2.5 or aspect < 0.4 else 0.50
    best = None
    for columns, rows in ((2, 2), (3, 2), (2, 3), (4, 1), (1, 4)):
        if box_w / columns > 1.30 * pitch or box_h / rows > 1.30 * pitch:
            continue
        cells = []
        for gy in range(rows):
            for gx in range(columns):
                cx0 = int(round(gx * box_w / columns))
                cx1 = int(round((gx + 1) * box_w / columns))
                cy0 = int(round(gy * box_h / rows))
                cy1 = int(round((gy + 1) * box_h / rows))
                sub = mask[cy0:cy1, cx0:cx1]
                if sub.size and sub.mean() > fill_floor:
                    cells.append((gx, rows - 1 - gy))
        if len(cells) != 4:
            continue
        piece = piece_from_cells(cells)
        if piece is None:
            continue
        cell_w = box_w / columns
        cell_h = box_h / max(1, rows)
        cell_aspect = cell_w / max(1.0, cell_h)
        if (columns, rows) == (2, 2):
            # A square O preview has near-square cells; a wider UI blob is not a 2x2 piece.
            if cell_aspect < 0.72 or cell_aspect > 1.40:
                continue
        if (columns, rows) in ((4, 1), (1, 4)) and not (0.78 <= cell_aspect <= 1.28):
            # Blurred preview cells can be taller than wide; a header bar with dark glyph
            # strokes (for example a "NEXT" label split into four cells) has holes in the
            # cell centres.  Keep only a bar whose four cell centres are solid.
            if cell_aspect < 0.70 or cell_aspect > 1.45:
                continue
            solid_cells = True
            for gy in range(rows):
                for gx in range(columns):
                    cx0 = int(round(gx * box_w / columns))
                    cx1 = int(round((gx + 1) * box_w / columns))
                    cy0 = int(round(gy * box_h / rows))
                    cy1 = int(round((gy + 1) * box_h / rows))
                    sub = mask[cy0:cy1, cx0:cx1]
                    sh, sw = sub.shape
                    if sh < 3 or sw < 3:
                        solid_cells = False
                        break
                    inner = sub[sh // 4:max(sh // 4 + 1, (3 * sh) // 4),
                                sw // 4:max(sw // 4 + 1, (3 * sw) // 4)]
                    if inner.size == 0 or float(inner.mean()) < 0.50:
                        solid_cells = False
                        break
                if not solid_cells:
                    break
            if not solid_cells:
                continue
        if trimmed and (columns, rows) in ((4, 1), (1, 4)):
            # A trimmed 4x1 I preview has near-square cells; a slanted UI glyph trimmed to
            # a strip has visibly shorter cells along the strip.  Untrimmed blurry previews
            # can have shorter cells and are left to the general aspect guard.
            if cell_aspect < 0.88 or cell_aspect > 1.14:
                continue
        if cell_aspect < 0.60 or cell_aspect > 1.65:
            continue
        if min(cell_w, cell_h) < 0.30 * pitch:
            continue
        if (trimmed and original_max_dim >= 1.8 * pitch
                and not (0.33 * pitch <= cell_w <= 1.30 * pitch
                         and 0.33 * pitch <= cell_h <= 1.30 * pitch)):
            continue  # trimming only cleans a full-size preview, not a small UI sprite
        squareness = abs(cell_w - cell_h) / max(1.0, pitch)
        if best is None or squareness < best[0]:
            best = (squareness, piece)
    return None if best is None else best[1]


def _highlight_icon(array, mask, box, pitch):
    """Extract queue icons drawn on a wide highlighted slot bar."""
    bx0, by0, bx1, by1 = box
    patch = array[by0:by1, bx0:bx1]
    sub = mask[by0:by1, bx0:bx1]
    colors = patch[sub]
    if len(colors) < 80:
        return []
    sat_cols = (colors.max(1) - colors.min(1)) / np.maximum(colors.max(1), 1.0)
    if float(np.median(sat_cols)) < 0.15:
        return []  # neutral header/panel banner, not a coloured highlighted slot
    quant = np.floor(colors / 24.0).astype(int)
    keys = quant[:, 0] * 10000 + quant[:, 1] * 100 + quant[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    order = np.argsort(counts)[::-1][:3]
    cleared = np.zeros(sub.shape, dtype=bool)
    for top in order:
        if counts[int(top)] < 0.08 * len(colors):
            continue
        dom = colors[keys == values[int(top)]].mean(0)
        cleared |= np.linalg.norm(patch - dom, axis=2) < 34.0
    local = sub & ~cleared
    if local.sum() < 20:
        return []
    temp = np.zeros_like(mask)
    temp[by0:by1, bx0:bx1] = local
    height, width = mask.shape
    out = []
    cells = []
    for cb in _run_components(temp):
        cx0, cy0, cx1, cy1 = cb
        if cx0 < bx0 or cx1 > bx1 or cy0 < by0 or cy1 > by1:
            continue
        bw, bh = cx1 - cx0, cy1 - cy0
        if bw > 4.8 * pitch or bh > 4.8 * pitch:
            continue
        cand = _panel_piece(array, cb, pitch)
        if cand is not None:
            out.append((cand, (bw * bh, (cx0 + cx1) / 2.0, (cy0 + cy1) / 2.0)))
            continue
        if (0.10 * pitch <= bw <= 0.65 * pitch and 0.10 * pitch <= bh <= 0.65 * pitch
                and 0.65 <= bw / max(1.0, float(bh)) <= 1.54):
            sub_mask = mask[cy0:cy1, cx0:cx1] & local[cy0 - by0:cy1 - by0, cx0 - bx0:cx1 - bx0]
            if not sub_mask.any():
                continue
            cols = array[cy0:cy1, cx0:cx1][sub_mask]
            if len(cols) < 0.30 * bw * bh:
                continue
            cells.append({"box": cb, "cx": (cx0 + cx1) / 2.0, "cy": (cy0 + cy1) / 2.0,
                          "color": cols.mean(0), "w": bw, "h": bh})
    n = len(cells)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = cells[i], cells[j]
            if float(np.linalg.norm(ci["color"] - cj["color"])) > 40.0:
                continue
            gap_x = max(ci["box"][0], cj["box"][0]) - min(ci["box"][2], cj["box"][2])
            gap_y = max(ci["box"][1], cj["box"][1]) - min(ci["box"][3], cj["box"][3])
            overlap_x = min(ci["box"][2], cj["box"][2]) - max(ci["box"][0], cj["box"][0])
            overlap_y = min(ci["box"][3], cj["box"][3]) - max(ci["box"][1], cj["box"][1])
            adjacent = ((gap_x <= 0.18 * pitch and overlap_y > 0.35 * min(ci["h"], cj["h"]))
                        or (gap_y <= 0.18 * pitch and overlap_x > 0.35 * min(ci["w"], cj["w"])))
            if adjacent:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups = {}
    for i, cell in enumerate(cells):
        groups.setdefault(find(i), []).append(cell)
    for group in groups.values():
        if len(group) != 4:
            continue
        xs = [c["cx"] for c in group]
        ys = [c["cy"] for c in group]
        diffs = []
        for vals in (xs, ys):
            for a in vals:
                for b in vals:
                    if b - a > 0.5 * min(group[0]["w"], group[0]["h"]):
                        diffs.append(b - a)
        if not diffs:
            continue
        step = min(diffs)
        if not 0.12 * pitch <= step <= 0.85 * pitch:
            continue
        min_cx, min_cy = min(xs), min(ys)
        shape = set()
        for cell in group:
            shape.add((int(round((cell["cx"] - min_cx) / step)),
                       int(round((cell["cy"] - min_cy) / step))))
        if len(shape) != 4:
            continue
        max_gy = max(y for _, y in shape)
        shape = {(x, max_gy - y) for x, y in shape}
        piece = piece_from_cells(shape)
        if piece is None:
            continue
        tx0 = min(c["box"][0] for c in group)
        ty0 = min(c["box"][1] for c in group)
        tx1 = max(c["box"][2] for c in group)
        ty1 = max(c["box"][3] for c in group)
        out.append((piece, ((tx1 - tx0) * (ty1 - ty0), (tx0 + tx1) / 2.0, (ty0 + ty1) / 2.0)))
    return out


def _panel_box_color(array, box):
    """Median saturated colour of the drawn mino pixels inside a panel piece box."""
    height, width, _ = array.shape
    x0 = max(0, min(width, int(math.floor(box[0]))))
    y0 = max(0, min(height, int(math.floor(box[1]))))
    x1 = max(0, min(width, int(math.ceil(box[2]))))
    y1 = max(0, min(height, int(math.ceil(box[3]))))
    if x1 <= x0 or y1 <= y0:
        return None
    patch = array[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    peak = patch.max(1)
    low = patch.min(1)
    sat = (peak - low) / np.maximum(peak, 1.0)
    strong = patch[(sat > 0.25) & (peak > 55.0)]
    if len(strong) < 4:
        return None
    return np.median(strong, axis=0)


def _board_palette(samples):
    """piece -> median colour for panel/active samples that are actually coloured."""
    grouped = {}
    for piece, color in samples:
        if piece not in PIECE_NAMES or color is None:
            continue
        grouped.setdefault(piece, []).append(np.asarray(color, dtype=np.float32))
    return {piece: np.median(np.stack(values), axis=0)
            for piece, values in grouped.items() if values}


def _color_distance(first, second):
    """Chromaticity distance: scale each RGB colour to its brightest channel.

    A brighter panel icon or a dimmer locked cell keeps its hue and colour proportions, so
    brightness/shading offsets do not look like a different piece type.
    """
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    a = a / max(float(a.max()), 1.0)
    b = b / max(float(b.max()), 1.0)
    return float(np.linalg.norm(a - b)) * 255.0


def _frost_blend(color, amount):
    """Blend a brightness-normalised colour toward white: a snow/frost or washed-out shade."""
    value = np.asarray(color, dtype=np.float32)
    value = value / max(float(value.max()), 1.0)
    return value * (1.0 - amount) + amount


def _frost_distance(first, second, steps=None):
    """Chromaticity distance after allowing either colour to be frosted/washed toward white.

    A snow cap or a frosted top surface lifts all channels of a mino; letting either side blend
    toward white by up to 0.40 removes that shade shift while the hue difference between piece
    types stays intact.
    """
    steps = FROST_STEPS if steps is None else steps
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    a = a / max(float(a.max()), 1.0)
    b = b / max(float(b.max()), 1.0)
    best = float(np.linalg.norm(a - b)) * 255.0
    for amount in steps[1:]:
        blended_a = a * (1.0 - amount) + amount
        blended_b = b * (1.0 - amount) + amount
        best = min(best, float(np.linalg.norm(blended_a - b)) * 255.0,
                   float(np.linalg.norm(a - blended_b)) * 255.0)
    return best


def _piece_distances(color, prototypes, steps=None):
    """Sorted (distance, piece) over prototypes, keeping the closest colour per piece."""
    closest = {}
    for piece, value in prototypes:
        distance = _frost_distance(color, value, steps)
        if piece not in closest or distance < closest[piece]:
            closest[piece] = distance
    return sorted((distance, piece) for piece, distance in closest.items())


def _piece_type_from_color(color, prototypes, limit=None, margin=None, steps=None):
    """Name a locked mino from its colour, or None when no single palette colour fits."""
    if not prototypes or color is None:
        return None
    limit = PIECE_COLOR_LIMIT if limit is None else limit
    margin = PIECE_COLOR_MARGIN if margin is None else margin
    distances = _piece_distances(color, prototypes, steps)
    best_distance, best_piece = distances[0]
    if best_distance > limit:
        return None
    if len(distances) > 1 and distances[1][0] - best_distance < margin:
        return None
    return best_piece


def _cluster_board_colors(cells, features, distance=PIECE_CLUSTER_DISTANCE):
    """Group locked coloured cells into small colour clusters, returning list of cell sets."""
    ordered = [cell for cell in sorted(cells) if cell in features]
    colors = {cell: np.asarray(features[cell]["color"], dtype=np.float32) for cell in ordered}
    parent = {cell: cell for cell in ordered}

    def find(cell):
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    if ordered:
        shades = np.stack([colors[cell] for cell in ordered])
        shades = shades / np.maximum(shades.max(1, keepdims=True), np.float32(1.0))
        steps = shades[:, None] - shades[None, :]
        steps *= steps
        near = np.sqrt(steps.sum(2)).astype(np.float64) * 255.0 <= distance
        for i, j in np.argwhere(np.triu(near, 1)).tolist():
            root_a, root_b = find(ordered[i]), find(ordered[j])
            if root_a != root_b:
                parent[root_b] = root_a
    groups = {}
    for cell in ordered:
        groups.setdefault(find(cell), set()).add(cell)
    return list(groups.values())


def _prior_missing_palette(observed):
    """Predict colours of piece types absent from the panel, from the frame's palette fit."""
    pieces = [piece for piece in PIECE_NAMES if piece in observed]
    if len(pieces) < 4:
        return {}
    for index, piece in enumerate(pieces):
        for other in pieces[index + 1:]:
            if _color_distance(observed[piece], observed[other]) < 28.0:
                return {}
    base = np.asarray([PIECE_PRIOR_RGB[piece] for piece in pieces], dtype=np.float64) / 255.0
    design = np.hstack([base, np.ones((len(pieces), 1))])
    target = np.asarray([np.asarray(observed[piece], dtype=np.float64) / 255.0
                         for piece in pieces])
    try:
        weights = np.linalg.solve(design.T @ design + 0.02 * np.eye(4), design.T @ target)
    except np.linalg.LinAlgError:
        return {}
    # A frame whose observed colours this linear map does not reproduce is not a palette
    # this prior can speak for (for example a two-hue or custom-rotated client).
    fitted = np.clip(design @ weights, 0.0, 1.0) * 255.0
    if max(_color_distance(fitted[i], target[i] * 255.0) for i in range(len(pieces))) > 55.0:
        return {}
    predicted = {}
    for piece in PIECE_NAMES:
        if piece in observed:
            continue
        reference = np.r_[np.asarray(PIECE_PRIOR_RGB[piece], dtype=np.float64) / 255.0, 1.0]
        color = np.clip(reference @ weights, 0.0, 1.0) * 255.0
        if min(_color_distance(color, value) for value in observed.values()) < 24.0:
            continue
        predicted[piece] = color
    return predicted


def _assign_missing_clusters(missing, unmatched):
    """Injectively map missing piece names to unmatched board colour clusters."""
    names = sorted(missing)
    if not names or not unmatched:
        return {}
    best = [None]

    def search(index, used, pairs):
        if index == len(names):
            # Prefer naming every missing type, then explaining the most locked cells, then
            # the closest colour match.  A one-cell tinted overlay fragment must not take
            # the name of a missing type from its real multi-cell cluster.
            covered = sum(len(unmatched[cluster_index][0])
                          for _, _, cluster_index in pairs)
            score = (len(pairs), covered, -sum(distance for distance, _, _ in pairs))
            if best[0] is None or score > best[0][0]:
                best[0] = (score, list(pairs))
            return
        if best[0] is not None and len(pairs) + (len(names) - index) < best[0][0][0]:
            return
        piece = names[index]
        color = missing[piece]
        for cluster_index, (cluster, median) in enumerate(unmatched):
            if cluster_index in used:
                continue
            distance = _color_distance(color, median)
            if distance > PIECE_PRIOR_LIMIT:
                continue
            search(index + 1, used | {cluster_index},
                   pairs + [(distance, piece, cluster_index)])
        search(index + 1, used, pairs)

    search(0, set(), [])
    if best[0] is None:
        return {}
    return {cluster_index: piece for _, piece, cluster_index in best[0][1]}


def _panel_colour_split(array, box, pitch, neutral_floor=PANEL_NEUTRAL_FLOOR, mask=None):
    """Recover a preview icon merged with a translucent overlay or UI streak.

    A component that contains an icon plus an overlay panel border, arrow or particle
    streak is too large or too irregular for the cell grid.  Vivid pixels of one colour
    inside it give the icon's own bounding box; test each dominant colour cluster.
    """
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if min(bw, bh) < 1.2 * pitch or max(bw, bh) < 1.8 * pitch:
        return []
    patch = array[y0:y1, x0:x1]
    planes = _planes(array)
    mx, sat = planes.mx[y0:y1, x0:x1], planes.sat[y0:y1, x0:x1]
    vivid = (sat > 0.35) & (mx > PANEL_COLOR_VALUE + 10.0)
    if mask is not None:
        vivid &= mask[y0:y1, x0:x1]
    if int(vivid.sum()) < max(40, int(0.03 * bw * bh)):
        return []
    out = []

    def _try_box(lx0, ly0, lx1, ly1):
        subbox = [int(lx0) + x0, int(ly0) + y0, int(lx1) + x0, int(ly1) + y0]
        if (subbox[2] - subbox[0] > 4.4 * pitch
                or subbox[3] - subbox[1] > 4.4 * pitch):
            return False
        piece = _panel_piece(array, subbox, pitch, neutral_floor=neutral_floor)
        if piece is not None:
            if not any(item[0] == subbox for item in out):
                out.append((subbox, piece))
            return True
        return False

    for cb in _run_components(vivid):
        lx0, ly0, lx1, ly1 = cb
        if _try_box(lx0, ly0, lx1, ly1):
            continue
        sel = vivid[ly0:ly1, lx0:lx1]
        local = patch[ly0:ly1, lx0:lx1]
        colors = local[sel]
        if len(colors) < 40:
            continue
        quant = np.floor(colors / 32.0).astype(int)
        keys = quant[:, 0] * 10000 + quant[:, 1] * 100 + quant[:, 2]
        values, counts = np.unique(keys, return_counts=True)
        seen = []
        for index in np.argsort(counts)[::-1][:4]:
            if counts[index] < max(30, int(0.12 * len(colors))):
                break
            dominant = colors[keys == values[index]].mean(0)
            if any(float(np.linalg.norm(dominant - other)) < 30.0 for other in seen):
                continue
            seen.append(dominant)
            near = sel & (np.linalg.norm(local - dominant, axis=2) < 45.0)
            ys, xs = np.where(near)
            if len(xs) == 0:
                continue
            _try_box(xs.min() + lx0, ys.min() + ly0,
                     xs.max() + lx0 + 1, ys.max() + ly0 + 1)
    return out


def _panel_read(array, lattice, soft=False, return_palette=False):
    height, width, _ = array.shape
    ox, oy = lattice.origin
    pitch = abs(lattice.u[0])
    left = ox
    right = ox + COLUMNS * lattice.u[0]
    top = oy + ROWS * lattice.v[1]
    planes = _planes(array)
    lum, mx, sat = planes.lum, planes.mx, planes.sat
    base_ceiling = min(PANEL_NEUTRAL_CEIL, 170.0)
    # Remove the page background colour (sampled from the image border) so a saturated
    # theme background cannot bridge panel icons into one large component.
    border_color = np.asarray(_fill_color(array), dtype=np.float32)
    border_distance = planes.distance(border_color)
    outside = np.ones((height, width), dtype=bool)
    x0, x1 = int(max(0, np.floor(left))), int(min(width, np.ceil(right)))
    y0, y1 = int(max(0, np.floor(top - 0.02 * pitch))), int(min(height, np.ceil(oy)))
    outside[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = False
    panel_neutral_floor = PANEL_NEUTRAL_FLOOR

    def _panel_mask(floor):
        m = (((sat > 0.30) & (mx > PANEL_COLOR_VALUE))
             | ((sat < 0.20) & (lum > floor) & (lum < PANEL_NEUTRAL_CEIL)))
        m &= border_distance > 28.0
        return m & outside

    mask = _panel_mask(panel_neutral_floor)
    bg_levels = []
    for box in _run_components(mask):
        bx0, by0, bx1, by1 = box
        bw, bh = bx1 - bx0, by1 - by0
        if ((bw > 4.4 * pitch or bh > 4.4 * pitch)
                and 2.5 * pitch <= bw <= 14.0 * pitch
                and 2.5 * pitch <= bh <= 26.0 * pitch
                and (bx1 <= left + 0.55 * pitch or bx0 >= right - 0.55 * pitch)):
            sub = mask[by0:by1, bx0:bx1]
            p_lum, p_sat = lum[by0:by1, bx0:bx1], sat[by0:by1, bx0:bx1]
            neutral_sub = sub & (p_sat < 0.20) & (p_lum < 120.0)
            if int(neutral_sub.sum()) >= 0.25 * bw * bh:
                values = p_lum[neutral_sub]
                level = float(np.median(values))
                spread = float(np.percentile(values, 75) - np.percentile(values, 25))
                if (PANEL_NEUTRAL_FLOOR - 5.0 <= level <= 100.0
                        and spread <= 12.0):
                    bg_levels.append(level)
    if bg_levels:
        # A dark neutral panel fill above the neutral floor bridges or encloses the preview
        # icons; re-segment with the floor above that fill level.
        panel_neutral_floor = max(PANEL_NEUTRAL_FLOOR, max(bg_levels) + 18.0)
        mask = _panel_mask(panel_neutral_floor)
    # A light panel background can bridge bright neutral queue icons into one large
    # component when the neutral ceiling includes bright greys.  Keep a conservative
    # neutral mask as a fallback so a merged component can recover its pieces.
    base_mask = ((sat > 0.30) & (mx > PANEL_COLOR_VALUE)) | ((sat < 0.20) & (lum > panel_neutral_floor) & (lum < base_ceiling))
    base_mask &= border_distance > 28.0
    base_mask &= outside
    base_components = []
    if PANEL_NEUTRAL_CEIL > base_ceiling:
        for base_box in _run_components(base_mask):
            bbw, bbh = base_box[2] - base_box[0], base_box[3] - base_box[1]
            if bbw > 4.4 * pitch or bbh > 4.4 * pitch:
                continue
            if max(bbw, bbh) < 0.55 * pitch or min(bbw, bbh) < 0.25 * pitch:
                continue
            if not (base_box[0] >= right - 0.55 * pitch or base_box[2] <= left + 0.55 * pitch):
                continue
            base_components.append(base_box)
    whole = []
    cells = []
    y_bg0 = max(0, int(np.floor(top)))
    y_bg1 = min(height, int(np.ceil(oy)))

    def _side_bright(x0, x1):
        if x1 <= x0 or y_bg1 <= y_bg0:
            return False
        return float(np.median(array[y_bg0:y_bg1, x0:x1].mean(2))) > 150.0

    right_bright = _side_bright(max(0, int(np.ceil(right))), width)
    left_bright = _side_bright(0, min(width, int(np.floor(left))))
    # Preview columns sit beside the board; some clients put the NEXT/HOLD box in the
    # top strip over the board's right/left half.  Artwork, chat, player lists and an
    # opponent's mini board can also form tetromino-shaped components far to the side.
    side_limit = 16.0 * pitch
    mid = (left + right) / 2.0

    def on_left(box):
        if box[2] <= left + 0.55 * pitch and left - box[2] <= side_limit:
            return True
        cx = (box[0] + box[2]) / 2.0
        if ((box[1] + box[3]) / 2.0 < top
                and left - side_limit <= cx <= left + 1.0 * pitch):
            return True
        return False

    def on_right(box):
        if box[0] >= right - 0.55 * pitch and box[0] - right <= side_limit:
            return True
        cx = (box[0] + box[2]) / 2.0
        if ((box[1] + box[3]) / 2.0 < top
                and right - 1.0 * pitch <= cx <= right + side_limit):
            return True
        return False

    components = _run_components(mask)
    # Grey preview cells can split into overlapping strip components when thin bright cell
    # outlines break the mask.  Recombine same-colour full-size neutral fragments whose boxes
    # overlap and whose union forms a tetromino.
    neutral_fragments = []
    for box in components:
        fx0, fy0, fx1, fy1 = box
        fw, fh = fx1 - fx0, fy1 - fy0
        if fw > 4.4 * pitch or fh > 4.4 * pitch:
            continue
        if max(fw, fh) < 1.4 * pitch or min(fw, fh) < 0.30 * pitch:
            continue
        sub = mask[fy0:fy1, fx0:fx1]
        if not sub.any():
            continue
        cols = array[fy0:fy1, fx0:fx1][sub].astype(np.float32)
        sat_cols = (cols.max(1) - cols.min(1)) / np.maximum(cols.max(1), 1.0)
        if float(np.median(sat_cols)) > 0.15:
            continue
        neutral_fragments.append((tuple(box), cols.mean(0)))
    merged_fragments = set()
    merged_additions = []
    for i in range(len(neutral_fragments)):
        box_a, color_a = neutral_fragments[i]
        for j in range(i + 1, len(neutral_fragments)):
            box_b, color_b = neutral_fragments[j]
            if float(np.linalg.norm(color_a - color_b)) > 25.0:
                continue
            overlap_x = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
            overlap_y = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
            if overlap_x <= 0 or overlap_y <= 0:
                continue
            union = (min(box_a[0], box_b[0]), min(box_a[1], box_b[1]),
                     max(box_a[2], box_b[2]), max(box_a[3], box_b[3]))
            if union[2] - union[0] > 4.4 * pitch or union[3] - union[1] > 4.4 * pitch:
                continue
            if _panel_piece(array, union, pitch, neutral_floor=panel_neutral_floor) is None:
                continue
            if union not in merged_additions:
                merged_additions.append(union)
            merged_fragments.add(box_a)
            merged_fragments.add(box_b)
    if merged_additions:
        components = [box for box in components if tuple(box) not in merged_fragments]
        components.extend([list(box) for box in merged_additions])
    extra_right = []
    extra_left = []
    for box in components:
        bx0, by0, bx1, by1 = box
        bw, bh = bx1 - bx0, by1 - by0
        if (bw > 2.8 * pitch and bw >= 2.2 * max(1, bh) and bh < 2.2 * pitch
                and (bx0 >= right - 0.55 * pitch or bx1 <= left + 0.55 * pitch)
                and _panel_piece(array, box, pitch, neutral_floor=panel_neutral_floor) is None):
            icons = _highlight_icon(array, mask, box, pitch)
            if icons:
                # A wide header/banner above or at the top of the panel can spell a glyph
                # group that resembles a tetromino; highlighted slot icons sit below the
                # header band, not against the top of the playfield.
                icons = [item for item in icons
                         if item[1][2] >= top + 1.5 * pitch]
            if icons:
                icons.sort(key=lambda item: item[1][0], reverse=True)
                piece = icons[0][0]
                _, cx_c, cy_c = icons[0][1]
                icon_box = [int(cx_c - pitch / 2), int(cy_c - pitch / 2),
                            int(cx_c + pitch / 2), int(cy_c + pitch / 2)]
                if bx0 >= right - 0.55 * pitch:
                    extra_right.append((icon_box, piece))
                else:
                    extra_left.append((icon_box, piece))
            continue
    recovered_boxes = set()
    for box in components:
        if any(box == wb for wb, _ in whole):
            continue
        box_x0, box_y0, box_x1, box_y1 = box
        box_w, box_h = box_x1 - box_x0, box_y1 - box_y0
        if box_x0 > left and box_x1 < right and box_y1 > top + 0.5 * pitch:
            continue  # falls across the playfield, not beside it or above it
        # Small neutral fragments are UI marks or light background pieces, not preview
        # tetrominoes.  Full-size neutral previews (for example a grey hold ghost) and
        # small coloured previews still pass.
        if (max(box_w, box_h) < 1.4 * pitch or min(box_w, box_h) < 0.75 * pitch):
            sub = mask[box_y0:box_y1, box_x0:box_x1]
            if sub.any():
                patch = array[box_y0:box_y1, box_x0:box_x1]
                p_sat = ((patch.max(2) - patch.min(2)) / np.maximum(patch.max(2), 1.0))
                p_col = (p_sat > 0.30) & (patch.max(2) > PANEL_COLOR_VALUE)
                if float(p_col[sub].mean()) < 0.25:
                    ratio = box_w / max(1.0, float(box_h))
                    bright_cell = (
                        0.65 <= ratio <= 1.50
                        and 0.14 * pitch <= min(box_w, box_h) <= 0.65 * pitch
                        and float(sub.mean()) >= 0.65
                        and 150.0 < float(patch[sub].mean(1).mean()) < PANEL_NEUTRAL_CEIL
                    )
                    if not bright_cell:
                        continue
        candidate = None
        edge_clipped = (box_x0 <= 2 or box_y0 <= 2 or box_x1 >= width - 2
                        or box_y1 >= height - 2)
        long_preview = min(box_w, box_h) <= 1.6 * pitch
        panel_limit = max(4.8 if edge_clipped else 4.4,
                          5.25 if long_preview else 0.0) * pitch
        if box_w <= panel_limit and box_h <= panel_limit:
            candidate = _panel_piece(array, box, pitch, neutral_floor=panel_neutral_floor)
        if candidate is not None:
            whole.append((box, candidate))
            continue
        recovered = False
        if box_w <= panel_limit and box_h <= panel_limit:
            for subbox in base_components:
                if subbox == box:
                    continue
                if not (subbox[0] >= box_x0 and subbox[1] >= box_y0
                        and subbox[2] <= box_x1 and subbox[3] <= box_y1):
                    continue
                subkey = tuple(subbox)
                if subkey in recovered_boxes or any(subbox == wb for wb, _ in whole):
                    continue
                shared = ((abs(subbox[0] - box_x0) <= 1.5)
                          + (abs(subbox[1] - box_y0) <= 1.5)
                          + (abs(subbox[2] - box_x1) <= 1.5)
                          + (abs(subbox[3] - box_y1) <= 1.5))
                if shared < 3:
                    continue
                changed = max(abs(subbox[0] - box_x0), abs(subbox[1] - box_y0),
                              abs(subbox[2] - box_x1), abs(subbox[3] - box_y1))
                if changed < 0.12 * pitch:
                    continue
                subcandidate = _panel_piece(array, subbox, pitch, neutral_floor=panel_neutral_floor)
                if subcandidate is not None:
                    whole.append((subbox, subcandidate))
                    recovered_boxes.add(subkey)
                    recovered = True
        box_side = box
        if ((on_right(box_side) or on_left(box_side))
                and min(box_w, box_h) >= 1.2 * pitch and max(box_w, box_h) >= 1.8 * pitch):
            split_items = _panel_colour_split(array, box, pitch,
                                              neutral_floor=panel_neutral_floor, mask=mask)
            if split_items:
                for subbox, subpiece in split_items:
                    if any(wb == subbox for wb, _ in whole):
                        continue
                    if on_right(subbox):
                        extra_right.append((subbox, subpiece))
                    elif on_left(subbox):
                        extra_left.append((subbox, subpiece))
                continue
        if recovered:
            continue
        if box_w > panel_limit or box_h > panel_limit:
            continue
        # Outlined panels draw each mino as a separate small component.  Collect those
        # cells and assemble them into tetrominoes by colour and grid adjacency.  On a
        # dark panel only clearly coloured cells assemble; neutral UI glyphs stay out.
        if (0.14 * pitch <= box_w <= 0.65 * pitch and 0.14 * pitch <= box_h <= 0.65 * pitch
                and 0.65 <= box_w / max(1.0, float(box_h)) <= 1.50):
            sub = mask[box_y0:box_y1, box_x0:box_x1]
            cols = array[box_y0:box_y1, box_x0:box_x1][sub]
            if len(cols) < 0.65 * box_w * box_h:
                continue
            cell_sat = ((cols.max(1) - cols.min(1))
                        / np.maximum(cols.max(1), 1.0))
            if (box_x0 >= right - 0.55 * pitch and not right_bright
                    and float((cell_sat > 0.25).mean()) < 0.50
                    and float(cols.max(1).mean()) < 170.0):
                continue  # dark neutral UI glyph on a dark panel, not a bright preview icon
            if (box_x1 <= left + 0.55 * pitch and not left_bright
                    and float((cell_sat > 0.25).mean()) < 0.50
                    and float(cols.max(1).mean()) < 170.0):
                continue
            cells.append({"box": box, "cx": (box_x0 + box_x1) / 2.0,
                          "cy": (box_y0 + box_y1) / 2.0, "color": cols.mean(0),
                          "w": box_w, "h": box_h,
                          "solidity": len(cols) / max(1.0, box_w * box_h)})
    # Overlapping/nested same-colour fragments can appear when an outline splits a cell;
    # keep the more solid box so one icon cell is not counted twice.
    if len(cells) > 1:
        cells.sort(key=lambda cell: cell.get("solidity", 0.0), reverse=True)
        deduped_cells = []
        for cell in cells:
            duplicate = False
            for kept in deduped_cells:
                if (float(np.linalg.norm(cell["color"] - kept["color"])) <= 28.0
                        and kept["box"][0] - 0.05 * pitch <= cell["cx"] <= kept["box"][2] + 0.05 * pitch
                        and kept["box"][1] - 0.05 * pitch <= cell["cy"] <= kept["box"][3] + 0.05 * pitch):
                    duplicate = True
                    break
            if not duplicate:
                deduped_cells.append(cell)
        cells = deduped_cells
    parent = list(range(len(cells)))

    def find_cell(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union_cell(a, b):
        root_a, root_b = find_cell(a), find_cell(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for i, ci in enumerate(cells):
        for j in range(i + 1, len(cells)):
            cj = cells[j]
            if float(np.dot(ci["color"] - cj["color"], ci["color"] - cj["color"])) ** 0.5 > 28.0:
                continue
            gap_x = max(ci["box"][0], cj["box"][0]) - min(ci["box"][2], cj["box"][2])
            gap_y = max(ci["box"][1], cj["box"][1]) - min(ci["box"][3], cj["box"][3])
            overlap_x = min(ci["box"][2], cj["box"][2]) - max(ci["box"][0], cj["box"][0])
            overlap_y = min(ci["box"][3], cj["box"][3]) - max(ci["box"][1], cj["box"][1])
            adjacent = ((gap_x <= 0.14 * pitch
                         and overlap_y > 0.4 * min(ci["h"], cj["h"]))
                        or (gap_y <= 0.14 * pitch
                            and overlap_x > 0.4 * min(ci["w"], cj["w"])))
            if adjacent:
                union_cell(i, j)
    groups = {}
    for index, cell in enumerate(cells):
        groups.setdefault(find_cell(index), []).append(cell)
    assembled = []
    for group in groups.values():
        if len(group) != 4:
            continue
        xs = [cell["cx"] for cell in group]
        ys = [cell["cy"] for cell in group]
        diffs = []
        for values in (xs, ys):
            for a in values:
                for b in values:
                    if b - a > 0.5 * min(group[0]["w"], group[0]["h"]):
                        diffs.append(b - a)
        if not diffs:
            continue
        step = min(diffs)
        if not 0.15 * pitch <= step <= 0.8 * pitch:
            continue
        min_cx, min_cy = min(xs), min(ys)
        shape = set()
        for cell in group:
            gx = int(round((cell["cx"] - min_cx) / step))
            gy = int(round((cell["cy"] - min_cy) / step))
            shape.add((gx, gy))
        if len(shape) != 4:
            continue
        max_gy = max(y for _, y in shape)
        shape = {(x, max_gy - y) for x, y in shape}
        piece = piece_from_cells(shape)
        if piece is None:
            continue
        box_x0 = min(cell["box"][0] for cell in group)
        box_y0 = min(cell["box"][1] for cell in group)
        box_x1 = max(cell["box"][2] for cell in group)
        box_y1 = max(cell["box"][3] for cell in group)
        assembled.append(([box_x0, box_y0, box_x1, box_y1], piece))
    # A highlighted slot can form a large background rectangle around a piece; do not let
    # that rectangle pose as a piece (it contains the real small-cell piece).
    whole_kept = []
    for box, piece in whole:
        area = (box[2] - box[0]) * (box[3] - box[1])
        contains = False
        for other, _ in assembled:
            ix0 = max(box[0], other[0])
            iy0 = max(box[1], other[1])
            ix1 = min(box[2], other[2])
            iy1 = min(box[3], other[3])
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            other_area = (other[2] - other[0]) * (other[3] - other[1])
            if other_area > 0 and inter / other_area > 0.8 and area > 1.2 * other_area:
                contains = True
                break
        # Keep tight tetromino components even when small assembled cells lie inside them;
        # clipped/outlined preview art can produce inner fragments of the same piece.
        whole_kept.append((box, piece))
    whole = whole_kept

    def area_filter(items, fraction=0.35):
        # Column clustering picks the queue lane first; keep small preview columns (an
        # outlined top-strip icon can be much smaller than a solid card elsewhere), then
        # drop UI fragments that are tiny beside the chosen previews.
        if not items:
            return items
        max_area = max((box[2] - box[0]) * (box[3] - box[1]) for box, _ in items)
        low = 0.18 if soft else fraction
        return [item for item in items
                if (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]) >= low * max_area]

    def in_board_band(box):
        if box[1] <= 0 or box[3] >= height:
            return False  # clipped by the image edge, not a complete preview piece
        center_y = (box[1] + box[3]) / 2.0
        # A tall queue strip can run past the board bottom; detached UI icons below it
        # are trimmed by the spacing check after the column is assembled.  A NEXT/HOLD
        # panel can also sit in the top strip above the playfield.
        return top - 8.0 * pitch <= center_y <= height

    whole = [(box, piece) for box, piece in whole if in_board_band(box)]
    assembled = [(box, piece) for box, piece in assembled if in_board_band(box)]
    whole_left = [(box, piece) for box, piece in whole if on_left(box)]
    whole_right = [(box, piece) for box, piece in whole if on_right(box)]
    assembled_left = [(box, piece) for box, piece in assembled if on_left(box)]
    assembled_right = [(box, piece) for box, piece in assembled if on_right(box)]
    panel_items = whole_right + assembled_right
    panel_max_area = max(((b[2] - b[0]) * (b[3] - b[1]) for b, _ in panel_items), default=1)

    def non_text(items):
        kept = []
        for box, piece in items:
            bx0, by0, bx1, by1 = box
            patch = array[by0:by1, bx0:bx1]
            sub = mask[by0:by1, bx0:bx1]
            cols = patch[sub] if sub.any() else patch.reshape(-1, 3)
            if len(cols):
                sat = (cols.max(1) - cols.min(1)) / np.maximum(cols.max(1), 1.0)
                area = (bx1 - bx0) * (by1 - by0)
                ui_glyph = (max(bx1 - bx0, by1 - by0) < 1.8 * pitch
                            or area < 0.5 * panel_max_area)
                if (ui_glyph and float(np.median(sat)) < 0.12
                        and float(np.median(cols.max(1))) < 170.0):
                    continue  # neutral dark UI header/footer is not a coloured preview
            kept.append((box, piece))
        return kept
    def area_filter_columns(items):
        # A side panel can hold the queue column, a hold card and stray UI icons in the
        # same side; filter by area inside each column so a large icon elsewhere does not
        # erase smaller previews of the same queue.
        groups = []
        for item in items:
            box = item[0]
            cx = (box[0] + box[2]) / 2.0
            matched = None
            for group in groups:
                if abs(cx - group["cx"]) <= 1.6 * pitch:
                    matched = group
                    break
            if matched is None:
                matched = {"items": [], "cx": cx}
                groups.append(matched)
            matched["items"].append(item)
            n = len(matched["items"])
            matched["cx"] = (matched["cx"] * (n - 1) + cx) / n
        kept = []
        for group in groups:
            kept.extend(area_filter(group["items"]))
        return kept

    whole_right = non_text(whole_right)
    assembled_right = non_text(assembled_right)
    whole_right = area_filter_columns(whole_right)
    assembled_right = area_filter_columns(assembled_right)
    # Solid icons and outlined icons can appear in the same queue (for example a blurred
    # preview merges one piece while another stays assembled).  Keep both sets and dedupe.
    main_right = whole_right + assembled_right

    def drop_contained_extras(extras, main_items):
        kept = []
        for box, piece in extras:
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            area = (box[2] - box[0]) * (box[3] - box[1])
            duplicate = False
            for mbox, _ in main_items:
                if (mbox[0] - 0.1 * pitch <= cx <= mbox[2] + 0.1 * pitch
                        and mbox[1] - 0.1 * pitch <= cy <= mbox[3] + 0.1 * pitch):
                    marea = (mbox[2] - mbox[0]) * (mbox[3] - mbox[1])
                    if area <= 1.2 * max(1.0, marea):
                        duplicate = True
                        break
            if not duplicate:
                kept.append((box, piece))
        return kept

    def drop_small_extras(extras, main_items):
        # A small UI icon above a queue column is not a preview slot even when it sits
        # close to the column; compare it with the full-size previews in that column.
        if not main_items:
            return extras
        kept = []
        for box, piece in extras:
            cx = (box[0] + box[2]) / 2.0
            area = (box[2] - box[0]) * (box[3] - box[1])
            near = [(mbox[2] - mbox[0]) * (mbox[3] - mbox[1])
                    for mbox, _ in main_items
                    if abs(cx - (mbox[0] + mbox[2]) / 2.0) <= 2.5 * pitch]
            if near and area < 0.35 * max(near):
                continue
            kept.append((box, piece))
        return kept

    extra_right = drop_contained_extras(extra_right, main_right)
    extra_right = drop_small_extras(extra_right, main_right)
    extra_left = drop_contained_extras(extra_left, whole_left + assembled_left)
    right_pieces = main_right + extra_right
    left_pieces = whole_left + assembled_left + extra_left
    # Some clients draw the queue on the left and the single hold slot on the right.
    # Whichever side carries a multi-slot column beside the playfield is the queue panel;
    # stray icons below or far from the board are not a queue column.
    left_column = [item for item in left_pieces
                   if top - 3.0 * pitch <= (item[0][1] + item[0][3]) / 2.0 <= top + 21.0 * pitch
                   and left - item[0][2] <= 8.0 * pitch
                   and right - item[0][0] > 8.0 * pitch]
    if len(left_column) >= 2 and len(right_pieces) <= 1:
        left_pieces, right_pieces = right_pieces, left_pieces
    hold = "empty"
    hold_box = None

    def _hold_key(item):
        box = item[0]
        area = (box[2] - box[0]) * (box[3] - box[1])
        return ((box[1] + box[3]) / 2.0, -area)

    if left_pieces:
        # The hold panel sits at the top-left of the frame; UI text, headers and a
        # combo/attack badge can draw tetromino-shaped components on the left.  Restrict to
        # the hold band next to the board, then choose the candidate nearest the board edge.
        hold_candidates = []
        for item in left_pieces:
            box = item[0]
            cy = (box[1] + box[3]) / 2.0
            bw, bh = box[2] - box[0], box[3] - box[1]
            if (top - 3.0 * pitch <= cy <= top + 5.0 * pitch
                    and left - box[2] <= 7.0 * pitch
                    and max(bw, bh) >= 0.72 * pitch and min(bw, bh) >= 0.40 * pitch):
                hold_candidates.append(item)
        if hold_candidates:
            # A full-size hold card has more area than a small icon or badge that also
            # fits the hold band; prefer it, then the card nearest the board edge.
            hold_item = min(hold_candidates, key=lambda item: (
                -((item[0][2] - item[0][0]) * (item[0][3] - item[0][1])),
                abs(left - item[0][2]),
                (item[0][1] + item[0][3]) / 2.0))
            hold, hold_box = hold_item[1], hold_item[0]
    # A letter of the HOLD header can pass for a small piece while the real one below it is drawn
    # too dim for the panel mask, so a header-sized reading is checked against the band as well.
    header_sized = (hold_box is not None
                    and max(hold_box[2] - hold_box[0], hold_box[3] - hold_box[1]) < 1.4 * pitch
                    and hold_box[1] < top + 1.5 * pitch)
    if (hold_box is None or header_sized
            or (hold_box[1] + hold_box[3]) / 2.0 > top + 4.0 * pitch):
        # A dim gray hold piece can sit below the neutral floor used for the main panel mask.
        # When no hold piece was read in the top-left hold band, retry that band with a lower
        # floor and a full-size piece guard so text or small icons do not become the hold.
        hx0 = 0
        hx1 = int(min(width, max(0, np.ceil(left + 0.55 * pitch))))
        hy0 = int(max(0, np.floor(top - 3.5 * pitch)))
        hy1 = int(min(height, np.ceil(top + 5.5 * pitch)))
        if hx1 > hx0 and hy1 > hy0:
            dim_zone = np.zeros((height, width), dtype=bool)
            dim_zone[hy0:hy1, hx0:hx1] = True
            floors = [PANEL_DIM_NEUTRAL_FLOOR]
            if float(np.median(lum[hy0:hy1, hx0:hx1])) < 8.0:
                # On a black panel the same grayed-out piece stays readable on a darker display.
                floors.append(PANEL_BLACK_NEUTRAL_FLOOR)
            for dim_floor in floors:
                # Near black, a tint of a few levels is a large relative saturation.
                dim_pixels = (((sat < 0.20) | ((sat < 0.35) & (mx < 0.65 * PANEL_COLOR_VALUE)))
                              & (lum > dim_floor)
                              & (lum < PANEL_NEUTRAL_CEIL))
                dim_mask = (mask | dim_pixels) & outside & dim_zone
                dim_mask &= border_distance > 28.0
                dim_candidates = []
                for box in _run_components(dim_mask):
                    bx0, by0, bx1, by1 = box
                    bw, bh = bx1 - bx0, by1 - by0
                    if bw > 4.4 * pitch or bh > 4.4 * pitch:
                        continue
                    if max(bw, bh) < 1.8 * pitch or min(bw, bh) < 0.8 * pitch:
                        continue
                    if (by0 + by1) / 2.0 < top - 1.0 * pitch:
                        continue  # background/header above the hold band
                    if left - bx1 > 7.0 * pitch:
                        continue  # far-left artwork/text, not the hold panel beside the board
                    candidate = _panel_piece(array, box, pitch,
                                             neutral_floor=dim_floor)
                    if candidate is not None:
                        dim_candidates.append((list(box), candidate))
                if dim_candidates:
                    break
            if dim_candidates:
                hold_item = min(dim_candidates, key=_hold_key)
                hold, hold_box = hold_item[1], hold_item[0]
    if hold_box is not None and (hold_box[1] + hold_box[3]) / 2.0 > top + 5.5 * pitch:
        hold, hold_box = "empty", None
    right_pieces.sort(key=lambda item: (item[0][1] + item[0][3]) / 2.0)
    deduped = []
    for box, piece in right_pieces:
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        area = (box[2] - box[0]) * (box[3] - box[1])
        duplicate = False
        for idx, (obox, opiece) in enumerate(deduped):
            ocx = (obox[0] + obox[2]) / 2.0
            ocy = (obox[1] + obox[3]) / 2.0
            if abs(cx - ocx) <= 0.45 * pitch and abs(cy - ocy) <= 0.45 * pitch:
                oarea = (obox[2] - obox[0]) * (obox[3] - obox[1])
                if area > oarea:
                    deduped[idx] = (box, piece)
                duplicate = True
                break
        if not duplicate:
            deduped.append((box, piece))
    right_pieces = deduped
    if len(right_pieces) >= 2:
        clusters = []
        for box, piece in right_pieces:
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            area = (box[2] - box[0]) * (box[3] - box[1])
            if cx >= (left + right) / 2.0:
                gap = box[0] - right
            else:
                gap = left - box[2]
            gap = max(0.0, gap)
            matched = None
            for cluster in clusters:
                if abs(cx - cluster["cx"]) <= 1.6 * pitch:
                    matched = cluster
                    break
            if matched is None:
                matched = {"items": [], "cx": cx, "cy_sum": 0.0,
                           "area": 0.0, "gap": gap}
                clusters.append(matched)
            matched["items"].append((box, piece))
            matched["cy_sum"] += cy
            matched["area"] += area
            matched["gap"] = min(matched["gap"], gap)
            n = len(matched["items"])
            matched["cx"] = (matched["cx"] * (n - 1) + cx) / n
        # A queue column is a stack of full-size previews right beside the board.  Prefer a
        # column by total preview area, penalised when it sits far from the playfield (an
        # opponent mini board or broadcast panel can hold more small tetromino-shaped icons).
        best_cluster = max(clusters, key=lambda c: (
            c["area"] / (1.0 + c["gap"] / max(1.0, pitch)),
            len(c["items"]),
            -min(abs(c["cx"] - right), abs(c["cx"] - left)),
            -c["cy_sum"] / max(1, len(c["items"]))))
        chosen = list(best_cluster["items"])
        if chosen:
            areas = [(it[0][2] - it[0][0]) * (it[0][3] - it[0][1]) for it in chosen]
            order_areas = sorted(areas)
            area_lo = 0.6 * order_areas[-1]
            area_hi = 1.4 * order_areas[-1]
            cy_lo = min((it[0][1] + it[0][3]) / 2.0 for it in chosen) - 0.6 * pitch
            cy_hi = max((it[0][1] + it[0][3]) / 2.0 for it in chosen) + 0.6 * pitch
            for cluster in clusters:
                if cluster is best_cluster or len(cluster["items"]) != 1:
                    continue
                box, _ = cluster["items"][0]
                cx = (box[0] + box[2]) / 2.0
                area = (box[2] - box[0]) * (box[3] - box[1])
                cy = (box[1] + box[3]) / 2.0
                if (abs(cx - best_cluster["cx"]) <= 5.0 * pitch
                        and area_lo <= area <= area_hi and cy_lo <= cy <= cy_hi):
                    # An adjacent queue column (for example a separate next-piece
                    # lane) has full-size previews aligned with the main queue.
                    chosen.extend(cluster["items"])
            # A queue on several lines goes on in further columns, each beside the last and in
            # line with a preview already chosen.
            lanes = [(box[0] + box[2]) / 2.0 for box, _ in chosen]
            lines = [(box[1] + box[3]) / 2.0 for box, _ in chosen]
            wrapped = len(set(round(cx / pitch) for cx in lanes)) > 1
            rest = [cluster["items"][0] for cluster in clusters
                    if len(cluster["items"]) == 1 and cluster["items"][0] not in chosen]
            while wrapped and rest:
                box, _ = item = min(rest, key=lambda item: min(
                    abs((item[0][0] + item[0][2]) / 2.0 - lane) for lane in lanes))
                cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                if min(abs(cx - lane) for lane in lanes) > 5.0 * pitch:
                    break
                rest.remove(item)
                if (area_lo <= (box[2] - box[0]) * (box[3] - box[1]) <= area_hi
                        and min(abs(cy - line) for line in lines) <= 0.6 * pitch):
                    chosen.append(item)
                    lanes.append(cx)
        right_pieces = chosen
    if len(right_pieces) >= 3:
        # A detached UI icon or extra preview box above or below the queue column is not a
        # queue slot; split at centre gaps that far exceed the spacing inside the queue and
        # keep the main run.
        ordered = sorted(right_pieces, key=lambda item: (item[0][1] + item[0][3]) / 2.0)
        centers = [(it[0][1] + it[0][3]) / 2.0 for it in ordered]
        gaps = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
        inner = [gap for gap in gaps[1:-1] if gap <= 4.0 * pitch]
        largest_inner = max(inner) if inner else 0.0
        limit = max(3.5 * pitch, 1.2 * largest_inner)
        runs = [[ordered[0]]]
        for index in range(1, len(ordered)):
            if gaps[index - 1] > limit:
                runs.append([ordered[index]])
            else:
                runs[-1].append(ordered[index])
        if len(runs) > 1:
            best_run = max(runs, key=lambda run: (
                len(run), -min((it[0][1] + it[0][3]) / 2.0 for it in run)))
            if len(best_run) >= 2:
                right_pieces = best_run
    if soft and len(right_pieces) >= 2:
        ordered = sorted(right_pieces, key=lambda item: (item[0][1] + item[0][3]) / 2.0)
        groups = []
        for item in ordered:
            cy = (item[0][1] + item[0][3]) / 2.0
            if groups:
                prev_cy = (groups[-1][-1][0][1] + groups[-1][-1][0][3]) / 2.0
                if cy - prev_cy > 3.5 * pitch:
                    groups.append([item])
                    continue
                groups[-1].append(item)
            else:
                groups.append([item])
        if len(groups) > 1:
            groups.sort(key=lambda group: (len(group),
                                           sum((it[0][1] + it[0][3]) / 2.0 for it in group) / len(group)),
                        reverse=True)
            if len(groups[0]) >= 2:
                right_pieces = groups[0]
            else:
                right_pieces = [item for group in groups for item in group]
    right_pieces.sort(key=lambda item: (item[0][1] + item[0][3]) / 2.0)
    if len(right_pieces) >= 4 and right_pieces[0][0][3] <= top:
        # Scenery above the playfield can form a shape over the queue.  A preview up there keeps
        # the spacing and the cell size of the others.
        centers = [(box[1] + box[3]) / 2.0 for box, _ in right_pieces]
        gaps = [low - high for high, low in zip(centers, centers[1:])]
        sizes = [max(box[2] - box[0], box[3] - box[1]) / {"I": 4.0, "O": 2.0}.get(piece, 3.0)
                 for box, piece in right_pieces]
        usual = float(np.median(sizes[1:]))
        if gaps[0] > 1.10 * float(np.median(gaps[1:])) and abs(sizes[0] - usual) > 0.08 * usual:
            right_pieces = right_pieces[1:]
    queue = [piece for _, piece in right_pieces]
    if return_palette:
        samples = []
        for box, piece in right_pieces:
            color = _panel_box_color(array, box)
            if color is not None:
                samples.append((piece, color))
        if hold_box is not None:
            color = _panel_box_color(array, hold_box)
            if color is not None:
                samples.append((hold, color))
        return queue, hold, samples
    return queue, hold


def _slot_icons(array, lattice, side):
    """Previews beside the board found by shape alone, as (piece, centre x, centre y, cell size).

    The panel reader separates icons from a panel by colour and brightness, which fails for white
    or grey pieces and on light pages.  Here a large flat area is background whatever its colour,
    and what stands on it counts only as four equally solid, equally coloured square cells in a
    tetromino.  Lettering, frames and round badges do not pass that.
    """
    pitch = abs(lattice.u[0])
    board_left, floor = lattice.origin
    board_right = board_left + COLUMNS * lattice.u[0]
    y0, y1 = floor + (ROWS + 2) * lattice.v[1], floor
    if side == "right":
        x0, x1 = board_right + 0.2 * pitch, board_right + 7.5 * pitch
    elif side == "left":
        x0, x1 = board_left - 7.5 * pitch, board_left - 0.2 * pitch
    else:
        x0, x1 = board_left - 4.0 * pitch, board_right + 4.0 * pitch
        y0, y1 = floor + (ROWS + 5) * lattice.v[1], floor + (ROWS + 0.2) * lattice.v[1]
    x0, x1 = int(max(0, round(x0))), int(min(array.shape[1], round(x1)))
    y0, y1 = int(max(0, round(y0))), int(min(array.shape[0], round(y1)))
    if x1 - x0 < pitch or y1 - y0 < 2 * pitch:
        return []
    patch = array[y0:y1, x0:x1]
    flat = np.ones(patch.shape[:2], dtype=bool)
    across = np.abs(np.diff(patch, axis=1)).max(2) <= SLOT_FLAT
    down = np.abs(np.diff(patch, axis=0)).max(2) <= SLOT_FLAT
    flat[:, 1:] &= across
    flat[:, :-1] &= across
    flat[1:] &= down
    flat[:-1] &= down
    ink = np.ones(patch.shape[:2], dtype=bool)
    for region in _flat_pixel_components(flat).values():
        if region["area"] < 1.5 * pitch * pitch:
            continue
        left, right_edge, top, bottom = region["x0"], region["x1"], region["y0"], region["y1"]
        box = (right_edge - left) * (bottom - top)
        if region["area"] < 5.0 * pitch * pitch:
            # A slot surrounds its icon: it reaches all along its own box and has a hole.
            rim = sum(end - start for y, start, end in region["runs"] if y in (top, bottom - 1))
            if rim < 1.4 * (right_edge - left) or region["area"] > 0.97 * box:
                continue
        for y, start, end in region["runs"]:
            ink[y, start:end] = False
    # The outermost flat pixels next to an edge were not counted as flat; give them back.
    clear = ~ink
    grown = clear.copy()
    grown[1:] |= clear[:-1]
    grown[:-1] |= clear[1:]
    grown[:, 1:] |= clear[:, :-1]
    grown[:, :-1] |= clear[:, 1:]
    boxes = [box for box in _run_components(~grown)
             if max(box[2] - box[0], box[3] - box[1]) <= 5.0 * pitch
             and min(box[2] - box[0], box[3] - box[1]) >= 0.18 * pitch]
    # The thin frame of a slot stands round its icon and is not part of it.
    boxes = [box for box in boxes
             if max(box[2] - box[0], box[3] - box[1]) < 2.5 * pitch
             or not any(box[0] < other[0] and box[1] < other[1] and box[2] > other[2]
                        and box[3] > other[3] for other in boxes)]
    groups = []
    for box in boxes:
        joined, rest = list(box), []
        for other in groups:
            reach = 0.35 * min(max(joined[2] - joined[0], joined[3] - joined[1]),
                               max(other[2] - other[0], other[3] - other[1]), pitch)
            if (max(joined[0], other[0]) - min(joined[2], other[2]) <= reach
                    and max(joined[1], other[1]) - min(joined[3], other[3]) <= reach):
                joined = [min(joined[0], other[0]), min(joined[1], other[1]),
                          max(joined[2], other[2]), max(joined[3], other[3])]
            else:
                rest.append(other)
        groups = rest + [joined]
    icons = []
    for left, top, right_edge, bottom in groups:
        left, top = max(0, left - 1), max(0, top - 1)
        right_edge, bottom = min(ink.shape[1], right_edge + 1), min(ink.shape[0], bottom + 1)
        for columns, rows in ((4, 1), (3, 2), (2, 2)):
            wide, high = (right_edge - left) / columns, (bottom - top) / rows
            size = (wide + high) / 2.0
            if not (0.80 <= wide / high <= 1.25 and 0.28 * pitch <= size <= 1.2 * pitch
                    and size >= 7.0):
                continue
            cells, colors = [], []
            for row in range(rows):
                for column in range(columns):
                    window = (slice(int(round(top + (row + 0.18) * high)),
                                    int(round(top + (row + 0.82) * high))),
                              slice(int(round(left + (column + 0.18) * wide)),
                                    int(round(left + (column + 0.82) * wide))))
                    solid = float(ink[window].mean())
                    if solid >= 0.92:
                        cells.append((column, rows - 1 - row))
                        colors.append(np.median(patch[window].reshape(-1, 3), axis=0))
                    elif solid > 0.20:
                        cells = []
                        break
                else:
                    continue
                break
            piece = piece_from_cells(cells) if len(cells) == 4 else None
            if piece is None or float(np.ptp(np.stack(colors), axis=0).max()) > 45.0:
                continue
            # An empty slot is itself a solid strip, but only a shade away from its panel.
            around = patch[max(0, top - 3):bottom + 3, max(0, left - 3):right_edge + 3]
            outside = grown[max(0, top - 3):bottom + 3, max(0, left - 3):right_edge + 3]
            if not outside.any() or float(np.abs(
                    np.median(np.stack(colors), axis=0)
                    - np.median(around[outside], axis=0)).max()) < SLOT_CONTRAST:
                continue
            # The four cells are copies of one tile; four slices of a short bold word are not.
            inner = 0.18 + 0.64 * (np.arange(8) + 0.5) / 8.0
            tiles = np.stack([patch[np.ix_(
                (top + (rows - 1 - row + inner) * high).astype(int),
                (left + (column + inner) * wide).astype(int))] for column, row in cells])
            if float(np.abs(tiles - np.median(tiles, axis=0)).mean()) > SLOT_REPEAT:
                continue
            icons.append((piece, x0 + (left + right_edge) / 2.0, y0 + (top + bottom) / 2.0, size))
            break
    return icons


def _slot_panels(array, lattice):
    """The queue, the hold and whether they stand in a row above the board, or None."""
    beside = _slot_icons(array, lattice, "right") + _slot_icons(array, lattice, "left")
    found = _slot_line(beside, lattice)
    if found is not None:
        return *found, False
    top = lattice.origin[1] + ROWS * lattice.v[1]
    if any(icon[2] > top for icon in beside):
        return None
    row = [(piece, y, x, size) for piece, x, y, size in _slot_icons(array, lattice, "above")]
    found = _slot_line(row, lattice)
    return None if found is None else (*found, True)


def _slot_line(icons, lattice):
    """A queue and a hold from previews that stand in one column, or None when none is clear."""
    columns = []
    middle = lattice.origin[0] + 0.5 * COLUMNS * lattice.u[0]
    for right in (True, False):
        side = [icon for icon in icons if (icon[1] > middle) == right]
        for icon in sorted(side, key=lambda item: item[2]):
            for column in columns:
                if (column[-1][3] * 0.6 >= abs(icon[1] - column[-1][1])
                        and 0.88 <= icon[3] / column[-1][3] <= 1.14):
                    column.append(icon)
                    break
            else:
                columns.append([icon])
    runs = []
    for column in columns:
        gaps = [after[2] - before[2] for before, after in zip(column, column[1:])]
        run = [column[0]]
        for icon, gap in zip(column[1:], gaps):
            if gap > 1.35 * min(gaps):
                runs.append(run)
                run = []
            run.append(icon)
        runs.append(run)
    runs.sort(key=len, reverse=True)
    if not runs or len(runs[0]) < 2 or (len(runs) > 1 and len(runs[1]) > 1):
        return None
    size = float(np.median([icon[3] for icon in runs[0]]))
    singles = [run[0] for run in runs[1:]]
    if not singles:
        return [icon[0] for icon in runs[0]], "empty"
    clear = len(singles) == 1 and 0.80 <= singles[0][3] / size <= 1.25
    return [icon[0] for icon in runs[0]], singles[0][0] if clear else None


def _prefer_slots(queue, hold, slots):
    """Combine the panel reader's answer with the shape-only one, which may only complete it."""
    if slots is None:
        return queue, hold
    found, found_hold, in_a_row = slots
    remaining = iter(found)
    completes = all(piece in remaining for piece in queue)
    if in_a_row:
        # The panel reader orders by height, so it can shuffle previews that stand side by side.
        completes = all(queue.count(piece) <= found.count(piece) for piece in queue)
    # Three or more clean previews against one shape: the one is a merge of the column.
    if len(found) >= 3 and len(queue) <= 1:
        completes = True
    if completes and (len(found) > len(queue) or in_a_row):
        queue = found
    elif len(found) >= 4 and len(queue) == len(found) + 1 and list(queue[:-1]) == found:
        queue = found  # a badge under the last slot
    elif list(queue) != found:
        # Each reader can miss a different end of the same column.
        shared = next((count for count in range(min(len(queue), len(found)) - 1, 2, -1)
                       if list(queue[-count:]) == found[:count]), 0)
        if not shared or len(queue) + len(found) - shared > 5:
            return queue, hold
        queue = list(queue) + found[shared:]
    # An empty box or its caption can pass for an I or an O in the panel reader only.
    if (found_hold is not None and (len(found) >= 3 or list(queue) == found)
            and (hold == "empty" or hold in "IO")):
        hold = found_hold
    return queue, hold


def _find_clipped_active(kinds, features):
    """The falling piece that sticks out above the playfield, known by its darker copy below.

    Some games draw nothing above the top border, so only the lowest cells of a new piece are
    visible and several shapes fit them.  The ghost settles which: a tetromino in a darker shade
    of the same colour, in the same columns, exactly where the piece would land.
    """
    inside = {cell for cell, kind in kinds.items() if kind == "colored" and 0 <= cell[1] < ROWS}
    solid = inside | {cell for cell, kind in kinds.items()
                      if kind == "garbage" and 0 <= cell[1] < ROWS}
    for group in _components({cell for cell in inside if cell[1] >= ROWS - 3}):
        if len(group) > 3 or max(row for _, row in group) != ROWS - 1:
            continue
        reference = {"color": np.median(np.stack([features[cell]["color"] for cell in group]), axis=0),
                     "center": float(np.median([features[cell]["center"] for cell in group]))}
        darker = {cell for cell in inside - set(group)
                  if _is_dim_colour_ghost(features[cell], reference)}
        if len(darker) < 4:
            continue
        for piece in SHAPES:
            for rotation in range(4):
                shape = rotated_shape(piece, rotation)
                left = min(column for column, _ in group) - min(column for column, _ in shape)
                for bottom in range(ROWS - 3, ROWS):
                    cells = {(column + left, row + bottom) for column, row in shape}
                    if {cell for cell in cells if cell[1] < ROWS} != set(group):
                        continue
                    landing = _project_ghost(piece, cells, solid - cells - darker)
                    if landing <= darker:
                        return piece, cells, set(group)
    return None, set(), set()


def _light_even_cells(kinds, features, skip):
    """Call a cell that is lit from edge to edge on a dark field a block, whatever its tint.

    The colour rules know saturated blocks and the gray rule knows neutral ones; a slate or a
    pale tinted block is neither.  On a dark field nothing else fills all four quarters evenly.
    """
    unlit = [features[cell]["center"] for cell, kind in kinds.items()
             if kind in ("empty", "ghost") and cell in features and 0 <= cell[1] < ROWS]
    if not unlit or float(np.median(unlit)) > LIT_CELL_FIELD:
        return
    level = float(np.median(unlit)) + LIT_CELL_STEP
    faint = float(np.median(unlit)) + LIT_CELL_STEP / 2.0
    for cell, kind in list(kinds.items()):
        if kind not in ("empty", "ghost") or cell in skip or not 0 <= cell[1] < ROWS:
            continue
        feature = features.get(cell)
        if (feature is not None and feature["fill"] >= 0.93 and feature["strong"] >= 0.75
                and feature["quarter_fill"] >= 0.85 and feature["center"] >= level):
            kinds[cell] = "colored" if feature["colored"] > 0.5 else "garbage"
    for cell, kind in list(kinds.items()):
        # The lighter squares of a checkered field are not gray blocks.
        if (kind == "garbage" and cell not in skip and 0 <= cell[1] < ROWS
                and features[cell]["center"] < faint and features[cell]["strong"] < 0.10
                and features[cell]["fill"] < 0.97):
            kinds[cell] = "empty"


def _find_embedded_ghost(active_piece, active_full, solid, kinds, features):
    """Find a dark filler ghost that looks like garbage but sits at the active piece's landing.

    A flat-skin ghost can be a dark neutral tetromino.  The candidate must match the active
    shape at its landing, float above the stack with at most one contact, and carry the
    translucent skin tint rather than the opaque equal-channel gray of garbage.
    """
    if active_piece is None or not active_full:
        return set()
    garbage = {cell for cell, kind in kinds.items()
               if kind == "garbage" and 0 <= cell[1] < ROWS}
    if not garbage:
        return set()
    locked_all = solid - active_full
    for drop in range(ROWS):
        candidate = {(c, r - drop) for c, r in active_full}
        if any(not 0 <= r < ROWS for _, r in candidate):
            continue
        if not candidate <= garbage:
            continue
        if _project_ghost(active_piece, active_full, locked_all - candidate) != candidate:
            continue
        # A ghost floats above the stack, so it has at most one stack contact, and its
        # translucent/outlined fill has more cell texture than a flat opaque garbage block.
        contacts = 0
        for c, r in candidate:
            for nc, nr in ((c - 1, r), (c + 1, r), (c, r - 1), (c, r + 1)):
                if (nc, nr) not in candidate and (nc, nr) in solid:
                    contacts += 1
        if contacts > 1:
            continue
        if float(np.mean([features[cell]["center"] for cell in candidate])) >= 60.0:
            continue
        # Pure equal-channel gray is the opaque garbage layer; a translucent dark ghost
        # blends with the skin tint and is not perfectly channel-neutral.
        if any(float(np.ptp(features[cell]["color"])) < 1.0 for cell in candidate):
            continue
        return candidate
    return set()


def _board_background_level(features):
    """Median centre brightness of the board's low-contrast neutral background cells.

    A translucent playfield panel over decorative scenery has many low-contrast neutral cells
    whose brightness is the panel background.  Returns None when no such background population
    exists (for example pure-black or bright-panel clients), so their own rules stay unchanged.
    """
    samples = []
    dark = unlit = 0
    for (column, row), feature in features.items():
        if not (0 <= row < ROWS) or feature is None:
            continue
        dark += feature["center"] < 8.0 and feature["fill"] <= 0.40
        unlit += feature["center"] <= 18.0 and feature["fill"] <= 0.40
        if (feature["strong"] < 0.12 and feature["colored"] < 0.10
                and feature["fill"] > 0.40):
            samples.append(feature["center"])
    if len(samples) < 16:
        return None
    if dark > len(samples):
        # The playfield is plain dark; the gray cells drawn on it are blocks, not its background.
        return None
    level = float(np.median(samples))
    if level > GARBAGE_CENTRE and unlit > len(samples):
        # The same for a field that is unlit but not quite black.  A glow just above the unlit
        # level is still background; only a clearly lighter gray is a drawn block.
        return None
    if not 8.0 <= level <= 80.0:
        return None
    return level


def _find_translucent_ghost(active_piece, active_full, solid, features, background):
    """Find a translucent neutral ghost drawn at the active piece's landing cells.

    The landing is the active shape projected onto the opaque locked cells only: low-contrast
    background and translucent ghost fill are not obstructions.  The projected cells must then
    carry the brighter translucent fill on every cell.
    """
    if background is None or active_piece is None or not active_full:
        return set()
    opaque = set()
    for cell in solid:
        feature = features.get(cell)
        if feature is None:
            continue
        if feature["center"] >= background + 65.0 and feature["center_std"] < 30.0:
            opaque.add(cell)
    candidate = _project_ghost(active_piece, active_full, opaque - active_full)
    if candidate == active_full:
        return set()
    if any(not 0 <= r < ROWS for _, r in candidate):
        return set()
    hits = 0
    covered = 0
    for cell in candidate:
        if cell in active_full:
            hits += 1  # the active piece hides this ghost cell
            continue
        feature = features.get(cell)
        if feature is None:
            continue
        if _is_translucent_ghost(feature, background):
            hits += 1
        elif feature["fill"] > 0.85 and feature["center_std"] > 20.0:
            # A bright particle streak or HUD ornament can cover one ghost cell.
            covered += 1
    if hits + covered == len(candidate) and covered <= 1 and hits >= 3:
        return candidate
    return set()


def _class_margin(feature):
    """Distance of one cell's features from the nearest core classification gate."""
    distances = (
        abs(feature["fill"] - SOLID_FILL), abs(feature["colored"] - SOLID_COLOR),
        abs(feature["fill"] - GARBAGE_FILL), abs(feature["strong"] - 0.50),
        abs(feature["strong"] - GARBAGE_STRONG), abs(feature["fill"] - GARBAGE_STRONG_FILL),
        abs(feature["center"] - GARBAGE_CENTRE) / 100.0,
        abs(feature["center"] - GHOST_CENTRE) / 100.0,
        abs(feature["center"] - 150.0) / 100.0, abs(feature["center"] - 100.0) / 100.0,
        abs(feature["center_std"] - 18.0) / 20.0, abs(feature["center_std"] - 12.0) / 20.0,
        abs(feature["center_std"] - 10.0) / 20.0, abs(feature["edge_bright"] - EDGE_BRIGHT),
        abs(feature["edge_bright"] - 0.25), abs(feature["top_fill"] - GARBAGE_TOP_FILL),
        abs(feature.get("neutral", 0.0) - NEUTRAL_GARBAGE),
        abs(feature.get("neutral", 0.0) - 0.50), abs(feature["colored"] - 0.45) / 2.0,
        abs(feature.get("grayish", 0.0) - 0.80),
    )
    return float(min(distances))


def _grid_diagnostics(array, lattice):
    """Measurable frame-strength and compression/blur diagnostics around a lattice."""
    memo = _planes(array).memo
    if ("grid", lattice) not in memo:
        memo[("grid", lattice)] = _measure_grid_diagnostics(array, lattice)
    return memo[("grid", lattice)]


def _measure_grid_diagnostics(array, lattice):
    height, width, _ = array.shape
    planes = _planes(array)
    gray, dx, dy = planes.lum, planes.dx, planes.dy
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    step_x = max(1.0, abs(ux))
    step_y = max(1.0, abs(vy))
    left = ox
    right = ox + COLUMNS * ux
    bottom = oy
    top = oy + ROWS * vy
    x0, x1 = sorted((max(0.0, min(float(width - 1), left)), max(0.0, min(float(width - 1), right))))
    y0, y1 = sorted((max(0.0, min(float(height - 1), top)), max(0.0, min(float(height - 1), bottom))))

    def vline(x, ya, yb):
        if yb <= ya or x < 0 or x >= width:
            return 0.0
        lo, hi = max(0, int(ya)), min(height, int(yb))
        if hi <= lo:
            return 0.0
        band = dx[lo:hi, max(0, int(round(x)) - 2):min(width, int(round(x)) + 3)]
        return float((band.max(1) > EDGE_THRESHOLD).mean()) if band.size else 0.0

    def hline(y, xa, xb):
        if xb <= xa or y < 0 or y >= height:
            return 0.0
        lo, hi = max(0, int(xa)), min(width, int(xb))
        if hi <= lo:
            return 0.0
        band = dy[max(0, int(round(y)) - 2):min(height, int(round(y)) + 3), lo:hi]
        return float((band.max(0) > EDGE_THRESHOLD).mean()) if band.size else 0.0

    internal_vertical = [vline(left + k * ux, top, bottom) for k in range(1, COLUMNS)]
    internal_horizontal = [hline(bottom - k * step_y, left, right) for k in range(1, ROWS)]
    grid_support = float(np.mean(internal_vertical + internal_horizontal)) if internal_vertical else 0.0
    side_support = [vline(left, top, bottom), vline(right, top, bottom),
                    hline(bottom, left, right), hline(top, left, right)]
    frame_support_min = float(min(side_support))
    opposing_edge_ratio = float(min(side_support) / max(1e-6, max(side_support)))
    # Block-boundary discontinuity ratio: JPEG quantisation creates 8x8 block steps.
    if height > 16 and width > 16:
        boundary_x = dx[:, 7::8].mean()
        other_x = np.delete(dx[:, :dx.shape[1]], np.s_[7::8], axis=1).mean()
        boundary_y = dy[7::8, :].mean()
        other_y = np.delete(dy[:dy.shape[0], :], np.s_[7::8], axis=0).mean()
        blockiness = float((boundary_x / max(other_x, 1e-3) + boundary_y / max(other_y, 1e-3)) / 2.0)
    else:
        blockiness = 1.0
    roi = gray[max(0, int(y0)):min(height, int(y1) + 1), max(0, int(x0)):min(width, int(x1) + 1)]
    if roi.size > 4:
        sharpness = float(np.abs(np.diff(roi, axis=0)).mean() + np.abs(np.diff(roi, axis=1)).mean())
    else:
        sharpness = 0.0
    return {
        "grid_support": grid_support,
        "frame_support_min": frame_support_min,
        "opposing_edge_ratio": opposing_edge_ratio,
        "blockiness": blockiness,
        "board_sharpness": sharpness,
    }


def _perspective_diagnostics(work, lattice):
    """Line-slope residual and rectilinearity around a lattice (perspective detector)."""
    height, width, _ = work.shape
    planes = _planes(work)
    dx, dy = planes.dx, planes.dy
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    step_x = max(1.0, abs(ux))
    step_y = max(1.0, abs(vy))

    def best_offset(edges, position, r, band_mean):
        """Offset within `r` lines of `position` whose three-line band has the strongest edge.

        One sharp edge gives several bands the same strength.  Those near ties are measured again
        by `band_mean`, in the arithmetic the confidence model was calibrated with.
        """
        size = len(edges)
        first = max(0, int(round(position - r)) - 1)
        totals = edges[first:min(size, int(round(position + r)) + 2)].mean(1, dtype=np.float64).tolist()
        scores = []
        for off in range(-r, r + 1):
            line = int(round(position + off))
            start, stop = max(0, line - 1), min(size, line + 2)
            band = totals[start - first:max(0, stop - first)]
            if band:
                scores.append((sum(band) / len(band), off, start, stop))
        floor = max(score[0] for score in scores) * (1.0 - 1e-4) - 1e-6
        best, best_off = -1.0, 0
        for score, off, start, stop in scores:
            if score >= floor:
                score = band_mean(start, stop)
                if score > best:
                    best, best_off = score, off
        return best_off, best

    def h_offset(xa, xb, y):
        lo, hi = int(max(0, round(min(xa, xb)))), int(min(width, round(max(xa, xb))))
        if hi <= lo or not (0 <= y < height):
            return None
        return best_offset(dy[:, lo:hi], y, max(2, int(round(0.35 * step_y))),
                           lambda start, stop: float(dy[start:stop, lo:hi].mean()))

    def v_offset(x, ya, yb):
        lo, hi = int(max(0, round(min(ya, yb)))), int(min(height, round(max(ya, yb))))
        if hi <= lo or not (0 <= x < width):
            return None
        return best_offset(dx[lo:hi].T, x, max(2, int(round(0.35 * step_x))),
                           lambda start, stop: float(dx[lo:hi, start:stop].mean()))

    left, right = ox, ox + COLUMNS * ux
    top, bottom = oy + ROWS * vy, oy
    residuals = []
    for k in range(1, ROWS):
        y = oy + k * vy
        a = h_offset(left, left + 0.30 * (right - left), y)
        b = h_offset(left + 0.70 * (right - left), right, y)
        if a is not None and b is not None:
            residuals.append(abs(b[0] - a[0]) / step_y)
    for j in range(1, COLUMNS):
        x = ox + j * ux
        a = v_offset(x, top, top + 0.30 * (bottom - top))
        b = v_offset(x, top + 0.70 * (bottom - top), bottom)
        if a is not None and b is not None:
            residuals.append(abs(b[0] - a[0]) / step_x)
    if not residuals:
        return {"perspective_residual_median": 0.0, "perspective_residual_p90": 0.0,
                "rectilinearity": 1.0}
    values = np.asarray(residuals, dtype=float)
    return {
        "perspective_residual_median": float(np.median(values)),
        "perspective_residual_p90": float(np.percentile(values, 90)),
        "rectilinearity": float((values <= 0.06).mean()),
    }


def _confidence_features(array, work, lattice, kinds, features, queue_pieces, hold_piece,
                        active_piece, ghost_piece, board_only, skew_metrics, lattice_confidence):
    """Measurable frame properties used only by the calibrated confidence signal."""
    height, width, _ = work.shape
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    pitch_x = max(1e-3, abs(ux))
    pitch_y = max(1e-3, abs(vy))
    pitch = math.sqrt(max(1e-6, abs(ux * vy - uy * vx)))
    right = ox + COLUMNS * ux
    top = oy + ROWS * vy
    left_margin = ox / pitch_x
    right_margin = (width - right) / pitch_x
    bottom_margin = (height - oy) / pitch_y
    top_margin = top / pitch_y
    corners = [(ox, oy), (right, oy), (ox, top), (right, top)]
    outside = sum(1 for x, y in corners if x < -0.5 or x > width + 0.5 or y < -0.5 or y > height + 0.5)
    diag = _grid_diagnostics(work, lattice)
    perspective = _perspective_diagnostics(work, lattice)
    planes = _planes(work)
    # Panel-side texture and style margins: a uniform border/padding has a low spread.
    def side_metrics(xa, xb):
        xa, xb = int(max(0, round(xa))), int(min(width, round(xb)))
        ya, yb = int(max(0, round(min(top, oy)))), int(min(height, round(max(top, oy))))
        if xb <= xa or yb <= ya:
            return 0.0, 0.0, 0.0, 0.0
        gray = planes.lum[ya:yb, xa:xb].copy()
        med = float(np.median(gray))
        p10, p90 = np.percentile(gray, (10, 90))
        ink = float((np.abs(gray - med) > 25.0).mean())
        saturation = float((planes.mx[ya:yb, xa:xb] - planes.mn[ya:yb, xa:xb]).mean())
        return float(gray.std()), ink, float(p90 - p10), saturation
    side_left_std, left_panel_ink, left_panel_contrast, left_panel_sat = side_metrics(0, ox - 0.5 * pitch_x)
    side_right_std, right_panel_ink, right_panel_contrast, right_panel_sat = side_metrics(right + 0.5 * pitch_x, width)
    visible_cells = [(cell, f) for cell, f in features.items() if cell[1] < ROWS]
    visible = [f for cell, f in visible_cells]
    margins = [_class_margin(f) for f in visible]
    cell_margin = min(margins, default=0.0)
    kind_of = {cell: _classify(f) for cell, f in visible_cells}
    mean_cell_margin = float(np.mean(margins)) if margins else 0.0
    cell_margin_p10 = float(np.percentile(margins, 10)) if margins else 0.0
    empty_colored = [f["colored"] for cell, f in visible_cells if kind_of[cell] == "empty"]
    occupied_colored = [f["colored"] for cell, f in visible_cells if kind_of[cell] in ("colored", "garbage", "ghost")]
    empty_fill = [f["fill"] for cell, f in visible_cells if kind_of[cell] == "empty"]
    occupied_fill = [f["fill"] for cell, f in visible_cells if kind_of[cell] in ("colored", "garbage", "ghost")]
    color_separation = ((float(np.percentile(occupied_colored, 10)) - float(np.percentile(empty_colored, 90)))
                        if empty_colored and occupied_colored else 0.0)
    fill_separation = ((float(np.percentile(occupied_fill, 10)) - float(np.percentile(empty_fill, 90)))
                       if empty_fill and occupied_fill else 0.0)
    occupied = [f for cell, f in features.items()
                if cell[1] < ROWS and (kind_of[cell] in ("colored", "garbage", "ghost")
                                       or f["fill"] > 0.35 or f["colored"] > 0.12)]
    occupied_margin = min((margin for (cell, f), margin in zip(visible_cells, margins)
                           if kind_of[cell] in ("colored", "garbage", "ghost")
                           or f["fill"] > 0.35 or f["colored"] > 0.12), default=1.0)
    cell_texture = float(np.median([f["center_std"] for f in visible])) if visible else 0.0
    occupied_texture = (float(np.median([f["center_std"] for f in occupied])) if occupied else 0.0)
    occupied_texture_p10 = (float(np.percentile([f["center_std"] for f in occupied], 10)) if occupied else 0.0)
    occupied_flat_fraction = (float(np.mean([f["center_std"] < 2.5 for f in occupied])) if occupied else 0.0)
    flat_cells = {cell for cell, f in visible_cells if f["center_std"] < 3.0 and f["fill"] > 0.45}
    def largest_component(cells):
        remaining = set(cells); largest = 0
        while remaining:
            seed = remaining.pop(); stack = [seed]; size = 0
            while stack:
                c, r = stack.pop(); size += 1
                for nb in ((c - 1, r), (c + 1, r), (c, r - 1), (c, r + 1)):
                    if nb in remaining:
                        remaining.remove(nb); stack.append(nb)
            largest = max(largest, size)
        return largest
    largest_flat = largest_component(flat_cells)
    uniform_patch_fraction = float(largest_flat) / max(1, len(visible_cells))
    background_features = [f for cell, f in visible_cells if kind_of[cell] == "empty"]
    background_color = (np.median(np.asarray([f["color"] for f in background_features], dtype=float), axis=0)
                        if background_features else np.median(np.asarray([f["color"] for f in features.values()], dtype=float), axis=0))
    contrast_cells = set()
    for cell, f in visible_cells:
        if f["center_std"] < 6.0 and f["fill"] > 0.35:
            if float(np.linalg.norm(np.asarray(f["color"], dtype=float) - background_color)) > 25.0:
                contrast_cells.add(cell)
    contrast_patch_fraction = float(largest_component(contrast_cells)) / max(1, len(visible_cells))
    contrast_cell_fraction = float(len(contrast_cells)) / max(1, len(visible_cells))
    occupied_cells = {cell: np.asarray(f["color"], dtype=float) for cell, f in visible_cells
                      if kind_of[cell] in ("colored", "garbage", "ghost")}
    dominant_fraction, dominant_patch = 0.0, 0
    if occupied_cells:
        cells_for_patch = set(occupied_cells)
        while cells_for_patch:
            seed_cell = cells_for_patch.pop()
            seed_color = occupied_cells[seed_cell]
            stack = [seed_cell]
            size = 1
            while stack:
                c, r = stack.pop()
                for nb in ((c - 1, r), (c + 1, r), (c, r - 1), (c, r + 1)):
                    if nb in cells_for_patch and float(np.linalg.norm(occupied_cells[nb] - seed_color)) <= 35.0:
                        cells_for_patch.remove(nb); stack.append(nb); size += 1
            dominant_patch = max(dominant_patch, size)
        for seed_color in occupied_cells.values():
            count = sum(1 for color in occupied_cells.values()
                        if float(np.linalg.norm(color - seed_color)) <= 35.0)
            dominant_fraction = max(dominant_fraction, count / max(1, len(visible_cells)))
    dominant_patch_fraction = float(dominant_patch) / max(1, len(visible_cells))
    solid = [f for cell, f in features.items()
             if cell[1] < ROWS and kind_of[cell] == "colored"]
    solid_color_margin = (float(np.percentile([min(f["fill"] - SOLID_FILL,
                                                    f["colored"] - SOLID_COLOR) for f in solid], 10))
                          if solid else 0.0)
    ghost = [f for cell, f in features.items()
             if cell[1] < ROWS and kind_of[cell] == "ghost"]
    ghost_margin = (float(np.percentile([f["center_std"] for f in ghost], 10)) if ghost else 0.0)
    partial_cells = sum(1 for cell, f in features.items()
                        if cell[1] < ROWS and _is_partial_colored(f) and kind_of[cell] != "colored")
    partial_fraction = float(partial_cells) / max(1, len(visible))
    # Long edges that do not follow the cell lattice indicate an overlay, perspective warp or
    # non-grid UI mark crossing the board; ordinary minos and grid lines lie on grid lines.
    gray = planes.lum
    bx0, bx1 = sorted((max(0, int(round(min(ox, right)))), min(work.shape[1] - 1, int(round(max(ox, right))))))
    by0, by1 = sorted((max(0, int(round(min(oy, top)))), min(work.shape[0] - 1, int(round(max(oy, top))))))
    offgrid = total = 0
    offgrid_run_max = 0.0
    offgrid_long_runs = 0
    if bx1 > bx0 and by1 > by0:
        strong_x = np.abs(np.diff(gray[by0:by1 + 1, bx0:bx1 + 1], axis=1)) > EDGE_THRESHOLD
        strong_y = np.abs(np.diff(gray[by0:by1 + 1, bx0:bx1 + 1], axis=0)) > EDGE_THRESHOLD
        total = int(strong_x.sum() + strong_y.sum())
        if total:
            xs = np.arange(bx0, bx1)
            ys = np.arange(by0, by1)
            grid_x = ox + np.arange(COLUMNS + 1) * ux
            grid_y = oy + np.arange(ROWS + 1) * vy
            dist_x = np.min(np.abs(xs[:, None] - grid_x[None, :]), axis=1)
            dist_y = np.min(np.abs(ys[:, None] - grid_y[None, :]), axis=1)
            mask_x = strong_x & (dist_x > 0.22 * pitch_x)[None, :]
            mask_y = strong_y & (dist_y > 0.22 * pitch_y)[:, None]
            offgrid = int(mask_x.sum() + mask_y.sum())
            for mask, step in ((mask_x.T, pitch_y), (mask_y, pitch_x)):
                for line in mask:
                    if not line.any():
                        continue
                    pads = np.r_[False, line, False]
                    edges = np.flatnonzero(pads[1:] != pads[:-1])
                    for start, stop in zip(edges[0::2], edges[1::2]):
                        cells = float(stop - start) / step
                        offgrid_run_max = max(offgrid_run_max, cells)
                        if cells >= 0.8:
                            offgrid_long_runs += 1
    offgrid_fraction = float(offgrid) / max(1, total)
    offgrid_density = float(offgrid) / max(1, (bx1 - bx0 + 1) * (by1 - by0 + 1))
    queue_missing = float((not board_only) and right_margin >= 1.2 and len(queue_pieces) == 0)
    return {
        "pitch_px": float(pitch),
        "rotation_abs_deg": float(abs(skew_metrics["raw_angle"])),
        "rotation_peak_ratio": float(skew_metrics["peak_ratio"]),
        "rotation_clamped": float(skew_metrics["clamped"]),
        "lattice_confidence": float(lattice_confidence),
        "grid_support": float(diag["grid_support"]),
        "frame_support_min": float(diag["frame_support_min"]),
        "opposing_edge_ratio": float(diag["opposing_edge_ratio"]),
        "perspective_residual_median": float(perspective["perspective_residual_median"]),
        "perspective_residual_p90": float(perspective["perspective_residual_p90"]),
        "rectilinearity": float(perspective["rectilinearity"]),
        "blockiness": float(diag["blockiness"]),
        "board_sharpness": float(diag["board_sharpness"]),
        "cell_texture": float(cell_texture),
        "occupied_texture": float(occupied_texture),
        "occupied_texture_p10": float(occupied_texture_p10),
        "occupied_flat_fraction": float(occupied_flat_fraction),
        "uniform_patch_fraction": float(uniform_patch_fraction),
        "contrast_patch_fraction": float(contrast_patch_fraction),
        "contrast_cell_fraction": float(contrast_cell_fraction),
        "dominant_patch_fraction": float(dominant_patch_fraction),
        "dominant_color_fraction": float(dominant_fraction),
        "min_cell_margin": float(cell_margin),
        "mean_cell_margin": float(mean_cell_margin),
        "cell_margin_p10": float(cell_margin_p10),
        "occupied_margin": float(occupied_margin),
        "color_separation": float(color_separation),
        "fill_separation": float(fill_separation),
        "partial_fraction": float(partial_fraction),
        "offgrid_edge_fraction": float(offgrid_fraction),
        "offgrid_edge_density": float(offgrid_density),
        "offgrid_run_max_cells": float(offgrid_run_max),
        "offgrid_long_runs": float(offgrid_long_runs),
        "solid_color_margin": float(solid_color_margin),
        "ghost_center_spread": float(ghost_margin),
        "crop_margin_cells": float(min(left_margin, right_margin, top_margin, bottom_margin)),
        "left_room_cells": float(left_margin),
        "right_room_cells": float(right_margin),
        "board_outside_corners": float(outside),
        "right_side_std": float(side_right_std),
        "left_side_std": float(side_left_std),
        "left_panel_ink_fraction": float(left_panel_ink),
        "right_panel_ink_fraction": float(right_panel_ink),
        "left_panel_contrast": float(left_panel_contrast),
        "right_panel_contrast": float(right_panel_contrast),
        "left_panel_saturation": float(left_panel_sat),
        "right_panel_saturation": float(right_panel_sat),
        "queue_len": float(len(queue_pieces)),
        "hold_present": float(hold_piece != "empty"),
        "board_only": float(bool(board_only)),
        "queue_missing": float(queue_missing),
        "active_present": float(active_piece is not None),
        "ghost_present": float(ghost_piece is not None),
        "ghost_without_active": float(ghost_piece is not None and active_piece is None),
    }


def _flat_pixel_components(mask):
    """Connected components of a boolean pixel mask, returned as bounding boxes and pixel runs."""
    components = {}
    for y, start, end, root in zip(*(part.tolist() for part in _label_runs(mask))):
        entry = components.setdefault(root, {"area": 0, "runs": []})
        entry["area"] += end - start
        entry["runs"].append((y, start, end))
    for entry in components.values():
        entry["x0"] = min(start for _, start, _ in entry["runs"])
        entry["x1"] = max(end for _, _, end in entry["runs"])
        entry["y0"] = min(y for y, _, _ in entry["runs"])
        entry["y1"] = max(y for y, _, _ in entry["runs"]) + 1
    return components


def _find_blended_ghost(active_piece, active_full, solid, features, background):
    """A ghost drawn as the active piece's colour laid thinly over the field.

    Each cell is then a flat mix of the two colours.  Mixing alone does not separate it from a
    darker locked block of the same piece, so the mixed cells must also be exactly where the
    piece lands once they are taken away.
    """
    if active_piece is None or not active_full or background is None:
        return set()
    active = [features[cell]["color"] for cell in active_full if cell in features]
    if len(active) < 3:
        return set()
    piece = np.median(np.stack(active), axis=0).astype(np.float64)
    field = np.asarray(background, dtype=np.float64)
    reach = piece - field
    if float(np.linalg.norm(reach)) < 90.0:
        return set()
    mixed = {}
    for cell in solid - set(active_full):
        feature = features.get(cell)
        if feature is None or feature["fill"] < 0.90 or feature["center_std"] > 6.0:
            continue
        color = np.asarray(feature["color"], dtype=np.float64)
        share = float((color - field).dot(reach) / reach.dot(reach))
        if (GHOST_BLEND_MIN <= share <= GHOST_BLEND_MAX
                and float(np.linalg.norm(color - field - share * reach)) <= GHOST_BLEND_ERROR):
            mixed[cell] = color
    landing = _project_ghost(active_piece, active_full, solid - set(active_full) - set(mixed))
    visible = landing - set(active_full)
    if not visible or not visible <= set(mixed) or len(visible) < 2:
        return set()
    tones = np.stack([mixed[cell] for cell in visible])
    if float(np.ptp(tones, axis=0).max()) > 8.0:
        return set()
    return set(landing)


def _overlay_cell_mask(work, lattice, features):
    """Cells whose centres lie inside a large flat region with off-grid borders, and its box.

    The box is (x0, y0, x1, y1) for a rectangular cover and None for any other shape.
    """
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    pitch = abs(ux)
    cell_area = pitch * abs(vy)
    if pitch < 6.0 or cell_area < 40.0:
        return set(), None
    flat = []
    colors = {}
    for row in range(ROWS):
        for column in range(COLUMNS):
            feature = features.get((column, row))
            if feature is None:
                continue
            if feature["center_std"] < 1.5 and feature["fill"] > 0.97:
                flat.append((column, row))
                colors[(column, row)] = np.asarray(feature["color"], dtype=float)
    if len(flat) < 6:
        return set(), None
    empty_colors = [colors[cell] for cell in flat if _classify(features[cell]) == "empty"]
    background = np.median(empty_colors, axis=0) if empty_colors else None
    flat_set = set(flat)
    seen = set()
    groups = []
    for seed in flat:
        if seed in seen:
            continue
        stack = [seed]
        seen.add(seed)
        group = []
        while stack:
            cell = stack.pop()
            group.append(cell)
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbor = (cell[0] + dc, cell[1] + dr)
                if (neighbor in flat_set and neighbor not in seen
                        and float(np.linalg.norm(colors[neighbor] - colors[cell])) < 10.0):
                    seen.add(neighbor)
                    stack.append(neighbor)
        groups.append(group)
    x_lines = ox + np.arange(COLUMNS + 1) * ux
    y_lines = oy + np.arange(ROWS + 1) * vy
    bx0 = int(max(0, min(ox, ox + COLUMNS * ux) - pitch))
    bx1 = int(min(work.shape[1], max(ox, ox + COLUMNS * ux) + pitch))
    by0 = int(max(0, min(oy, oy + ROWS * vy) - pitch))
    by1 = int(min(work.shape[0], max(oy, oy + ROWS * vy) + pitch))
    if bx1 <= bx0 or by1 <= by0:
        return set(), None
    best = None
    for group in groups:
        if len(group) < 6:
            continue
        color = np.median([colors[cell] for cell in group], axis=0)
        if background is not None:
            distance = float(np.linalg.norm(color - background))
            if distance < 18.0:
                continue
        else:
            distance = 99.0
        tolerance = min(36.0, max(16.0, 0.9 * distance))
        sub_mask = np.linalg.norm(work[by0:by1, bx0:bx1] - color, axis=2) < tolerance
        components = _flat_pixel_components(sub_mask)
        column, row = group[0]
        seed_x = ox + (column + 0.5) * ux - bx0
        seed_y = oy + (row + 0.5) * vy - by0
        for entry in components.values():
            if not (entry["x0"] <= seed_x < entry["x1"] and entry["y0"] <= seed_y < entry["y1"]):
                continue
            area = entry["area"]
            box_w = entry["x1"] - entry["x0"]
            box_h = entry["y1"] - entry["y0"]
            if area < 22.0 * cell_area or box_w < 2.0 * pitch or box_h < 2.0 * abs(vy):
                continue
            x0 = entry["x0"] + bx0
            x1 = entry["x1"] + bx0
            y0 = entry["y0"] + by0
            y1 = entry["y1"] + by0
            off_grid = 0
            for x_edge in (x0, x1):
                if float(np.min(np.abs(x_edge - x_lines))) / pitch > 0.15:
                    off_grid += 1
            for y_edge in (y0, y1):
                if float(np.min(np.abs(y_edge - y_lines))) / abs(vy) > 0.15:
                    off_grid += 1
            if off_grid < 2:
                continue
            if best is None or area > best[0]:
                best = (area, entry)
    if best is None:
        return set(), None
    entry = best[1]
    box_w = entry["x1"] - entry["x0"]
    box_h = entry["y1"] - entry["y0"]
    rectangular = box_w > 0 and box_h > 0 and entry["area"] / float(box_w * box_h) > 0.88
    marked = set()
    for row in range(ROWS):
        for column in range(COLUMNS):
            center_x = int(round(ox + (column + 0.5) * ux)) - bx0
            center_y = int(round(oy + (row + 0.5) * vy)) - by0
            if not (0 <= center_y < by1 - by0 and 0 <= center_x < bx1 - bx0):
                continue
            margin = max(1.0, 0.08 * pitch)
            if rectangular:
                if (entry["x0"] - margin <= center_x < entry["x1"] + margin
                        and entry["y0"] - margin <= center_y < entry["y1"] + margin):
                    marked.add((column, row))
                continue
            hit = False
            for dy in (-int(round(margin)), 0, int(round(margin))):
                yy = center_y + dy
                if yy < 0 or yy >= by1 - by0:
                    continue
                for dx in (-int(round(margin)), 0, int(round(margin))):
                    xx = center_x + dx
                    if xx < 0 or xx >= bx1 - bx0:
                        continue
                    for y, start, end in entry["runs"]:
                        if y == yy and start <= xx < end:
                            marked.add((column, row))
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    break
    box = (entry["x0"] + bx0, entry["y0"] + by0, entry["x1"] + bx0, entry["y1"] + by0)
    return marked, box if rectangular else None


def _visible_part(work, lattice, box, column, row):
    """Features of a cell measured without the pixels of a cover that reaches into it, or None.

    None means that the cover does not reach the measured part of the cell, or hides most of it.
    """
    x0, y0, x1, y1 = (int(round(value)) for value in _cell_box(lattice, column, row))
    edge = 2  # the cover's own outline and its soft edge
    left, top, right, bottom = box[0] - edge, box[1] - edge, box[2] + edge, box[3] + edge
    if x0 >= right or x1 + 1 <= left or y0 >= bottom or y1 + 1 <= top:
        return None
    visible = np.ones(work.shape[:2], dtype=bool)
    visible[max(0, top):bottom, max(0, left):right] = False
    patch = visible[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
    if patch.size == 0 or float(patch.mean()) < 0.25:
        return None
    return _features(work, lattice, column, row, valid_mask=visible)


def _stroke_mask(work, lattice):
    """Pixels of numbers and letters lying over the board, or None when there are none.

    A counter or caption is written in white, or in black with a white outline.  Its white shape is
    a few cells large at most, misses the grid lines, and covers a small part of its own box.  Black
    ink is what that shape shuts in, and a rim round the shape is its soft edge or its dark outline.
    """
    height, width, _ = work.shape
    pitch_x, pitch_y = abs(lattice.u[0]), abs(lattice.v[1])
    left, floor = lattice.origin
    if min(pitch_x, pitch_y) < STROKE_MIN_PITCH:
        return None
    margin = 2.0
    x0, x1 = int(max(0, left - margin * pitch_x)), int(min(width, left + (COLUMNS + margin) * pitch_x))
    y0, y1 = int(max(0, floor - ROWS * pitch_y)), int(min(height, floor + margin * pitch_y))
    if x1 - x0 < COLUMNS or y1 - y0 < ROWS:
        return None
    planes = _planes(work)
    lum, mx, mn = (plane[y0:y1, x0:x1] for plane in (planes.lum, planes.mx, planes.mn))
    white = (mn > STROKE_WHITE) & (mx - mn <= 30.0)
    if not white.any():
        return None
    rows, starts, ends, label = _label_runs(white)
    mask = None
    rim = max(1, int(round(STROKE_RIM * pitch_y)))
    order = np.argsort(label, kind="stable")
    split = np.flatnonzero(np.r_[True, np.diff(label[order]) != 0])
    lefts, rights = np.minimum.reduceat(starts[order], split), np.maximum.reduceat(ends[order], split)
    tops, bottoms = np.minimum.reduceat(rows[order], split), np.maximum.reduceat(rows[order], split) + 1
    areas = np.add.reduceat((ends - starts)[order], split)
    wide, tall = (rights - lefts) / pitch_x, (bottoms - tops) / pitch_y
    sized = ((tall >= 0.7) & (tall <= 5.0) & (wide >= 0.15) & (wide <= 5.0)
             & ((areas <= 0.60 * (rights - lefts) * (bottoms - tops)) | (wide <= 0.6)))
    sides = np.stack(((lefts + x0 - left) / pitch_x, (rights + x0 - left) / pitch_x,
                      (floor - tops - y0) / pitch_y, (floor - bottoms - y0) / pitch_y))
    loose = sized & ((np.abs(sides - np.round(sides)) > 0.14).sum(0) >= 2)
    # A digit can happen to fit the grid; its neighbour in the same number does not.
    apart = np.maximum(lefts[:, None] - rights, lefts - rights[:, None]) / pitch_x
    beside = ((np.abs(tall[:, None] - tall) <= 0.2 * np.maximum(tall[:, None], tall)) & (apart < 0.6)
              & (np.abs((tops + bottoms)[:, None] - (tops + bottoms)) / (2.0 * pitch_y) < 0.6))
    for index in np.flatnonzero(sized & (beside & loose).any(1)):
        bx0, bx1, by0, by1 = (int(v[index]) for v in (lefts, rights, tops, bottoms))
        members = order[split[index]:split[index + 1] if index + 1 < len(split) else len(order)]
        shape = np.zeros((by1 - by0 + 2 * rim + 2, bx1 - bx0 + 2 * rim + 2), dtype=bool)
        for run in members:
            shape[rows[run] - by0 + rim + 1, starts[run] - bx0 + rim + 1:ends[run] - bx0 + rim + 1] = True
        # Dark ink: the dark and white regions that the white shape shuts off from the outside.
        inner = np.zeros_like(shape)
        ry0, rx0 = by0 - rim - 1, bx0 - rim - 1
        sy0, sx0, sy1, sx1 = max(0, ry0), max(0, rx0), min(y1 - y0, by1 + rim + 1), min(x1 - x0, bx1 + rim + 1)
        window = (slice(sy0 - ry0, sy1 - ry0), slice(sx0 - rx0, sx1 - rx0))
        dark = np.zeros_like(shape)
        dark[window] = lum[sy0:sy1, sx0:sx1] < STROKE_BLACK
        closed = shape.copy()  # a thin outline can break by a pixel
        closed[1:] |= shape[:-1]
        closed[:, 1:] |= shape[:, :-1]
        hrow, hstart, hend, hole = _label_runs(~closed)
        open_runs = ((hrow == 0) | (hrow == shape.shape[0] - 1) | (hstart == 0)
                     | (hend == shape.shape[1]))
        for run in np.flatnonzero(~np.isin(hole, hole[open_runs])):
            inner[hrow[run], hstart[run]:hend[run]] = True
        inked = dark.copy()  # with the loops of an outlined 8
        inked[window] |= white[sy0:sy1, sx0:sx1]
        shape |= inner & inked
        shape = _grow_ink(shape, dark, rim)
        if mask is None:
            mask = np.zeros((height, width), dtype=bool)
        mask[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] |= shape[window]
    return mask


def _word_mask(work, lattice):
    """Pixels of coloured words with a dark outline lying over the board, or None.

    The outline cuts each letter off from the blocks under it.  Letters of a word have one colour
    and one height and stand side by side, off the grid; three such islands are a word.
    """
    height, width, _ = work.shape
    pitch_x, pitch_y = abs(lattice.u[0]), abs(lattice.v[1])
    left, floor = lattice.origin
    if min(pitch_x, pitch_y) < WORD_MIN_PITCH:
        return None
    x0, x1 = int(max(0, left - pitch_x)), int(min(width, left + (COLUMNS + 1.0) * pitch_x))
    y0, y1 = int(max(0, floor - ROWS * pitch_y)), int(min(height, floor + pitch_y))
    if x1 - x0 < COLUMNS or y1 - y0 < ROWS:
        return None
    lum = _planes(work).lum[y0:y1, x0:x1]
    rows, starts, ends, label = _label_runs(lum > WORD_LIT)
    if not len(rows):
        return None
    order = np.argsort(label, kind="stable")
    split = np.flatnonzero(np.r_[True, np.diff(label[order]) != 0])
    lefts, rights = np.minimum.reduceat(starts[order], split), np.maximum.reduceat(ends[order], split)
    tops, bottoms = np.minimum.reduceat(rows[order], split), np.maximum.reduceat(rows[order], split) + 1
    areas = np.add.reduceat((ends - starts)[order], split)
    wide, tall = (rights - lefts) / pitch_x, (bottoms - tops) / pitch_y
    share = areas / ((rights - lefts) * (bottoms - tops))
    # The mark in the middle of a cell belongs to the cell.
    across, up = ((lefts + rights) / 2.0 + x0 - left) / pitch_x, (floor - (tops + bottoms) / 2.0 - y0) / pitch_y
    centred = (np.abs(across % 1.0 - 0.5) < 0.06) & (np.abs(up % 1.0 - 0.5) < 0.06) & (wide <= 1.0)
    found = np.flatnonzero((tall >= 0.45) & (tall <= 3.0) & (wide >= 0.06) & (wide <= 2.5) & ~centred
                           & ((share <= 0.72) | (wide <= 0.4 * tall)))
    if not 3 <= len(found) <= WORD_MOST:
        return None
    limits = np.r_[split, len(order)]
    pixels, colors, even = [], [], []
    for index in found:
        members = order[limits[index]:limits[index + 1]]
        count = ends[members] - starts[members]
        row = np.repeat(rows[members], count)
        column = (np.repeat(starts[members] - np.r_[0, np.cumsum(count)[:-1]], count)
                  + np.arange(int(count.sum())))
        ink = work[row + y0, column + x0]
        color = np.median(ink, axis=0)
        pixels.append((row, column))
        colors.append(color)
        even.append(float((np.abs(ink - color).max(1) <= 32.0).mean()) >= 0.40)
    colors, even = np.stack(colors), np.asarray(even)
    box = [values[found] for values in (lefts, rights, tops, bottoms)]
    high = tall[found]
    gap = np.maximum(box[0][:, None] - box[1], box[0] - box[1][:, None]) / pitch_x
    level = np.abs((box[2] + box[3])[:, None] - (box[2] + box[3])) / (2.0 * pitch_y)
    alike = ((np.linalg.norm(colors[:, None] - colors, axis=2) <= 30.0) & (gap > -0.3) & (gap < 0.6)
             & (level < 0.35) & (np.abs(high[:, None] - high) <= 0.3 * np.maximum(high[:, None], high))
             & even[:, None] & even)
    # Islands on the grid are blocks: a letter has at least two sides off it.
    sides = np.stack(((box[0] + x0 - left) / pitch_x, (box[1] + x0 - left) / pitch_x,
                      (floor - box[2] - y0) / pitch_y, (floor - box[3] - y0) / pitch_y))
    loose = (np.abs(sides - np.round(sides)) > 0.12).sum(0) >= 2
    shape = np.zeros_like(lum, dtype=bool)
    left_over = set(range(len(found)))
    while left_over:
        word, edge = set(), {left_over.pop()}
        while edge:
            letter = edge.pop()
            word.add(letter)
            edge |= {int(other) for other in np.flatnonzero(alike[letter])} - word
        left_over -= word
        if len(word) >= 3 and sum(bool(loose[letter]) for letter in word) >= 0.6 * len(word):
            for letter in word:
                shape[pixels[letter]] = True
    if not shape.any():
        return None
    mask = np.zeros((height, width), dtype=bool)
    mask[y0:y1, x0:x1] = _grow_ink(shape, lum < WORD_LIT, max(1, int(round(STROKE_RIM * pitch_y))))
    return mask


def _grow_ink(shape, dark, rim):
    """A shape with its soft edge, a pixel wide, and the dark outline that goes on past it."""
    for step in range(rim):
        grown = shape.copy()
        grown[1:] |= shape[:-1]
        grown[:-1] |= shape[1:]
        grown[:, 1:] |= shape[:, :-1]
        grown[:, :-1] |= shape[:, 1:]
        shape = grown if step == 0 else shape | (grown & dark)
    return shape


def _look_past_strokes(work, lattice, kinds, features, colors, **how):
    """Judge every cell under a number or letter on the part of it that is still in sight.

    Returns the cells that were judged again and hold a block.
    """
    masks = [mask for mask in (_stroke_mask(work, lattice), _word_mask(work, lattice)) if mask is not None]
    solid = set()
    if not masks:
        return solid
    mask = masks[0] if len(masks) == 1 else masks[0] | masks[1]
    visible = ~mask
    for cell in list(features):
        x0, y0, x1, y1 = (int(round(value)) for value in _cell_box(lattice, *cell))
        patch = visible[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
        if not patch.size or patch.all() or float(patch.mean()) < STROKE_VISIBLE:
            continue
        part = _features(work, lattice, *cell, valid_mask=visible)
        if part is None:
            continue
        kind = _classify(part, **how)
        if kinds[cell] in ("colored", "garbage") and kind == "empty" and part["fill"] > 0.90:
            continue  # the part in sight is lit all over: nothing there says that the cell is open
        features[cell], colors[cell], kinds[cell] = part, part["color"], kind
        if kinds[cell] == "garbage" and part["fill"] < 0.92 and part["center_std"] > 25.0:
            kinds[cell] = "ghost"  # gray beside black: the outline of a landing marker
        if kinds[cell] in ("colored", "garbage"):
            solid.add(cell)
    return solid


def _overlay_present(work, lattice):
    """Detect a large opaque overlay crossing the board from long off-grid edges."""
    gray = _planes(work).lum
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v
    bx0, bx1 = sorted((max(0, int(round(min(ox, ox + COLUMNS * ux)))),
                       min(work.shape[1] - 1, int(round(max(ox, ox + COLUMNS * ux))))))
    by0, by1 = sorted((max(0, int(round(min(oy, oy + ROWS * vy)))),
                       min(work.shape[0] - 1, int(round(max(oy, oy + ROWS * vy))))))
    if bx1 <= bx0 or by1 <= by0:
        return False
    strong_x = np.abs(np.diff(gray[by0:by1 + 1, bx0:bx1 + 1], axis=1)) > EDGE_THRESHOLD
    strong_y = np.abs(np.diff(gray[by0:by1 + 1, bx0:bx1 + 1], axis=0)) > EDGE_THRESHOLD
    total = int(strong_x.sum() + strong_y.sum())
    if not total:
        return False
    xs = np.arange(bx0, bx1)
    ys = np.arange(by0, by1)
    grid_x = ox + np.arange(COLUMNS + 1) * ux
    grid_y = oy + np.arange(ROWS + 1) * vy
    dist_x = np.min(np.abs(xs[:, None] - grid_x[None, :]), axis=1)
    dist_y = np.min(np.abs(ys[:, None] - grid_y[None, :]), axis=1)
    pitch_x, pitch_y = abs(ux), abs(vy)
    mask_x = strong_x & (dist_x > 0.22 * pitch_x)[None, :]
    mask_y = strong_y & (dist_y > 0.22 * pitch_y)[:, None]
    offgrid = int(mask_x.sum() + mask_y.sum())
    runs = 0
    run_max = 0.0
    for mask, step in ((mask_x.T, pitch_y), (mask_y, pitch_x)):
        for line in mask:
            if not line.any():
                continue
            pads = np.r_[False, line, False]
            edges = np.flatnonzero(pads[1:] != pads[:-1])
            for start, stop in zip(edges[0::2], edges[1::2]):
                cells = float(stop - start) / step
                run_max = max(run_max, cells)
                if cells >= 0.8:
                    runs += 1
    if float(offgrid) / max(1, total) >= 0.35:
        return False
    return (runs >= 10 and run_max >= 5.0) or (runs >= 30 and run_max >= 2.5)


def _comb_fit(profile, start, step, count):
    """Offset and pitch of `count` cells whose borders lie on the strongest edges of a profile.

    Returns (start, step) near the given ones, or the given ones unless the fit is clearly better.
    """
    size, pitch = len(profile), abs(step)
    near = np.asarray(profile, dtype=np.float64).copy()
    near[1:] = np.maximum(near[1:], profile[:-1])
    near[:-1] = np.maximum(near[:-1], profile[1:])
    lines = np.arange(count + 1) - count / 2.0
    middle = start + step * count / 2.0

    def sample(offsets, pitches):
        position = (middle + offsets)[..., None] + lines * pitches[..., None] * np.sign(step)
        index = np.rint(position).astype(int)
        inside = (index >= 1) & (index < size)
        return np.where(inside, near[np.clip(index - 1, 0, size - 1)], 0.0), inside.sum(-1)

    offsets, pitches = np.meshgrid(np.arange(-GRID_REACH * pitch, GRID_REACH * pitch + 0.01, 0.5),
                                   pitch * np.linspace(1.0 - GRID_STRETCH, 1.0 + GRID_STRETCH, 31),
                                   indexing="ij")
    values, inside = sample(offsets, pitches)
    # One very strong frame edge must not outvote the inner lines, so every line is capped.
    top = np.sort(values.reshape(-1, count + 1), axis=1)[:, -max(3, count // 2):]
    cap = float(np.median(top))
    if cap == 0.0 and (top > 0.0).any():
        # On a flat drawing most candidate lines cross nothing at all.
        cap = float(np.median(top[top > 0.0]))
    moved = np.abs(offsets) / pitch + np.abs(pitches / pitch - 1.0) * count / 2.0
    scores = np.minimum(values, cap).sum(-1) / np.maximum(inside, 1) - 1e-3 * cap * moved
    best = np.unravel_index(int(scores.argmax()), scores.shape)
    kept, present = sample(np.zeros(1), np.full(1, pitch))
    current = float(np.minimum(kept, cap).sum() / max(int(present[0]), 1))
    if scores[best] < GRID_REFIT_LEVEL or scores[best] < GRID_REFIT_GAIN * current:
        return start, step
    fitted = float(np.sign(step) * pitches[best])
    return float(middle + offsets[best] - fitted * count / 2.0), fitted


def _refit_lattice(work, lattice):
    """Move an axis-aligned lattice that is a few pixels off onto the cell borders themselves.

    The frame gives the lattice, and a thick or offset frame leaves it a few pixels out.  The
    borders between blocks and the grid lines inside the board measure the same thing directly.
    """
    x, y = lattice.origin
    u, v = lattice.u[0], lattice.v[1]
    top, bottom = int(max(0, y + ROWS * v)), int(min(work.shape[0], y))
    left, right = int(max(0, x)), int(min(work.shape[1], x + COLUMNS * u))
    if bottom - top < 60 or right - left < 60:
        return lattice
    planes = _planes(work)
    x, u = _comb_fit(np.minimum(planes.dx[top:bottom], 60.0).mean(0), x, u, COLUMNS)
    y, v = _comb_fit(np.minimum(planes.dy[:, left:right], 60.0).mean(1), y, v, ROWS)
    return Lattice((x, y), (u, lattice.u[1]), (lattice.v[0], v))


def _refit_rows(work, lattice):
    """Take the row height from the top of the frame, for a picture whose cells are not square.

    A stretched picture keeps the sides and the floor of the playfield where the frame says.  Its
    top is a full-width edge at which both side walls end; a garbage row also has a full-width
    edge, but the walls go on above it.
    """
    x, y = lattice.origin
    u, v = lattice.u[0], lattice.v[1]
    left, right = int(round(x)), int(round(x + COLUMNS * u))
    if left < 2 or right > work.shape[1] - 2 or right - left < 60 or y > work.shape[0] + 0.5 * u:
        return lattice
    planes = _planes(work)
    highest = int(max(1, round(y - (1.0 + ROW_STRETCH) * ROWS * u)))
    lowest = int(round(y - (1.0 - ROW_STRETCH) * ROWS * u))
    if lowest <= highest:
        return lattice
    across = (planes.dy[highest:lowest, left:right] > EDGE_THRESHOLD).mean(1)
    walls = [(planes.dx[:, max(0, side - 4):side + 4] > EDGE_THRESHOLD).any(1)
             for side in (left, right)]

    def ends_at(edge):
        # Both walls run from the floor right up to this row, and not past it.
        for wall in walls:
            top, floor = max(0, edge), int(min(work.shape[0], y))
            near, above = wall[top:int(edge + 2.0 * u)], wall[max(0, int(edge - 2.0 * u)):
                                                             max(0, int(edge - 0.3 * u))]
            if (not len(near) or min(float(near.mean()), float(wall[top:floor].mean())) < 0.80
                    or (len(above) and float(above.mean()) > 0.30)):
                return False
        return True

    current = int(round(y + ROWS * v))
    for index in np.flatnonzero(across >= 0.90)[::-1]:
        edge = highest + int(index) + 1
        if not ends_at(edge):
            continue
        height = (y - edge) / ROWS
        if (abs(height - abs(v)) <= 0.005 * abs(v)
                or (abs(edge - current) > 0.5 * u and current > 0 and ends_at(current))):
            return lattice
        return Lattice((x, y), lattice.u, (lattice.v[0], float(np.sign(v) * height)))
    return lattice


def _shift_lattice(lattice, dx, dy):
    return Lattice((lattice.origin[0] + dx, lattice.origin[1] + dy), lattice.u, lattice.v)


def read_clean(image, _sharpen=True, _soft=False, _windowed=True):
    """Return `(VisionState, info)` for a clean screenshot, or `(None, info)` when unclear."""
    outer = getattr(_READ, "planes", None)
    _READ.planes = []
    try:
        state, info = _read_clean(image, _sharpen, _soft, _windowed)
    finally:
        _READ.planes = outer
    if outer is not None:
        return state, info  # a read made on the way to another one
    from .clean_open import second_opinion
    return second_opinion(np.asarray(image.convert("RGB")), state, info)


def _read_window(array, window):
    """Read the part of `array` inside `window`, with its lattice in the frame's coordinates."""
    x0, y0, x1, y1 = window
    state, info = read_clean(Image.fromarray(array[y0:y1, x0:x1].astype(np.uint8), mode="RGB"),
                             _windowed=False)
    if state is None:
        return state, info
    lattice = _shift_lattice(info["lattice"], x0, y0)
    return (replace(state, board=replace(state.board, lattice=lattice)),
            dict(info, lattice=lattice, window=window))


def _cuts_board(window, lattice, slack=0.3):
    """Whether the playfield of `lattice` reaches out of `window` by more than `slack` cells."""
    x0, y0, x1, y1 = window
    pitch = abs(lattice.v[1])
    left, bottom = lattice.origin
    return (left < x0 - slack * pitch or left + COLUMNS * lattice.u[0] > x1 + slack * pitch
            or bottom > y1 + slack * pitch or bottom - ROWS * pitch < y0 - slack * pitch)


def _read_framed(array, window, sure, read_whole):
    """Choose between the read of the whole frame and that of a box found by its straight edges.

    The edges may belong to the game instead of a window.  They do when the whole frame gives a
    complete read whose board or previews the box cuts off; a box with a weak edge (`sure` is
    false) is not trusted over a whole read without a piece either.  One read is made where one
    settles it.
    """
    def complete(state):
        return bool(state.active.cells and state.ghost.cells)

    def in_window(state, lattice):
        # A falling piece found above the box is the picture behind the window.
        return all(lattice.origin[1] + lattice.v[1] * cell[1] >= y0 for cell in state.active.cells)

    x0, y0, x1, y1 = window
    height, width = array.shape[:2]
    leaning = x0 == 0 or y0 == 0 or x1 == width or y1 == height
    margin = _window_box(array[y0:y1, x0:x1])  # the window can carry a flat margin of its own
    inner = window if margin is None else (x0 + margin[0], y0 + margin[1],
                                           x0 + margin[2], y0 + margin[3])
    inside = None
    if sure and not leaning:
        inside = _read_window(array, inner)
        if (inside[0] is not None and complete(inside[0]) and len(inside[0].queue.items) >= 3
                and not _cuts_board(inner, inside[1]["lattice"])):
            return inside
    whole = read_whole()
    state, lattice = whole[0], whole[1].get("lattice")
    cut = state is not None and _cuts_board(window, lattice)
    if cut and not sure:
        return whole
    if state is not None and leaning and complete(state) and (cut or in_window(state, lattice)):
        return whole
    inside = inside or _read_window(array, inner)
    if inside[0] is None or state is None:
        return whole if inside[0] is None else inside
    part, own = inside[0], inside[1]["lattice"]
    if leaning and part.hold.piece is None and state.hold.piece is not None:
        return whole  # a box leaning on the frame's own edge has cut the hold panel off
    if sure and not complete(state):
        return whole if cut and state.active.cells and not part.active.cells else inside
    pitch, size = abs(lattice.v[1]), abs(own.v[1])
    if (part.active.piece == state.active.piece and part.ghost.cells
            and abs(size - pitch) < 0.03 * pitch and not _cuts_board(inner, own)
            and [item.piece for item in part.queue.items]
            == [item.piece for item in state.queue.items]):
        return inside  # both reads find the same game, and the box has less around it
    if cut:
        return whole
    if not in_window(state, lattice):
        return inside
    if complete(state) and (leaning or not complete(part)):
        return whole
    # A box without the previews has cut them off; one or two more beside a full row of them are
    # shapes in the picture.
    return whole if len(part.queue.items) < min(3, len(state.queue.items)) else inside


def _read_clean(image, _sharpen, _soft, _windowed, _retry=()):
    array = _rgb(image)
    window = _window_box(array) if _windowed else None
    if window is not None:
        return _read_window(array, window)
    framed = _picture_window_box(array) if _windowed else None
    if framed is not None:
        return _read_framed(array, *framed, lambda: read_clean(image, _sharpen, _soft, False))
    skew_metrics = _skew_search(array)
    skew = skew_metrics["angle"]
    work, work_lattice, confidence, factor, frameless = _detect_work_lattice(array, skew)
    rect_to_work = None
    diag = _grid_diagnostics(work, work_lattice) if work_lattice is not None else None
    support = float(diag["grid_support"]) if diag is not None else -1.0
    sharpness = float(diag["board_sharpness"]) if diag is not None else 99.0
    gray = _planes(array).lum
    blur_cue = float(np.abs(gray[1:-1, 1:-1] * 4.0 - gray[:-2, 1:-1] - gray[2:, 1:-1]
                            - gray[1:-1, :-2] - gray[1:-1, 2:]).mean()) < 1.2
    soft_panel = _soft or blur_cue
    if _sharpen and (work_lattice is None or ((confidence < 0.85 or support < 0.10)
                                              and blur_cue and support < 0.30
                                              and sharpness < 2.80)):
        # Soft frames have wide edges and weak grid support.  Normalize the blur before the
        # lattice/cell sampling instead of reading blurred cells and panels.
        sharpened = np.asarray(Image.fromarray(np.clip(array, 0, 255).astype(np.uint8),
                                                mode="RGB").filter(
            ImageFilter.UnsharpMask(radius=2, percent=250, threshold=0))).astype(np.float32)
        sstate, sinfo = read_clean(Image.fromarray(sharpened.astype(np.uint8), mode="RGB"),
                                   _sharpen=False, _soft=True, _windowed=False)
        if sstate is not None:
            sinfo = dict(sinfo)
            sinfo["blur_normalized"] = True
            return sstate, sinfo
    if work_lattice is None or (support < 0.15 and sharpness < 1.85):
        # Soft/blurred frames lose the weak grid edges.  Sharpen a copy and retry the same
        # physical lattice search; keep the result only when it recovers grid support.
        sharpened = np.asarray(Image.fromarray(np.clip(array, 0, 255).astype(np.uint8),
                                                mode="RGB").filter(
            ImageFilter.UnsharpMask(radius=2, percent=250, threshold=0))).astype(np.float32)
        sharp_skew_metrics = _skew_search(sharpened)
        sharp_skew = sharp_skew_metrics["angle"]
        swork, swl, sconf, sfactor, sframeless = _detect_work_lattice(sharpened, sharp_skew)
        if swl is not None:
            ssupport = float(_grid_diagnostics(swork, swl)["grid_support"])
            if work_lattice is None or ssupport > support + 0.08:
                work, work_lattice, confidence, factor, frameless = (swork, swl, sconf, sfactor,
                                                                   sframeless)
                skew_metrics, skew = sharp_skew_metrics, sharp_skew
    if work_lattice is None and _sharpen:
        work, work_lattice, confidence, factor, frameless = _detect_work_lattice(
            array, skew, anywhere=True)
    if work_lattice is not None:
        rectified = _rectify_perspective(work, work_lattice)
        if rectified is not None:
            work, work_lattice, rect_to_work, rect_info = rectified
            diag = _grid_diagnostics(work, work_lattice)
            support = float(diag["grid_support"])
            sharpness = float(diag["board_sharpness"])
    if work_lattice is None:
        return None, {"reason": "no-lattice"}
    if "grid" in _retry and not frameless:
        work_lattice = _refit_lattice(work, work_lattice)
    if "rows" in _retry and not frameless:
        work_lattice = _refit_rows(work, work_lattice)
    lattice = _scale_lattice(work_lattice, factor) if factor != 1.0 else work_lattice
    if rect_to_work is not None:
        lattice = _map_lattice_homography(lattice, rect_to_work)
    if skew != 0.0:
        lattice = _map_lattice_back(lattice, skew, array.shape[1], array.shape[0])
    # Geometry checks below use the working (deskewed) lattice and image; the returned state
    # carries the lattice mapped back to the original image coordinates.
    kinds = {}
    features = {}
    colors = {}
    border_color = np.asarray(_fill_color(work), dtype=np.float32)
    border_span = float(border_color.max() - border_color.min())
    mask_border_fill = border_color.max() > 100.0 and border_span / max(1.0, float(border_color.max())) > 0.22
    valid_work = None
    if abs(skew) > 0.15:
        valid_image = Image.new("L", (array.shape[1], array.shape[0]), 255)
        valid_work = np.asarray(valid_image.rotate(float(skew), resample=Image.NEAREST,
                                                   expand=False, fillcolor=0)) > 127
        if valid_work.shape[:2] != work.shape[:2]:
            valid_work = np.asarray(Image.fromarray(
                (valid_work.astype(np.uint8) * 255), mode="L").resize(
                (work.shape[1], work.shape[0]), Image.NEAREST)) > 127
    field, field_tone = _clear_field(work, work_lattice) if "field" in _retry else (work, None)
    for row in range(ROWS + ABOVE_ROWS):
        for column in range(COLUMNS):
            feature = _features(field, work_lattice, column, row, valid_mask=valid_work)
            if feature is None:
                kinds[(column, row)] = "out"
                continue
            # Rotation/rectification fills clipped corners with a saturated image-border colour.
            # A border-coloured patch that still lies mostly inside the valid image is fill, not
            # a coloured piece; heavily clipped patches keep their visible cells.
            if (mask_border_fill and valid_work is not None
                    and float(np.linalg.norm(np.asarray(feature["color"], dtype=np.float32)
                                             - border_color)) < 18.0):
                x0, y0, x1, y1 = _cell_box(work_lattice, column, row)
                ix0, ix1 = max(0, int(round(x0))), min(work.shape[1], int(round(x1)) + 1)
                iy0, iy1 = max(0, int(round(y0))), min(work.shape[0], int(round(y1)) + 1)
                visible = (float(valid_work[iy0:iy1, ix0:ix1].mean())
                           if iy1 > iy0 and ix1 > ix0 else 0.0)
                if visible >= 0.5:
                    kinds[(column, row)] = "out"
                    continue
            features[(column, row)] = feature
            colors[(column, row)] = feature["color"]
            kinds[(column, row)] = _classify(feature, soft=abs(skew) > 0.15,
                                             cleared=field is not work and row < ROWS)
    overlay_cells, cover = _overlay_cell_mask(field, work_lattice, features)
    for cell in overlay_cells:
        kinds[cell] = "out"
        features.pop(cell, None)
        colors.pop(cell, None)
    for cell in list(features) if cover is not None and valid_work is None else ():
        # A cover must not lend its colour to the cells it only reaches into.
        part = _visible_part(field, work_lattice, cover, *cell)
        if part is not None:
            features[cell], colors[cell] = part, part["color"]
            kinds[cell] = _classify(part, soft=abs(skew) > 0.15,
                                    cleared=field is not work and cell[1] < ROWS)
    seen = (_look_past_strokes(field, work_lattice, kinds, features, colors, soft=False,
                               cleared=field is not work) if valid_work is None else set())
    _drop_background_glyphs(field, work_lattice, kinds, seen)
    _drop_tinted_strokes(kinds, features)
    _drop_flat_cover(field, work_lattice, kinds, features)
    _repair_overlay_cells(kinds, features)
    _lift_flat_cells(kinds, features)
    outlined = _drop_field_glow(kinds, features)
    background = _board_background_level(features)
    # A large flat dark field (for example a translucent navy panel over a night sky) can
    # pass the saturated-colour gate on every cell while carrying no mino structure.  When
    # such cells dominate the playfield in one uniform colour, they are background.
    dark_flat = []
    for cell, kind in kinds.items():
        if not (0 <= cell[1] < ROWS) or kind != "colored":
            continue
        feature = features.get(cell)
        if feature is None or feature["fill"] <= 0.90:
            continue
        if (feature["center"] < 62.0 and feature["strong"] <= 0.25
                and feature["center_std"] < 4.0):
            dark_flat.append(cell)
    if len(dark_flat) >= 0.40 * ROWS * COLUMNS:
        field_colors = np.stack([np.asarray(features[cell]["color"], dtype=np.float32)
                                 for cell in dark_flat])
        field_median = np.median(field_colors, axis=0)
        for cell in dark_flat:
            color = np.asarray(features[cell]["color"], dtype=np.float32)
            # Only the uniform field colour is background; a lighter flat tint drawn on it
            # (for example a translucent ghost piece) stays a distinct coloured cell.
            if float(np.linalg.norm(color - field_median)) <= 10.0:
                kinds[cell] = "empty"
    if background is not None:
        # The board's dark translucent background and low-contrast scenery patches are not
        # locked garbage or ghost cells; opaque garbage and real coloured minos are much brighter.
        for cell, kind in list(kinds.items()):
            if not (0 <= cell[1] < ROWS) or kind not in ("garbage", "ghost", "colored"):
                continue
            feature = features.get(cell)
            if feature is None or cell in outlined:
                continue
            if kind == "colored":
                # Dark saturated scenery seen through the translucent playfield can pass the
                # chroma thresholds but has no bright fill and sits barely above the board
                # background; clear it as background rather than a locked mino.
                if (feature["center"] < background + 18.0
                        and feature.get("strong", 0.0) <= 0.15):
                    kinds[cell] = "empty"
                continue
            if feature["center"] >= background + 65.0:
                continue
            # A crisp neutral gray locked garbage cell is a real layer (for example a
            # replay-rock board with gray rows); only weaker or darker background patches
            # above the dark playfield tint are cleared here.
            if (feature["center"] >= background + 40.0 and feature["strong"] >= 0.70
                    and feature["fill"] >= 0.90):
                continue
            kinds[cell] = "empty"
    pixel_ghost_piece, pixel_ghost_cells = _find_ghost_pixels(kinds, features)
    dim_ghost_piece, dim_ghost_cells = _find_dim_ghost_pixels(kinds, features)
    if frameless:
        # A solver/analysis card shows only a locked board grid: every coloured mino is a
        # locked cell, not a falling piece or its projection, and there is no HUD panel.
        pixel_ghost_piece, pixel_ghost_cells = None, set()
        dim_ghost_piece, dim_ghost_cells = None, set()
        active_piece, active_full, active_visible = None, set(), set()
    else:
        # A pixel ghost fixes the active piece type first.  A dim ghost is only a last-resort
        # prior: four dim locked cells can look like a dim ghost, so it must not override an
        # active piece that the unconstrained search already finds.
        active_piece, active_full, active_visible = _find_clipped_active(kinds, features)
        if active_piece is None:
            active_piece, active_full, active_visible = _find_active(kinds, features,
                                                                     pixel_ghost_piece)
        if active_piece is None and pixel_ghost_piece is not None:
            # Retry without the ghost shape when no candidate matches it (for example a ghost
            # pixel shape that is only a partial fragment of the real active piece).
            active_piece, active_full, active_visible = _find_active(kinds, features)
        if active_piece is None and dim_ghost_piece is not None:
            active_piece, active_full, active_visible = _find_active(kinds, features,
                                                                     dim_ghost_piece)
    solid = {cell for cell, kind in kinds.items()
             if kind in ("colored", "garbage") and 0 <= cell[1] < ROWS}
    dim_ghost = set()
    if active_piece is not None and active_full:
        active_features = [features[cell] for cell in active_visible
                           if cell in features and kinds.get(cell) == "colored"]
        if active_features:
            reference = {
                "color": np.median(np.stack([f["color"] for f in active_features]), axis=0),
                "center": float(np.median([f["center"] for f in active_features])),
            }
            # A dim-coloured ghost is the active piece at half brightness.  A partly
            # overlapped ghost only shows the cells that do not fall on the active piece,
            # so match the projected landing shape against every dim-coloured cell (or an
            # active cell that hides the ghost) instead of requiring a full 4-cell group.
            dim_relative = {
                cell for cell, kind in kinds.items()
                if kind == "colored" and 0 <= cell[1] < ROWS
                and cell not in active_full
                and _is_dim_colour_ghost(features.get(cell), reference)
            }
            landing = _project_ghost(active_piece, active_full,
                                     solid - active_full - dim_relative)
            visible_landing = landing - active_full
            if (visible_landing
                    and landing <= dim_relative | active_full
                    and all(_is_dim_colour_ghost(features.get(cell), reference)
                            for cell in visible_landing)):
                dim_ghost = set(landing)
            elif (dim_ghost_piece == active_piece and dim_ghost_cells
                    and all(features.get(cell, {}).get("fill", 0.0) > 0.95
                            and features.get(cell, {}).get("colored", 0.0) > 0.85
                            and features.get(cell, {}).get("center_std", 99.0) < 3.0
                            for cell in dim_ghost_cells)):
                # A translucent ghost can carry the page tint instead of the piece hue; a
                # flat uniform 4-cell group at the landing is still a drawn ghost, unlike a
                # beveled locked piece in the same hue family.
                landing_alt = _project_ghost(active_piece, active_full,
                                             solid - active_full - dim_relative - dim_ghost_cells)
                if landing_alt == dim_ghost_cells:
                    dim_ghost = set(dim_ghost_cells)
    solid_for_ghost = solid - dim_ghost
    translucent_ghost = (None if frameless else
                         _find_translucent_ghost(active_piece, active_full, solid_for_ghost,
                                                 features, background))
    embedded_ghost = (None if frameless else
                      _find_embedded_ghost(active_piece, active_full, solid_for_ghost,
                                           kinds, features))
    found_ghost = translucent_ghost or embedded_ghost or dim_ghost
    if not found_ghost and not frameless:
        empty = [features[cell]["color"] for cell, kind in kinds.items()
                 if kind == "empty" and cell in features and 0 <= cell[1] < ROWS]
        found_ghost = _find_blended_ghost(
            active_piece, active_full, solid, features,
            field_tone if field_tone is not None
            else np.median(np.stack(empty), axis=0) if len(empty) >= 20 else None)
    if found_ghost:
        for cell in found_ghost:
            kinds[cell] = "ghost"
        solid = solid - found_ghost
    if not frameless:
        _light_even_cells(kinds, features, set(active_full) | set(found_ghost or ()))
    solid = {cell for cell, kind in kinds.items()
             if kind in ("colored", "garbage") and 0 <= cell[1] < ROWS}
    locked = solid - active_full
    ghost_piece, ghost_cells = None, set()
    projected = None
    if found_ghost:
        ghost_piece, ghost_cells = active_piece, found_ghost
    elif active_piece is not None:
        projected = _project_ghost(active_piece, active_full, locked)
        # The ghost is reported only when the client actually draws it at the landing cells.  When
        # the piece is at rest its gravity projection overlaps the active cells and is reported.
        if (projected == active_full or _ghost_evidence(projected, features, background) >= 2
                or _marked_landing(projected, active_full, kinds, features)):
            ghost_piece, ghost_cells = active_piece, projected
    if ghost_piece is None and active_piece is not None and projected is not None:
        # An overlay can cover the ghost pixels even though the landing position is geometric.
        if _overlay_present(field, work_lattice):
            ghost_piece, ghost_cells = active_piece, projected
    if ghost_piece is None:
        ghost_piece, ghost_cells = pixel_ghost_piece, pixel_ghost_cells
    if active_piece is None and ghost_piece is None:
        # No piece near the top and no ghost: no active piece is visible in a clean frame.
        active = FallingPiece("absent")
    elif active_piece is None:
        active = FallingPiece("absent")
    else:
        # Report only cells that are either image-visible or hidden by a detected overlay; cells
        # outside the screenshot/valid frame stay outside the observed footprint.
        state_active_cells = {cell for cell in active_full
                              if cell in features or cell in overlay_cells}
        active = FallingPiece("observed", active_piece, tuple(sorted(state_active_cells)))
    ghost = (FallingPiece("observed", ghost_piece, tuple(sorted(ghost_cells)))
             if ghost_piece is not None else FallingPiece("absent"))
    if not _retry and not frameless:
        # Three things hide the falling piece or its ghost: an empty field that is not dark, a grid
        # a few pixels off, and cells that are not square.  Correcting for one also changes boards
        # that already read well, so a corrected read counts only when it shows a piece in the air
        # with its ghost at the landing, which a wrong colour or a wrong grid does not produce.
        missing = (active_piece is None or ghost_piece is None
                   or set(ghost_cells) == set(active_full))
        refit = _refit_lattice(work, work_lattice) if skew == 0.0 else work_lattice
        off = refit != work_lattice
        shift = max(abs(refit.origin[0] - work_lattice.origin[0]),
                    abs(refit.origin[1] - work_lattice.origin[1]),
                    abs(refit.origin[0] - work_lattice.origin[0]
                        + COLUMNS * (refit.u[0] - work_lattice.u[0])))
        retries = []
        if missing:
            lit = _field_color(work, work_lattice) is not None
            oblong = skew == 0.0 and _refit_rows(work, work_lattice) != work_lattice
            retries = ([("field",)] * lit + [("grid",)] * off + [("field", "grid")] * (lit and off)
                       + [("rows",)] * oblong + [("field", "rows")] * (lit and oblong))
        elif shift >= GRID_SHIFT * abs(work_lattice.u[0]):
            retries = [("grid",)]
        for retry in retries:
            second, second_info = _read_clean(image, _sharpen, _soft, _windowed, _retry=retry)
            if (second is not None and second.active.status == second.ghost.status == "observed"
                    and second.active.piece == second.ghost.piece
                    and not set(second.active.cells) & set(second.ghost.cells)
                    and ("rows" not in retry or max(row for _, row in second.active.cells) < ROWS)
                    and (missing or (second.active.piece == active_piece
                                     and set(second.active.cells) == set(active.cells)))):
                return second, second_info
    active_set = set(active_full)
    panel_work, panel_lattice = work, work_lattice
    panel_upgraded = False
    if factor != 1.0 and abs(work_lattice.u[0]) < 50.0 and max(work.shape[:2]) * 1.5 <= 2600:
        panel_work = (_upscale_array(array, factor * 1.5) if skew == 0.0
                      else _upscale_array(work, 1.5))
        panel_lattice = Lattice((work_lattice.origin[0] * 1.5, work_lattice.origin[1] * 1.5),
                                (work_lattice.u[0] * 1.5, work_lattice.u[1] * 1.5),
                                (work_lattice.v[0] * 1.5, work_lattice.v[1] * 1.5))
        panel_upgraded = True
    queue_pieces, hold_piece, panel_palette = _panel_read(panel_work, panel_lattice,
                                                          soft=soft_panel, return_palette=True)
    if panel_upgraded:
        # Preview icons are small UI elements, and a resampled panel can merge or drop them.
        # Also read the original-scale panel and prefer the reading that observes more pieces.
        low_lattice = (_scale_lattice(work_lattice, factor) if skew == 0.0
                       else work_lattice)
        low_array = array if skew == 0.0 else work
        low_queue, low_hold, low_palette = _panel_read(low_array, low_lattice,
                                                       soft=soft_panel, return_palette=True)
        if (len(low_queue), low_hold != "empty") > (len(queue_pieces), hold_piece != "empty"):
            queue_pieces, hold_piece, panel_palette = low_queue, low_hold, low_palette
    if not frameless and (len(queue_pieces) != 5 or hold_piece == "empty"):
        queue_pieces, hold_piece = _prefer_slots(queue_pieces, hold_piece,
                                                 _slot_panels(work, work_lattice))
    if frameless:
        queue_pieces, hold_piece, panel_palette = [], "empty", []
    if len(queue_pieces) > MAX_PREVIEWS:
        queue_pieces = []  # a pattern beside the board, not a queue: nothing is known of it
    pitch = abs(work_lattice.u[0])
    right_margin = work.shape[1] - (work_lattice.origin[0] + COLUMNS * work_lattice.u[0])
    # A tightly cropped board-only frame has no room beside the playfield for a queue panel;
    # a board-only frame padded with a uniform border has room but no panel content.
    board_only = True if frameless else right_margin < 1.2 * pitch
    if not frameless and not board_only and not queue_pieces:
        xa = int(max(0, round(work_lattice.origin[0] + COLUMNS * work_lattice.u[0] + 0.5 * pitch)))
        xb = work.shape[1]
        ya = int(max(0, round(work_lattice.origin[1] + ROWS * work_lattice.v[1])))
        yb = int(min(work.shape[0], round(work_lattice.origin[1])))
        if xb > xa and yb > ya:
            board_only = float(work[ya:yb, xa:xb].mean(2).std()) < 20.0
    if board_only:
        queue = Queue((), "absent", False, False)
    else:
        queue = Queue(tuple(Icon("observed", piece) for piece in queue_pieces), "visible",
                      bool(queue_pieces), bool(queue_pieces))
    hold = Icon("observed", hold_piece) if hold_piece != "empty" else Icon("empty")
    palette_samples = list(panel_palette)
    if active_piece is not None and active_piece not in {piece for piece, _ in palette_samples}:
        active_colors = [features[cell]["color"] for cell in active_full
                         if cell in features and cell in kinds and kinds[cell] == "colored"]
        if active_colors:
            palette_samples.append((active_piece, np.median(np.stack(active_colors), axis=0)))
    palette = _board_palette(palette_samples)
    panel_prototypes = [(piece, color) for piece, color in palette.items()]
    locked_colored = {cell for cell, kind in kinds.items()
                      if kind == "colored" and 0 <= cell[1] < ROWS and cell not in active_set}
    cluster_names = {}
    named_clusters = []
    unmatched = []
    observed_board = {}
    for cluster in _cluster_board_colors(locked_colored, features):
        colors = np.stack([np.asarray(features[cell]["color"], dtype=np.float32)
                           for cell in cluster if cell in features])
        if not len(colors):
            continue
        median = np.median(colors, axis=0)
        name = _piece_type_from_color(median, panel_prototypes,
                                      limit=PIECE_PANEL_LIMIT, margin=PIECE_PANEL_MARGIN,
                                      steps=PANEL_FROST_STEPS)
        if name is None:
            unmatched.append((cluster, median))
            continue
        named_clusters.append((name, median))
        observed_board.setdefault(name, []).append(median)
        for cell in cluster:
            cluster_names[cell] = name
    # Fit the missing-type prior on the observed board colours when they give a consistent
    # palette fit (they are closest to the locked cells being named).  A frosted/shaded board
    # can make that fit fail; then fall back to the clean panel/active palette, which shows
    # each observed type's own colour without the board shade.
    observed_for_prior = dict(palette)
    for piece, values in observed_board.items():
        observed_for_prior[piece] = np.median(np.stack(values), axis=0)
    missing = _prior_missing_palette(observed_for_prior)
    if not missing:
        missing = _prior_missing_palette(palette)
    assignments = _assign_missing_clusters(missing, unmatched)
    for cluster_index, piece in assignments.items():
        cluster, median = unmatched[cluster_index]
        named_clusters.append((piece, median))
        for cell in cluster:
            cluster_names[cell] = piece
    prototypes = panel_prototypes + named_clusters
    palette = _board_palette(prototypes)
    board_rows = []
    for row in range(ROWS):
        line = []
        for column in range(COLUMNS):
            cell = (column, row)
            kind = kinds.get(cell, "out")
            semantic = None
            if kind == "colored" or kind == "garbage":
                occupied = cell not in active_set
                if occupied:
                    if kind == "garbage":
                        semantic = "G"
                    else:
                        semantic = cluster_names.get(cell)
                        if semantic is None:
                            feature = features.get(cell)
                            semantic = _piece_type_from_color(
                                None if feature is None else feature["color"], prototypes)
            else:
                occupied = False
            line.append(Cell(occupied, semantic=semantic))
        board_rows.append(tuple(line))
    state = VisionState(Board(tuple(board_rows), lattice), active, ghost, queue, hold,
                        "needs_review", producer="clean-structure", model_id=None)
    confidence_features = _confidence_features(
        array, work, work_lattice, kinds, features, queue_pieces, hold_piece,
        active_piece, ghost_piece, board_only, skew_metrics, confidence)
    info = {
        "confidence": confidence,
        "lattice": lattice,
        "ghost_piece": ghost_piece,
        "ghost_cells": sorted(ghost_cells),
        "active_piece": active_piece,
        "active_cells": sorted(active_visible),
        "queue": queue_pieces,
        "hold": hold_piece,
        "board_only": bool(board_only),
        "frameless_diagram": bool(frameless),
        "board_palette": {piece: [float(value) for value in color]
                          for piece, color in palette.items()},
        "features": confidence_features,
    }
    return state, info
