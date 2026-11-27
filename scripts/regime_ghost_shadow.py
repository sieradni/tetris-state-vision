"""EXP-066: the ghost shadow under the active piece, as a per-cell statistic.

Every mechanism tried so far on the residual three cells reads the cell's own patch - its
spread (EXP-063), its ink mass (EXP-064) or the thirty committed statistics around it
(EXP-065). This module measures evidence those cannot express: the column *below* the cell,
where the corpus draws the active piece's hard-drop ghost at reduced alpha over the paper.
Rows are bottom-first: the board lattice's `v` points up the image, so the cell below a
cell at row `r` is at `r-1`, and the floor is row `0`.
The ghost is a tint of the piece's own colour and sits beyond a paper gap, which is a
different signature from stack (ink immediately below, full strength) and from background
(nothing below at all).

Nothing here reads a locked-truth, error-label or ghost-state list: the features are a
function of the prepared raster, the board's granted lattice, the board's own paper colour
and grey scale, and the committed empty bound. The ghost state is used in the audit only,
as an instrument, to count how many cells the population could have supplied.

Feature vector, per cell, all in board-std units and label-free:

1. `own_ink` - the cell patch mean's distance from the board's paper colour.
2. `shadow_peak` - the largest `ink * hue_match` over the rows below, where `hue_match` is
   the non-negative cosine between that row's (patch mean - paper) and the cell's own.
3. `shadow_gap` - the row distance to that peak, over the twenty rows of the column.
4. `shadow_mass` - the mean of `ink * hue_match` over the rows below.
5. `faint_ratio` - the peak row's ink over the cell's own ink; a ghost of the same piece is
   drawn at reduced alpha, so this should sit near the ghost's alpha share, not near `1`.
6. `paper_gap` - the count of rows immediately below whose ink is at or under the committed
   empty bound, over twenty. A falling piece has paper between itself and its ghost.
7. `ink_offset` - how far past that paper gap the peak ink begins, over twenty: zero when
   the faint patch begins exactly where the paper ends.
8. `under_ink` - the ink of the row immediately below the cell.

The declared admission predicate is the same shape as EXP-065's so the two arms are
comparable: strict patch background, granted patch filled, and the held-out head's
granted-frame argmax `locked` at the `0.0` crossing.
"""
import numpy as np

#: The committed EXP-064 bounds, reused: this module introduces no new threshold.
EMPTY_INK_SHARE = 0.15
FILLED_INK_SHARE = 0.35
ROWS = 20
COLUMNS = 10
#: Patch half-extent as a share of the cell's own pitch, matching the audit's sampling.
EXTENT_SHARE = 0.3
CLASSES = ("empty", "locked", "active")
FEATURES = ("own_ink", "shadow_peak", "shadow_gap", "shadow_mass", "faint_ratio",
            "paper_gap", "ink_offset", "under_ink")


def _unit(vector):
    norm = float(np.linalg.norm(vector))
    return np.asarray(vector, dtype=float)/norm if norm > 1e-9 else np.zeros(3)


def patch_mean(pixels, centre, extent):
    """Mean sRGB of the patch centred at `centre`, clipped to the raster; None when empty."""
    height, width = pixels.shape[0], pixels.shape[1]
    x0 = max(0, int(np.floor(centre[0]-extent)))
    x1 = min(width, int(np.ceil(centre[0]+extent)))
    y0 = max(0, int(np.floor(centre[1]-extent)))
    y1 = min(height, int(np.ceil(centre[1]+extent)))
    if x1 <= x0 or y1 <= y0:
        return None
    return np.asarray(pixels[y0:y1, x0:x1], dtype=float).reshape(-1, 3).mean(0)


def cell_centre(origin, u, v, column, row):
    """The centre of one cell under a lattice, in raster pixels."""
    return (np.asarray(origin, dtype=float) + (column+.5)*np.asarray(u, dtype=float)
            + (row+.5)*np.asarray(v, dtype=float))


def extent_for(u, v):
    """The sampling half-extent the committed audits use: `0.3 * (|u_x| + |v_y|)`."""
    return EXTENT_SHARE*(abs(float(u[0]))+abs(float(v[1])))


def column_profile(pixels, paper, scale, origin, u, v, column):
    """Per-row patch means and their ink for one column, indexed by board row.

    Row `0` is the floor, because the board lattice is bottom-first (`v` points up the
    image and `row+1` is one row *higher* on the board).
    """
    paper = np.asarray(paper, dtype=float)
    scale = max(float(scale), 1e-9)
    extent = extent_for(u, v)
    means, inks = [], []
    for row in range(ROWS):
        mean = patch_mean(pixels, cell_centre(origin, u, v, column, row), extent)
        if mean is None:
            mean = paper
        means.append(mean)
        inks.append(float(np.linalg.norm(mean-paper)/scale))
    return means, inks


def shadow_features(own_mean, own_ink, means, inks, row, paper):
    """The eight label-free statistics for one cell, given its column's profile."""
    paper = np.asarray(paper, dtype=float)
    own_mean = np.asarray(own_mean, dtype=float)
    own_ink = float(own_ink)
    own_direction = _unit(own_mean-paper) if own_ink > EMPTY_INK_SHARE else np.zeros(3)
    # Rows are bottom-first, so the cells strictly below this one are `row-1 .. 0`.
    below = list(range(row-1, -1, -1))
    scores = []
    peak, peak_ink, peak_row = 0.0, 0.0, None
    for line in below:
        ink = float(inks[line])
        match = max(0.0, float(own_direction @ _unit(np.asarray(means[line], dtype=float)-paper)))
        score = ink*match
        scores.append(score)
        if score > peak:
            peak, peak_ink, peak_row = score, ink, line
    shadow_gap = (row-peak_row)/len(means) if peak_row is not None else 0.0
    faint_ratio = peak_ink/max(own_ink, 1e-9) if peak_row is not None else 0.0
    paper_gap = 0
    for line in below:
        if inks[line] <= EMPTY_INK_SHARE:
            paper_gap += 1
        else:
            break
    offset = max(0, (row-peak_row-paper_gap)) if peak_row is not None else 0
    under_ink = float(inks[row-1]) if row > 0 else 0.0
    mass = float(sum(scores))/len(means) if below else 0.0
    return {
        "own_ink": round(own_ink, 6),
        "shadow_peak": round(peak, 6),
        "shadow_gap": round(shadow_gap, 6),
        "shadow_mass": round(mass, 6),
        "faint_ratio": round(faint_ratio, 6),
        "paper_gap": round(paper_gap/len(means), 6),
        "ink_offset": round(offset/len(means), 6),
        "under_ink": round(under_ink, 6),
    }


def feature_vector(record):
    """The declared order of the eight statistics, as one vector."""
    return np.array([float(record[name]) for name in FEATURES], dtype=float)


def admit_row(record):
    """The declared decision: background at the strict frame, ink at the granted one, read locked."""
    return bool(record.get("strict_empty") and record.get("granted_filled")
                and record.get("layer") == "locked")
