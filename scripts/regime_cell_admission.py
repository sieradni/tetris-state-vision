"""EXP-063: per-cell frame admission from local image evidence, as an instrument.

The coverage line is closed at the frame level: emitting the granted frame clears the
`20261030-v1` pair but also switches boards where the granted frame reads worse, and
`score_box` cannot tell the two apart. This module asks the narrower question - can a
*cell* be admitted at the granted frame using only local evidence the reader already
holds?

It never reads a locked-truth or error-label list, and nothing keys off a board id: the
decision is a pure function of two per-cell feature vectors and the board's own grey
scale, with constants that are shares of that scale rather than fitted values.

Declared rule, fixed before the run: a cell may be read at the granted frame when its
strict-frame patch is *empty* (`interior std <= EMPTY_SHARE * board grey std`, i.e. the
strict lattice is looking at background) and its granted-frame patch is *filled*
(`interior std >= FILLED_SHARE * board grey std`). The mechanism this tests is
misregistration, so a cell the strict frame already sees as filled is not admitted even
when the granted frame disagrees with it - that disagreement is a label question the
image cannot settle.
"""
import numpy as np

#: A patch at or below this share of the board's grey standard deviation is background.
EMPTY_SHARE = 0.25
#: A patch at or above this share is a filled cell.
FILLED_SHARE = 0.50
#: `cell_features` layout: 27 three-by-three sRGB means, then 3 per-channel patch stds.
INTERIOR = slice(27, 30)


def interior_deviation(feature):
    """The mean per-channel interior standard deviation of one cell's feature vector."""
    return float(np.mean(np.asarray(feature, dtype=float)[INTERIOR]))


def evidence(strict_feature, granted_feature, board_scale):
    """Local, label-free evidence for one cell under the two frames."""
    scale = max(float(board_scale), 1e-9)
    strict = interior_deviation(strict_feature)
    granted = interior_deviation(granted_feature)
    empty = bool(strict <= EMPTY_SHARE*scale)
    filled = bool(granted >= FILLED_SHARE*scale)
    return {"strict_interior_std": round(strict, 6), "granted_interior_std": round(granted, 6),
            "board_scale": round(scale, 6), "strict_share": round(strict/scale, 6),
            "granted_share": round(granted/scale, 6),
            "strict_empty": empty, "granted_filled": filled,
            "admitted": bool(empty and filled)}


def admit(record):
    """The declared decision, from a record carrying the two boolean tests."""
    return bool(record.get("strict_empty") and record.get("granted_filled"))


#: The ink test replaces the std test: a solid block and flat background have the same
#: interior *std* (zero), so occupancy has to be read from the patch mean against the
#: board's own paper colour. `ink` is that distance in units of the board's grey std.
INK_EMPTY_SHARE = 0.15
INK_FILLED_SHARE = 0.35


def patch_mean(feature):
    """The mean sRGB colour of one cell's patch, from its 27 block means."""
    return np.asarray(feature, dtype=float)[:27].reshape(9, 3).mean(0)


def paper_colour(features):
    """The board's paper colour: the median block colour over all 200 cells."""
    blocks = np.asarray(features, dtype=float)[:, :27].reshape(-1, 3)
    return np.median(blocks, axis=0)


def ink(feature, paper, board_scale):
    """Distance of one patch's mean colour from the board's paper, in board-std units."""
    return float(np.linalg.norm(patch_mean(feature)-np.asarray(paper, dtype=float))/max(float(board_scale), 1e-9))


def ink_evidence(strict_feature, granted_feature, paper, board_scale):
    """Local, label-free occupancy evidence from patch means rather than patch spread."""
    strict = ink(strict_feature, paper, board_scale)
    granted = ink(granted_feature, paper, board_scale)
    empty = bool(strict <= INK_EMPTY_SHARE)
    filled = bool(granted >= INK_FILLED_SHARE)
    return {"strict_ink": round(strict, 6), "granted_ink": round(granted, 6),
            "board_scale": round(max(float(board_scale), 1e-9), 6),
            "strict_empty": empty, "granted_filled": filled,
            "admitted": bool(empty and filled)}
