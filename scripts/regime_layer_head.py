"""EXP-065: a learned locked-vs-active layer head as the per-cell frame admission test.

r11 measured the limit of a *hand* rule: the ink test clears the `20261030-v1` locked pair but
also admits the three real *active* cells of `20261035-v2`, and the two classes share their
patch statistics. The recorded next object is the one mechanism that can settle the difference -
a head that models locked and active occupancy jointly, reading the granted frame where the
strict frame sees background.

This module holds the declared, label-free part of that test: the board-normalised feature
construction, the class names and the admission predicate. The head itself is fitted in
`scripts/regime_layer_audit.py` from the committed per-cell statistics, leave-one-ancestry-group
out, so no cell is ever predicted by a head that saw its board's group. Nothing here reads a
locked-truth or error-label list and nothing keys off a board id.

Declared rule, fixed before the run: a cell may be read at the granted frame when

- its strict-frame patch is background (`strict ink <= INK_EMPTY_SHARE`),
- its granted-frame patch is filled (`granted ink >= INK_FILLED_SHARE`), and
- the held-out layer head's granted-frame class is `locked` (argmax over
  `empty / locked / active`, no fitted threshold),

where `ink` is the committed `regime_cell_admission` statistic - the patch mean's distance from
the board's own paper colour in units of the board's grey standard deviation. The ink bounds are
the ones EXP-064 pre-registered, so the only new mechanism in this card is the head.
"""
import numpy as np

#: The committed EXP-064 bounds, reused unchanged so this card adds one mechanism, not two.
INK_EMPTY_SHARE = 0.15
INK_FILLED_SHARE = 0.35
#: `cell_features` layout: 27 three-by-three sRGB block means, then 3 per-channel patch stds.
MEANS = slice(0, 27)
STDS = slice(27, 30)
CLASSES = ("empty", "locked", "active")


def board_vector(features, paper, scale):
    """Board-normalised per-cell vectors: block means against the paper, all in board-std units.

    The normalisation is the invariance argument: two clients that differ only in palette and
    gain put the same board into the same coordinates, so a head fitted on one palette has a
    reason to transfer to another. It is applied per board from that board's own pixels, never
    from a fitted constant.
    """
    values = np.asarray(features, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    means = values[:, MEANS].reshape(len(values), 9, 3)
    stds = values[:, STDS]
    scale = max(float(scale), 1e-9)
    paper = np.asarray(paper, dtype=float)
    return np.concatenate([((means-paper)/scale).reshape(len(values), 27), stds/scale], axis=1)


def admit_row(record):
    """The declared decision: background at the strict frame, ink at the granted one, read locked."""
    return bool(record.get("strict_empty") and record.get("granted_filled")
                and record.get("layer") == "locked")
