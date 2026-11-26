"""EXP-060's far tie-break for the 23 px fixed-read calibration.

EXP-059's committed `regime_threshold` chooses one leave-one-board-out threshold per error-bearing
board and breaks a fit-error tie toward the threshold closest to `0`. That tie-break is arbitrary:
on the `-v2` board's fit, twenty-five thresholds carry the same three fit errors, and the far
member of the tie clears the two active cells the closest-to-zero member leaves. This module keeps
the identical grid, objective and leave-one-board-out fit and changes only the tie-break: the
**largest threshold** in the fit tie. The target board's labels are never read while its threshold
is chosen. It is an instrument calibration, not a head, weighting, capacity or per-board constant.

The base grid, error count and application helpers stay in `regime_threshold`; this module imports
them so there is one definition of the calibration.
"""
from regime_threshold import GRID_STEP, apply_thresholds, errors_at, threshold_grid

__all__ = ["select_thresholds_far"]


def select_thresholds_far(logits_by_board, labels_by_board, targets, step=GRID_STEP):
    """One leave-one-board-out threshold per target, tie-broken to the largest threshold."""
    group = list(logits_by_board)
    grid = threshold_grid([value for board in group for value in logits_by_board[board]], step)
    thresholds = {}
    for target in targets:
        others = [board for board in group if board != target]
        scored = sorted((sum(errors_at(logits_by_board[board], labels_by_board[board], threshold)
                             for board in others), -threshold, threshold)
                        for threshold in grid)
        fit_errors, _, threshold = scored[0]
        thresholds[target] = {
            "threshold": threshold, "fit_errors": fit_errors, "fit_boards": others,
            "target_errors_at_new": errors_at(logits_by_board[target], labels_by_board[target], threshold),
            "target_errors_at_zero": errors_at(logits_by_board[target], labels_by_board[target], 0.0),
            "fit_tie_count": sum(1 for entry in scored if entry[0] == fit_errors),
        }
    return thresholds
