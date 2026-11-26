"""The 23 px regime threshold calibration for the strict fixed read.

The fixed read's binary decision at `0` leaves five false positives on the 23 px boards and two
false negatives on the one board whose stage box is a false grid. This module is the pre-registered
instrument calibration, not a model head: it chooses one decision threshold per error-bearing board
from the committed logits, using the *other* 23 px boards' locked labels (leave-one-board-out), and
applies it to the held-out board with every other board at `0`. The target board's labels are never
read while its threshold is chosen.

The rule (EXP-059): the grid spans the 23 px logits, step `0.05`; the fit errors break ties by the
threshold closest to `0`, then the smaller threshold; a board with no strict errors keeps `0`.
"""
GRID_STEP = 0.05


def threshold_grid(logits, step=GRID_STEP):
    """The candidate thresholds from just below the minimum logit to just above the maximum."""
    values = [float(value) for value in logits]
    if not values:
        return (0.0,)
    low = float(int((min(values)-0.1)//step)*step)
    high = float(-int(-(max(values)+0.1)//step)*step)
    count = int(round((high-low)/step))+1
    return tuple(round(low+step*index, 6) for index in range(count))


def errors_at(logits, labels, threshold):
    """The number of locked-cell errors at one threshold."""
    return int(sum((float(logit) > threshold) != bool(label)
                   for logit, label in zip(logits, labels)))


def select_thresholds(logits_by_board, labels_by_board, targets, step=GRID_STEP):
    """One leave-one-board-out threshold for each target, fit only on the other boards."""
    group = list(logits_by_board)
    grid = threshold_grid([value for board in group for value in logits_by_board[board]], step)
    thresholds = {}
    for target in targets:
        others = [board for board in group if board != target]
        scored = sorted((sum(errors_at(logits_by_board[board], labels_by_board[board], threshold)
                             for board in others), abs(threshold), threshold)
                        for threshold in grid)
        fit_errors, _, threshold = scored[0]
        thresholds[target] = {
            "threshold": threshold, "fit_errors": fit_errors, "fit_boards": others,
            "target_errors_at_new": errors_at(logits_by_board[target], labels_by_board[target], threshold),
            "target_errors_at_zero": errors_at(logits_by_board[target], labels_by_board[target], 0.0),
            "fit_tie_count": sum(1 for entry in scored if entry[0] == fit_errors),
        }
    return thresholds


def apply_thresholds(thresholds, logits_by_board, labels_by_board):
    """Per-board errors and counts for one threshold map; boards absent from the map use `0`."""
    per_board = {board: errors_at(logits_by_board[board], labels_by_board[board],
                                 thresholds.get(board, 0.0))
                 for board in logits_by_board}
    false_positive = sum(1 for board in logits_by_board
                         for logit, label in zip(logits_by_board[board], labels_by_board[board])
                         if float(logit) > thresholds.get(board, 0.0) and not label)
    false_negative = sum(1 for board in logits_by_board
                         for logit, label in zip(logits_by_board[board], labels_by_board[board])
                         if float(logit) <= thresholds.get(board, 0.0) and label)
    return {"per_board": per_board, "errors": false_positive+false_negative,
            "false_positive": false_positive, "false_negative": false_negative,
            "exact": int(sum(value == 0 for value in per_board.values()))}


def oracle_threshold(logits, labels, step=GRID_STEP):
    """The label-selected best threshold on one board, as a diagnostic only; never a claim."""
    grid = threshold_grid(logits, step)
    scored = sorted((errors_at(logits, labels, threshold), abs(threshold), threshold)
                    for threshold in grid)
    count, _, threshold = scored[0]
    return {"threshold": threshold, "errors": count}
