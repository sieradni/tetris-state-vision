"""EXP-047: the exactness price list - what per-cell error does the release gate need?

The record's own arithmetic assumes a board is `200` independent bits, so a `95%` exact gate needs
`0.026%` per-cell error (EXACTNESS_ARITHMETIC section 1). That assumption is falsified by every
legal structure a board has, and EXP-035's only attempt at exploiting it used a column prefix, which
is *not* a legal constraint: the simulator's own boards contain covered holes (`play.py`: "ordinary
stacks and garbage holes survive"), so that decoder could not represent the truth board on any board
with an overhang. This instrument measures the curve instead of assuming the product.

Three decoders, declared here and fixed before the run:

- `identity` - the reader's own `m > 0` crossing. The control.
- `support` - maximum likelihood over boards in which **every 4-connected component of occupied cells
  touches the floor**. That is the one structural invariant the corpus itself guarantees
  (`corpus_validity.support_stats`, and `corpus_audit` fails a board that violates it). The solve is
  a deterministic descent: while an unsupported component exists, resolve it by whichever of
  (a) emptying the component or (b) filling the cheapest single-column support run beneath it
  raises the log-likelihood energy least; ties resolve to removal. No per-cell decision changes
  except where the board is provably invalid, no parameter is fitted and no label is read.
- `prefix` - EXP-035's column-prefix decoder, reproduced exactly, as the **wrong-constraint
  control**. It is expected to lose on any board with a hole, and measuring that is the point.

The reader is modelled by a declared Gaussian margin per cell: `m ~ N(+mu, s)` on occupied truth,
`N(-mu, s)` on empty truth, with `mu = s * Phi^-1(e)` so the per-cell error rate is exactly `e`. Two
margin widths are declared, `s = 1.0` (the primary) and `s = 3.0` (an overconfident reader, whose
errors sit further from the crossing and are therefore *harder* for a constraint to recover - the
pessimistic arm).

Neither decoder is a product: they are measurement instruments, labelled as such. MODEL_DESIGN S3's
learned validity prior is the admitted form of this mechanism.

Finite and bounded: `boards x rates x margin widths x draws` decodes, counted as it runs.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

ROWS, COLUMNS = 20, 10
CELLS = ROWS*COLUMNS
SEED = 20261026
TRIAL = "EXP-046"
SPACE = "v4b"
# Declared before the run. `0.0026` is the release gate's own per-cell requirement, `0.0054` the
# information ceiling's measured error (M48), `0.0427`/`0.0630`/`0.117667` the three committed reads.
RATES = (0.0, 0.0026, 0.005, 0.0054, 0.01, 0.02, 0.0427, 0.063, 0.10, 0.117667, 0.15)
MEASURED_POINTS = {"information_ceiling_m48": 0.0054, "incumbent_granted": 0.0427,
                   "incumbent_stage": 0.063, "baseline_240_1024_stage": 0.117667}
WIDTHS = (1.0, 3.0)
DRAWS = 40
ARMS = ("identity", "support", "prefix")
GATE_EXACT = 0.95
DECLARED_BOARDS = 15
DECLARED_CLIENTS = 3
CEILING_BYTES = 1024*1024**2
MAX_WORK = len(RATES)*len(WIDTHS)*DRAWS*len(ARMS)*DECLARED_BOARDS


def index(row, column):
    return row*COLUMNS+column


def components(board):
    """4-connected components of occupied cells, bottom-first indices."""
    seen, comps = set(), []
    for start in range(CELLS):
        if not board[start] or start in seen:
            continue
        seen.add(start)
        stack, comp = [start], []
        while stack:
            cell = stack.pop()
            comp.append(cell)
            row, column = divmod(cell, COLUMNS)
            for neighbour in (index(row-1, column) if row > 0 else -1,
                              index(row+1, column) if row < ROWS-1 else -1,
                              index(row, column-1) if column > 0 else -1,
                              index(row, column+1) if column < COLUMNS-1 else -1):
                if neighbour >= 0 and board[neighbour] and neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        comps.append(comp)
    return comps


def unsupported_components(board):
    return [comp for comp in components(board) if not any(cell//COLUMNS == 0 for cell in comp)]


def supported(board):
    """The corpus's own invariant: every occupied component reaches the floor."""
    return not unsupported_components(board)


def energy(board, margin):
    """`-sum(m)` over occupied cells. Only differences matter, so the empty term is a constant."""
    return -sum(margin[cell] for cell in range(CELLS) if board[cell])


def decode_support(margin, free):
    """Max-likelihood board under the support invariant, by deterministic descent.

    `free` marks cells the instrument may change (known and information-bearing). Unknown cells
    carry `margin == 0` and are never scored, but may be used as support.
    """
    board = [margin[cell] > 0 for cell in range(CELLS)]
    for _ in range(4*CELLS):
        floating = unsupported_components(board)
        if not floating:
            break
        comp = floating[0]
        removal = sum(margin[cell] for cell in comp)              # energy change if emptied
        best_path, best_cost = None, None
        for column in {cell % COLUMNS for cell in comp}:
            bottom = min(cell//COLUMNS for cell in comp if cell % COLUMNS == column)
            path = [index(row, column) for row in range(bottom) if not board[index(row, column)]]
            cost = -sum(margin[cell] for cell in path)            # energy change if filled
            if best_cost is None or cost < best_cost:
                best_path, best_cost = path, cost
        if best_path is not None and best_cost < removal:
            for cell in best_path:
                if free[cell]:
                    board[cell] = True
        else:
            for cell in comp:
                if free[cell]:
                    board[cell] = False
    return board


def decode_prefix(margin):
    """EXP-035's column-prefix decoder: per column, the height minimising expected disagreement."""
    board = [False]*CELLS
    for column in range(COLUMNS):
        probabilities = [_probability(margin[index(row, column)]) for row in range(ROWS)]
        occupied_cost = [0.0]
        for row in range(ROWS):
            occupied_cost.append(occupied_cost[-1]+(1.0-probabilities[row]))
        total_empty = sum(probabilities)
        empty_prefix = [0.0]
        for row in range(ROWS):
            empty_prefix.append(empty_prefix[-1]+probabilities[row])
        best_height, best_cost = 0, None
        for height in range(ROWS+1):
            cost = occupied_cost[height]+(total_empty-empty_prefix[height])
            if best_cost is None or cost < best_cost-1e-12:
                best_height, best_cost = height, cost
        for row in range(best_height):
            board[index(row, column)] = True
    return board


def _probability(margin_value):
    if margin_value >= 50:
        return 1.0
    if margin_value <= -50:
        return 0.0
    return 1.0/(1.0+math.exp(-margin_value))


def draw_margins(truth, known, rate, width, seed_text):
    """A declared Gaussian-margin reader whose per-cell error rate is exactly `rate`."""
    rng = random.Random(seed_text)
    if rate <= 0.0:
        return [((1.0 if truth[cell] else -1.0) if known[cell] else 0.0) for cell in range(CELLS)]
    mu = -width*NormalDist().inv_cdf(rate)
    margins = []
    for cell in range(CELLS):
        if not known[cell]:
            margins.append(0.0)
            continue
        centre = mu if truth[cell] else -mu
        margins.append(rng.gauss(centre, width))
    return margins


def exact(board, truth, known):
    return all(board[cell] == truth[cell] for cell in range(CELLS) if known[cell])


def holes(truth, known):
    """Empty known cells with occupied material above them in the same column: legal, and the
    structure a column prefix cannot represent."""
    count = 0
    for column in range(COLUMNS):
        occupied_above = False
        for row in range(ROWS-1, -1, -1):
            cell = index(row, column)
            if truth[cell]:
                occupied_above = True
            elif occupied_above and known[cell]:
                count += 1
    return count


def decode_arms(margins, known):
    free = [bool(value) for value in known]
    return {"identity": [value > 0 for value in margins],
            "support": decode_support(margins, free),
            "prefix": decode_prefix(margins)}


def render_boards():
    """The declared held-out population, rendered for its labels only - no model, no forward."""
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image
    import reader_trial_read as trial

    rows = trial.heldout_population(trial=TRIAL)
    boards = []
    for row in rows:
        case = sample_case_v4(row["group_index"], row["view"], row["split"], SEED, space=SPACE)
        prepared = prepare_image(case.frame.image, max_side=512)
        target = targets_for(case.frame.state, prepared)
        occupied = [bool(value) for value in target["occupied"].reshape(-1)]
        known = [bool(value) for value in target["known"].reshape(-1)]
        if len(occupied) != CELLS:
            raise ValueError("the label window is not one 10x20 board")
        boards.append({"name": row["name"], "client": case.record["client"],
                       "pixels_sha256": case.record["image_pixels_sha256"],
                       "occupied": occupied, "known": known,
                       "known_cells": sum(known), "holes": holes(occupied, known)})
    return boards


def curve(boards, work):
    """Exact-board rate per (rate, width) for the three declared decoders."""
    table = {}
    for rate in RATES:
        for width in WIDTHS:
            counts = {arm: 0 for arm in ARMS}
            per_board = {arm: [] for arm in ARMS}
            for board in boards:
                exacts = {arm: 0 for arm in ARMS}
                for draw in range(DRAWS):
                    margins = draw_margins(board["occupied"], board["known"], rate, width,
                                           f"{board['name']}|{rate}|{width}|{draw}")
                    for arm, decoded in decode_arms(margins, board["known"]).items():
                        work[0] += 1
                        hit = int(exact(decoded, board["occupied"], board["known"]))
                        counts[arm] += hit
                        exacts[arm] += hit
                for arm in ARMS:
                    per_board[arm].append(round(exacts[arm]/DRAWS, 6))
            total = len(boards)*DRAWS
            table[f"{rate}|{width}"] = {
                "rate": rate, "width": width, "decodes": total,
                "exact_rate": {arm: round(counts[arm]/total, 6) for arm in ARMS},
                "gain_over_identity": (None if not counts["identity"] else
                                       round(counts["support"]/counts["identity"], 6)),
                "arithmetic_product": round(
                    sum((1.0-rate)**board["known_cells"] for board in boards)/len(boards), 9),
                "per_board_exact_rate": per_board}
    return table


def crossing_95(table, width):
    """The per-cell error at which the support decoder first reaches the gate, interpolated in log e."""
    points = sorted((row["rate"], row["exact_rate"]["support"])
                    for key, row in table.items() if row["width"] == width and row["rate"] > 0)
    if not points or max(rate for _, rate in points) < GATE_EXACT:
        return {"reaches_gate": False, "per_cell_error": None,
                "best": max((value for _, value in points), default=None)}
    for (low_e, low_rate), (high_e, high_rate) in zip(points, points[1:]):
        if low_rate >= GATE_EXACT:
            return {"reaches_gate": True, "per_cell_error": low_e, "interpolated": False}
        if high_rate >= GATE_EXACT:
            share = (GATE_EXACT-low_rate)/(high_rate-low_rate)
            return {"reaches_gate": True,
                    "per_cell_error": round(low_e*((high_e/low_e)**share), 9),
                    "interpolated": True}
    return {"reaches_gate": False, "per_cell_error": None,
            "best": max(value for _, value in points)}


def main():
    from probe_model import require_bounded_job

    ceiling = require_bounded_job()
    if ceiling != CEILING_BYTES:
        raise ValueError("this instrument must run at its declared 1,024 MiB ceiling")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("a report already exists at that path")

    boards = render_boards()
    work = [0]
    table = curve(boards, work)
    if work[0] > MAX_WORK:
        raise ValueError("the decode budget was exceeded")
    if len(boards) != DECLARED_BOARDS:
        raise ValueError(f"the population is {len(boards)} boards, not the declared {DECLARED_BOARDS}")

    hole_boards = [board["name"] for board in boards if board["holes"]]
    zero = table["0.0|1.0"]
    zero3 = table["0.0|3.0"]
    gates = {
        "run_complete": {"passed": work[0] <= MAX_WORK,
                         "detail": f"{work[0]} decodes of {MAX_WORK}"},
        "population_identity": {
            "passed": (len(boards) == DECLARED_BOARDS
                       and len({board["client"] for board in boards}) == DECLARED_CLIENTS
                       and len({board["pixels_sha256"] for board in boards}) == DECLARED_BOARDS
                       and all(board["known_cells"] for board in boards)),
            "detail": (f"{len(boards)} boards, {len({board['client'] for board in boards})} clients, "
                       f"min known_cells {min(board['known_cells'] for board in boards)}")},
        "instrument_identity": {
            # At zero noise the identity and support decoders must reproduce the truth on every
            # board; the wrong-constraint control must fail exactly on the boards with a hole.
            "passed": (zero["exact_rate"]["identity"] == 1.0 and zero["exact_rate"]["support"] == 1.0
                       and zero["per_board_exact_rate"]["support"] == [1.0]*DECLARED_BOARDS
                       and zero["exact_rate"]["prefix"]
                       == round((DECLARED_BOARDS-len(hole_boards))/DECLARED_BOARDS, 6)),
            "detail": (f"zero-noise exact: identity {zero['exact_rate']['identity']}, "
                       f"support {zero['exact_rate']['support']}, prefix "
                       f"{zero['exact_rate']['prefix']} on {len(hole_boards)} hole-bearing boards")},
        "monotone_in_noise": {
            "passed": all(
                (table[f"{RATES[i]}|{width}"]["exact_rate"]["support"]
                 >= table[f"{RATES[i+1]}|{width}"]["exact_rate"]["support"]-1e-9)
                for width in WIDTHS for i in range(len(RATES)-1)),
            "detail": "the support decoder's exact rate is non-increasing in the error rate"},
    }
    gates_ok = all(block["passed"] for block in gates.values())

    measured = {}
    for name, rate in MEASURED_POINTS.items():
        row = table[f"{rate}|1.0"]
        measured[name] = {"per_cell_error": rate,
                          "exact_rate": row["exact_rate"],
                          "arithmetic_product": row["arithmetic_product"]}

    report = {
        "status": "passed" if gates_ok else "failed",
        "instrument": "exp047-exactness-price",
        "trial": TRIAL, "space": SPACE, "seed": SEED,
        "declared_receipt": args.receipt,
        "declared_memory_bytes": ceiling,
        "decides": ("the per-cell error at which a true-constraint decoder reaches the 95% exact "
                    "release gate, and whether the column-prefix decoder EXP-035 measured was a "
                    "test of structure or a control that had to lose"),
        "rule": {
            "identity": "board = margin > 0 (the reader's own 0.0 crossing)",
            "support": ("maximum likelihood under 'every 4-connected component of occupied cells "
                        "touches the floor' - the corpus's own validity invariant - by "
                        "deterministic descent; ties resolve to removal"),
            "prefix": "EXP-035's per-column expected-disagreement prefix decoder",
            "noise": ("per cell, N(+mu, s) on occupied truth and N(-mu, s) on empty truth with "
                      "mu = s*Phi^-1(e), so the error rate is exactly e; unknown cells carry "
                      "margin 0 and are neither scored nor changed"),
            "exact": "every known cell correct; unknown cells are neither scored nor predicted",
            "arms_are_instruments": "no decoder here is a product path; MODEL_DESIGN S3's learned "
                                    "validity prior is the admitted form"},
        "population": {
            "cases": len(boards), "decides_boards": DECLARED_BOARDS,
            "clients": sorted({board["client"] for board in boards}),
            "known_cells": sum(board["known_cells"] for board in boards),
            "boards_with_holes": hole_boards,
            "hole_cells": sum(board["holes"] for board in boards),
            "label_source": "the committed sampler's own targets; no model and no forward pass",
            "per_board": [{key: board[key] for key in
                           ("name", "client", "pixels_sha256", "known_cells", "holes")}
                          for board in boards]},
        "curve": table,
        "crossing_95": {str(width): crossing_95(table, width) for width in WIDTHS},
        "measured_points": measured,
        "gates": gates,
        "work_items": work[0],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"],
                      "crossing_95": report["crossing_95"],
                      "zero_noise": {"identity": zero["exact_rate"]["identity"],
                                     "support": zero["exact_rate"]["support"],
                                     "prefix": zero["exact_rate"]["prefix"]},
                      "measured_points": {name: block["exact_rate"]["support"]
                                          for name, block in measured.items()},
                      "gates": {name: block["passed"] for name, block in gates.items()}},
                     indent=2))
    return 0 if gates_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
