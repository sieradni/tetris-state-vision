"""EXP-138: what does a refused cell do to the board's answer?

EXP-137 closed the *signal* question: the interior spread is refused as an uncertainty head, and the
ranking a refusal rule would need already exists in the shipped margin (`0.8167` pooled, `0.8371`
median per board).  What the record does not have is a measured *rule*: the only one it offers drops
the least-certain decile before scoring and moves pooled F1 `0.4556` -> `0.4470`.  This card asks the
question "unknown is not empty" has never been asked at board level - if the refused cell is carried
as an unknown and then *decided by the board's own structure*, rather than deleted from the answer,
does the board read better?

Every arm acts on exactly the refused set EXP-137 measured (`margin >= quantile(margin[visible], 0.1)`),
so the only thing that changes between them is what a refused cell does:

* ``base``         - the shipped read at the shipped `0.0` crossing: the admission gate;
* ``drop``         - EXP-137's incumbent rule, the refused decile deleted from scoring;
* ``third``        - the card's claim: the refused decile carried as unknown and decided by the
  column-surface constraint below, scored on the whole board;
* ``occupied``     - declared diagnostic: "unknown is not empty" taken literally, refused cell = occupied;
* ``monotone_all`` - declared attribution control: the same constraint fitted on *every* cell and
  applied to every cell, so the run can say whether a gain belongs to the refusal or to the constraint.

The constraint is the only structural prior a board offers without labels: a column's pile has one
surface, so a column is a bottom prefix of occupied cells.  It is *not* free - this population carries
holes (an empty cell above an occupied one) on `71` of `120` boards, `5.5%` of cells - and the report
measures that rate on every board rather than assuming the prior holds.  The per-column cut is the
maximum-agreement breakpoint over the given evidence cells (no labels, no threshold, no fitted
parameter), and a tie goes to the lowest cut.

A deterministic rule is an *instrument* here, never a shipped reader (AGENTS rule 3): the card measures
whether the information exists, and a pass would price a learned head that consumes the same state.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, occupancy_at_frame
from tetris_vision.state import Lattice
from exp135_head_at_frame import (ARCHETYPE_ORDER, corrected, f1, lattice_dict,
                                  truth_grid)
from exp136_fourwide_mechanism import interior_std

ARMS = ("own", "corrected", "truth")
RULED = ("own", "truth")
BOARDS = 40
COVERAGE = 0.9
BASELINE = 0.4556379977009091
INCUMBENT_DROP = 0.447011
BAR = {"frame": "own",
       "baseline_pooled_f1": BASELINE,
       "incumbent_drop_pooled_f1": INCUMBENT_DROP,
       "gain_min": 0.020,
       "board_median_gain_min": 0.020,
       "client_median_gain_min": 0.0,
       "client_share_max": 0.50,
       "truth_frame_gain_min": 0.020,
       "attribution_slack": 0.020,
       "note": ("the shipped frame carries the gain bar; `0.020` is this programme's F1 claim floor. "
                "The board median and the per-client median stop one client carrying a pooled pass "
                "(EXP-137's failure), the truth-frame bar stops the gain being an artefact of which "
                "frame's boundary a cell straddles, and the attribution slack stops a constraint that "
                "never needs a refusal from being credited to the refusal")}


def surface_cut(logits, evidence):
    """Per-column maximum-agreement breakpoint under 'a column's pile is one surface'.

    For a cut `k` the column reads occupied at `r < k` and empty at `r >= k`, so the evidence cells'
    agreement is `sum_{r<k} l[r] - sum_{r>=k} l[r]`.  Prefix sums give every cut exactly; a tie goes to
    the lowest cut (the reading that claims least), which makes the rule deterministic without tuning.
    """
    rows, columns = logits.shape
    cuts = np.zeros(columns, dtype=np.int64)
    for column in range(columns):
        weights = np.where(evidence[:, column], logits[:, column], 0.0)
        if not evidence[:, column].any():
            cuts[column] = rows if logits[:, column].mean() > 0 else 0
            continue
        total = float(weights.sum())
        prefix = np.concatenate(([0.0], np.cumsum(weights)))
        score = prefix-(total-prefix)
        cuts[column] = int(np.flatnonzero(score >= score.max()-1e-12)[0])
    return cuts


def constrained(logits, evidence, applied):
    """The constraint's decision where `applied`, the read's own sign everywhere else."""
    cuts = surface_cut(logits, evidence)
    surface = np.arange(logits.shape[0])[:, None] < cuts[None, :]
    return np.where(applied, surface, logits > 0)


def holes(truth):
    """Empty cells with an occupied cell beneath them: where the column-surface prior is false."""
    return int((~truth[1:, :] & truth[:-1, :]).sum())


def is_monotone(truth):
    for column in range(truth.shape[1]):
        occupied = np.flatnonzero(truth[:, column])
        if occupied.size and int(occupied.max()-occupied.min()+1) != occupied.size:
            return False
    return True


def json_ready(value):
    """A report that crosses the file boundary as plain JSON (V-364).

    A numpy scalar is not a JSON value: `np.bool_` reached the report through a comparison and the
    whole run's numbers were lost at the write, after every read had been paid for.  Converting at
    the boundary - rather than sprinkling casts at each site - is the standing guard.
    """
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    return value


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def previous_boards():
    path = ROOT / "docs/exp135-head-at-frame.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return {(board["client"], board["seed"]): {arm: board[arm]["board_f1"] for arm in ARMS}
            for board in report.get("boards_detail", []) if board.get("held_out")}


def pooled_f1(pairs):
    return f1(np.concatenate([truth for truth, _ in pairs]),
              np.concatenate([predicted for _, predicted in pairs]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp138-refusal-rule.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    model = ImageParser.from_checkpoint(arguments.checkpoint)
    previous = previous_boards()
    started = time.perf_counter()
    boards = []
    collected = {frame: {name: [] for name in ("base", "third", "drop", "occupied", "monotone_all")}
                 for frame in RULED}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            pixels = np.asarray(drawn.image.convert("RGB"), dtype=np.float64)
            truth = truth_grid(drawn.state)
            truth_frame = lattice_dict(drawn.state.board.lattice)
            own = occupancy_at_frame(model, drawn.image, None)
            granted = {"own": None,
                       "corrected": (None if own["lattice"] is None
                                     else corrected(lattice_dict(own["lattice"]))),
                       "truth": Lattice(*(tuple(truth_frame[key]) for key in ("origin", "u", "v")))}
            record = {"client": client.name, "held_out": True, "seed": seed,
                      "occupied": int(truth.sum()), "holes": holes(truth),
                      "column_monotone_truth": is_monotone(truth), "arms": {}}
            for arm in ARMS:
                cells = (own if arm == "own" else occupancy_at_frame(model, drawn.image, granted[arm]))
                visible = cells["visible"].numpy()
                logits = cells["logits"].numpy()
                base = (logits > 0) & visible
                margin = np.abs(logits)
                refused = visible & (margin < np.quantile(margin[visible], 1.0-COVERAGE))
                frame = lattice_dict(cells["lattice"]) if cells["lattice"] is not None else None
                spread = interior_std(pixels, frame) if frame is not None else np.zeros_like(margin)
                arm_record = {"f1_at_zero": f1(truth, base),
                              "spread_on_error": (float(spread[(base != truth) & visible].mean())
                                                  if ((base != truth) & visible).any() else None)}
                if arm in RULED:
                    third = constrained(logits, visible & ~refused, refused)
                    occupied = np.where(refused, True, base)
                    monotone_all = constrained(logits, visible, visible)
                    drop = f1(truth[~refused], base[~refused])
                    arm_record.update({
                        "f1_drop": drop, "f1_third": f1(truth, third),
                        "f1_occupied": f1(truth, occupied),
                        "f1_monotone_all": f1(truth, monotone_all),
                        "refused_cells": int(refused.sum()),
                        "base_hits_on_refused": int((base[refused] == truth[refused]).sum()),
                        "third_hits_on_refused": int((third[refused] == truth[refused]).sum()),
                        "third_flips": int((third[refused] != base[refused]).sum())})
                    collected[arm]["base"].append((truth, base))
                    collected[arm]["third"].append((truth, third))
                    collected[arm]["drop"].append((truth[~refused], base[~refused]))
                    collected[arm]["occupied"].append((truth, occupied))
                    collected[arm]["monotone_all"].append((truth, monotone_all))
                record["arms"][arm] = arm_record
            boards.append(record)
        print(f"  {client.name} {arguments.boards}/{arguments.boards}", flush=True)

    differences = []
    if previous is not None:
        for board in boards:
            reference = previous.get((board["client"], board["seed"]))
            if reference is None:
                continue
            for arm in ARMS:
                differences.append(abs(reference[arm]-board["arms"][arm]["f1_at_zero"]))
    admission = {"boards": len(boards), "arms": len(ARMS),
                 "held_out_only": all(board["held_out"] for board in boards),
                 "reproduced_exp135_baseline": bool(differences and max(differences) <= 1e-9),
                 "max_absolute_difference": (max(differences) if differences else None),
                 "compared": len(differences)}

    totals = {frame: {name: float(pooled_f1(pairs)) for name, pairs in arms.items()}
              for frame, arms in collected.items()}
    shipped = totals[BAR["frame"]]
    baseline_gate = bool(abs(shipped["base"]-BAR["baseline_pooled_f1"]) <= 1e-12)
    incumbent_gate = bool(abs(shipped["drop"]-BAR["incumbent_drop_pooled_f1"]) <= 1e-6)

    gain = shipped["third"]-shipped["base"]
    board_gains = [board["arms"][BAR["frame"]]["f1_third"]-board["arms"][BAR["frame"]]["f1_at_zero"]
                   for board in boards]
    clients = {}
    for client in REAL_MATCH_CLIENTS_V4:
        if not client.held_out:
            continue
        rows = [board for board in boards if board["client"] == client.name]
        board_gain = [row["arms"][BAR["frame"]]["f1_third"]-row["arms"][BAR["frame"]]["f1_at_zero"]
                      for row in rows]
        clients[client.name] = {
            "boards": len(rows),
            "board_gain_median": float(np.median(board_gain)),
            "board_gain_mean": float(np.mean(board_gain)),
            "boards_improved": int(sum(1 for value in board_gain if value > 0)),
            "base_median": float(np.median([row["arms"][BAR["frame"]]["f1_at_zero"] for row in rows])),
            "third_median": float(np.median([row["arms"][BAR["frame"]]["f1_third"] for row in rows])),
            "refused_hit_rate_base": (float(np.mean([
                row["arms"][BAR["frame"]]["base_hits_on_refused"]
                /max(1, row["arms"][BAR["frame"]]["refused_cells"]) for row in rows]))),
            "refused_hit_rate_third": (float(np.mean([
                row["arms"][BAR["frame"]]["third_hits_on_refused"]
                /max(1, row["arms"][BAR["frame"]]["refused_cells"]) for row in rows]))),
            "spread_on_error_median": float(np.median([
                row["arms"][BAR["frame"]]["spread_on_error"] for row in rows
                if row["arms"][BAR["frame"]]["spread_on_error"] is not None] or [0.0])),
        }
        # Pooled per-client gain: the same pooling the pooled bar uses, restricted to one client.
        frames = collected[BAR["frame"]]
        index = [position for position, board in enumerate(boards) if board["client"] == client.name]
        client_base = f1(np.concatenate([frames["base"][position][0] for position in index]),
                         np.concatenate([frames["base"][position][1] for position in index]))
        client_third = f1(np.concatenate([frames["third"][position][0] for position in index]),
                          np.concatenate([frames["third"][position][1] for position in index]))
        clients[client.name]["pooled_gain"] = float(client_third-client_base)
    gains = [entry["pooled_gain"] for entry in clients.values()]
    total_gain = float(sum(gains))
    share = (float(max(gains)/total_gain) if total_gain > 0 else 1.0)

    checks = {
        "pooled_gain": float(gain),
        "board_median_gain": float(np.median(board_gains)),
        "boards_improved": int(sum(1 for value in board_gains if value > 0)),
        "client_median_gain_min": float(min(entry["board_gain_median"] for entry in clients.values())),
        "client_share_max": share,
        "truth_frame_gain": float(totals["truth"]["third"]-totals["truth"]["base"]),
        "attribution_gap": float(shipped["third"]-shipped["monotone_all"]),
        "spread_comparison": float(shipped["third"]-shipped["occupied"]),
    }
    clears = bool(baseline_gate and incumbent_gate
                  and checks["pooled_gain"] >= BAR["gain_min"]
                  and checks["board_median_gain"] >= BAR["board_median_gain_min"]
                  and checks["client_median_gain_min"] >= BAR["client_median_gain_min"]
                  and checks["client_share_max"] <= BAR["client_share_max"]
                  and checks["truth_frame_gain"] >= BAR["truth_frame_gain_min"]
                  and checks["attribution_gap"] >= -BAR["attribution_slack"])
    report = {"experiment": "EXP-138", "git": git_state(),
              "question": ("does carrying a refused cell as an unknown, decided by the board's "
                           "column-surface constraint, beat deleting it by at least 0.020 pooled F1?"),
              "bar": BAR, "checks": checks,
              "gates": {"baseline_reproduced_exactly": bool(baseline_gate),
                        "incumbent_drop_reproduced": bool(incumbent_gate),
                        "baseline_pooled": shipped["base"], "drop_pooled": shipped["drop"]},
              "verdict": "clears" if clears else "refused",
              "admission": admission, "totals": totals, "clients": clients,
              "population": {"boards": len(boards),
                             "column_monotone_truth": int(sum(1 for board in boards
                                                             if board["column_monotone_truth"])),
                             "hole_cells": int(sum(board["holes"] for board in boards)),
                             "hole_rate": float(sum(board["holes"] for board in boards)
                                                /(len(boards)*200))},
              "boards_detail": boards, "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        try:
            written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        except json.JSONDecodeError:
            written = None
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(report), indent=1)+"\n", encoding="utf-8",
                    newline="\n")
    print(json.dumps({"admission": admission, "gates": report["gates"], "checks": checks,
                      "verdict": report["verdict"], "totals": totals}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
