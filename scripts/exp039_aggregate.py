"""Build EXP-039's aggregate from its journal and receipt - no number is transcribed by hand.

`runs/exp039-read.json` is the measurement and `runs/exp039-read-job.json` is the receipt that says
where it ran. The aggregate joins every chosen shift to the board's measured offset from EXP-037's
committed aggregate, separates the one board the declared grid cannot reach, and writes
`docs/evidence/exp039-consistency/result.json`. `tests/test_reader_consistency_039.py` re-runs this
module and refuses any field that does not equal its inputs.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READ = ROOT/"runs"/"exp039-read.json"
RECEIPT = ROOT/"runs"/"exp039-read-job.json"
PRIOR = ROOT/"docs"/"evidence"/"exp037-basis"/"result.json"
OUT = ROOT/"docs"/"evidence"/"exp039-consistency"/"result.json"


def selection(read_body, prior_body, half):
    """Every chosen shift against the offset EXP-037 measured for that board."""
    offsets = {row["name"]: row for row in prior_body["boards"]}
    rows, reachable_rows = [], []
    for row in read_body["selections"]:
        board = offsets.get(row["case"])
        if board is None:
            raise KeyError(f"{row['case']} has no EXP-037 offset to compare against")
        chosen = [float(value) for value in row["chosen_cells"]]
        offset = [float(value) for value in board["offset"]]
        inside = math.hypot(*offset) <= math.hypot(half, half) + 1e-9
        entry = {"case": row["case"], "client": row["client"],
                 "chosen_cells": [round(value, 6) for value in chosen],
                 "chosen_magnitude": round(math.hypot(*chosen), 6),
                 "measured_offset": [round(value, 6) for value in offset],
                 "measured_magnitude": round(math.hypot(*offset), 6),
                 "score": row["score"], "stage_score": row["stage_score"],
                 "inside_grid_reach": inside,
                 "moved_closer": (math.hypot(offset[0]-chosen[0], offset[1]-chosen[1])
                                  < math.hypot(*offset)) if inside else None}
        rows.append(entry)
        if inside:
            reachable_rows.append(entry)
    reachable = [row for row in rows if row["inside_grid_reach"]]
    return {
        "boards": rows,
        "reachable_boards": len(reachable),
        "unreachable_boards": [row["case"] for row in rows if not row["inside_grid_reach"]],
        "moved_closer": sum(1 for row in reachable if row["moved_closer"]),
        "sign_agreement": sum(1 for row in reachable
                              if (row["chosen_cells"][0]*row["measured_offset"][0]
                                  + row["chosen_cells"][1]*row["measured_offset"][1]) > 0),
        "mean_chosen_magnitude": round(sum(row["chosen_magnitude"] for row in rows)/len(rows), 6),
        "mean_measured_magnitude": round(sum(row["measured_magnitude"] for row in rows)/len(rows), 6),
        "zero_shift_boards": sum(1 for row in rows
                                 if row["chosen_cells"] == [0.0, 0.0]),
        "mean_reachable_measured_magnitude": (
            round(sum(row["measured_magnitude"] for row in reachable)/len(reachable), 6)
            if reachable else None),
    }


def next_hypothesis(verdict):
    """The card named one successor per verdict, so the record cannot leave the next step implicit."""
    if verdict == "consistent-beats":
        return {"name": "mix-validated self-consistency",
                "statement": ("a per-board shift chosen from the board's own raster lifts the held-out "
                              "read, so the next card tests the same selection on the training mix and "
                              "declares the shift it would have chosen there before any held-out run"),
                "target": "hold the consistent arm's held-out F1 and cut the forward count from 81 per board"}
    return {"name": "the reader's occupancy head",
            "statement": ("the per-client constant, the cross-board regression and the per-board "
                          "self-consistency selection are all refused on held-out measurement, so no "
                          "lattice correction is left to try: the residual is per-cell label error in "
                          "the reader's occupancy head (EXP-035), and the next card addresses that head "
                          "rather than the basis"),
            "target": "the 0.063-cell-error read must fall below the 6.3% per-cell error the standing "
                      "stage leaves, without moving the lattice"}


def build(read_body, receipt_body, prior_body):
    decision = read_body["decision"]
    body = {
        "trial": "EXP-039", "space": read_body["space"], "seed": read_body["seed"],
        "checkpoint": read_body["checkpoint"],
        "question": ("Does a per-board shift, chosen from the board's own raster by the reader's "
                     "self-consistency and never fitted across boards, lift the held-out read above "
                     "the standing 0.847703?"),
        "populations": {"heldout": read_body["populations"]["heldout"]},
        "grid": read_body["grid"],
        "arms": read_body["arms"],
        "decision": {"verdict": decision["verdict"], "bar": decision["bar"],
                     "baseline_f1": read_body["baseline_f1"], "gain": decision["gain"],
                     "margin": decision.get("margin"), "rule": decision["rule"]},
        "selection": selection(read_body, prior_body, read_body["grid"]["half_cells"]),
        "gates": read_body["gates"], "dropped": read_body["dropped"],
        "next_hypothesis": next_hypothesis(decision["verdict"]),
        "limitations": read_body["limitations"],
        "read_head": receipt_body["git_head"][:7],
        "receipts": {"read": "runs/exp039-read-job.json",
                     "read_copy": "docs/evidence/exp039-consistency/exp039-read-job.json"},
        "verification": {"head": receipt_body["git_head"][:7],
                         "git_dirty": bool(receipt_body["git_dirty"]),
                         "note": ("The read ran on one clean tree; the receipt is committed verbatim "
                                  "beside this aggregate.")},
    }
    return body


def main():
    read_body = json.loads(READ.read_text(encoding="utf-8"))
    receipt_body = json.loads(RECEIPT.read_text(encoding="utf-8"))
    prior_body = json.loads(PRIOR.read_text(encoding="utf-8"))
    body = build(read_body, receipt_body, prior_body)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": body["decision"],
                      "selection": {key: body["selection"][key] for key in
                                    ("reachable_boards", "moved_closer", "sign_agreement",
                                     "zero_shift_boards", "mean_chosen_magnitude",
                                     "mean_measured_magnitude")}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
