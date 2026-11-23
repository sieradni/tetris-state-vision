"""EXP-037: is the stage's per-client error a per-client basis offset, or per-board?

V-249's closed entry names the next hypothesis: the deterministic teacher's `2.612290`-cell mix error
is a *per-client basis* error, so a mix-validated per-client correction is the next test, admitted
against `docs/evidence/teacher-mix-v4.json`. That artifact carries a scalar `cells` and `cases` per
client, not a basis transform, so the correction cannot be *applied* from it - and this card does not
pretend otherwise. It measures the decomposition instead, on the same held-out boards, with the same
stage read that produced `0.847703`:

- **identity cell:** the stage condition re-scored here must reproduce `0.847703` at the `0.0`
  crossing to `1e-9`, or the card is void;
- **per-board offset:** for every board, the mean displacement between its stage basis and the target
  lattice, as a vector in target cell units (the same maths as `cell_displacement`, kept as a vector);
- **decomposition:** the share of total squared offset explained by each client's mean offset, the
  per-client offset magnitudes, and the within-client spread.

A per-client correction is the right shape only if the between-client share clears half the error and
at least one client's mean offset is a full cell. Neither number is fitted here: `0.50` and `1.0` are
declared on the card before the run.

Read-only: no training, no target used by any fitted quantity, no threshold, no weights written. The
target lattice enters only as the measurement's reference, exactly as it does in `cell_displacement`.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_convention_read as convention  # noqa: E402
import reader_lattice_read as base  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-037"
DECLARED = read.TRIALS[TRIAL]["decomposition"]
CONDITION = DECLARED["condition"]
JOURNAL = DECLARED["journal"]


def plan(seed=20261026):
    """The resolved contract, computed without a render, a model or torch."""
    heldout = read.heldout_population(trial=TRIAL)
    return {"trial": TRIAL, "space": read.SPACE, "seed": seed, "condition": CONDITION,
            "decides": ("whether the stage's per-client error is a per-client basis offset or a "
                        "per-board error, when no per-client transform exists to apply"),
            "populations": {"heldout": len(heldout),
                            "heldout_clients": sorted({row["client"] for row in heldout})},
            "baseline_f1": DECLARED["baseline_f1"], "share_floor": DECLARED["share_floor"],
            "offset_floor_cells": DECLARED["offset_floor_cells"],
            "budgets": read.TRIALS[TRIAL]["budgets"],
            "verdicts": ["basis-shared", "basis-per-board"]}


def offset_vector(predicted, target, prepared, rows=20, columns=10):
    """Mean per-cell displacement as a vector in target cell units (same maths as cell_displacement)."""
    import torch

    width, height = base.pixels_per_unit(prepared)
    scale = torch.tensor([width, height], dtype=torch.float64)

    def basis(lattice):
        return base.as_basis(lattice)*scale

    p, t = basis(predicted), basis(target)
    axes = torch.stack((t[1], t[2]), dim=1)
    # cell_displacement averages the per-cell *norms*; the vector keeps the same mean of the cell
    # vectors. Averaging the norms and the vectors together keeps the two magnitudes identical.
    total = torch.zeros((), dtype=torch.float64)
    offset = torch.zeros(2, dtype=torch.float64)
    for row in range(rows):
        for column in range(columns):
            centre = (column+.5)*t[1]+(row+.5)*t[2]
            delta = (p[0]+(column+.5)*p[1]+(row+.5)*p[2])-(t[0]+centre)
            cell = torch.linalg.solve(axes, delta)
            total = total+cell.square().sum().sqrt()
            offset = offset+cell
    return {"cells": float(total/(rows*columns)),
            "offset": [float(offset[0]/(rows*columns)), float(offset[1]/(rows*columns))]}


def decompose(rows):
    """Between-client share of squared offset, per-client means and within-client spread."""
    clients = {}
    for row in rows:
        clients.setdefault(row["client"], []).append(row["offset"])
    total = sum(x*x+y*y for row in rows for x, y in [row["offset"]])
    between = 0.0
    report = {}
    for client, offsets in clients.items():
        mx = sum(v[0] for v in offsets)/len(offsets)
        my = sum(v[1] for v in offsets)/len(offsets)
        between += len(offsets)*(mx*mx+my*my)
        spread = sum((v[0]-mx)**2+(v[1]-my)**2 for v in offsets)
        report[client] = {"cases": len(offsets), "mean_offset": [round(mx, 6), round(my, 6)],
                          "mean_offset_cells": round((mx*mx+my*my)**.5, 6),
                          "within_spread_cells": round((spread/len(offsets))**.5, 6)}
    return {"total_squared_cells": round(total, 6),
            "between_client_share": round(between/total, 6) if total else None,
            "max_client_offset_cells": round(max(v["mean_offset_cells"] for v in report.values()), 6)
            if report else None,
            "clients": report}


def decide(decomposition, share_floor=None, offset_floor=None):
    """The pre-registered rule: a declared share, a declared offset, one verdict."""
    share_floor = DECLARED["share_floor"] if share_floor is None else share_floor
    offset_floor = DECLARED["offset_floor_cells"] if offset_floor is None else offset_floor
    share = decomposition["between_client_share"]
    worst = decomposition["max_client_offset_cells"]
    shared = share is not None and worst is not None and share >= share_floor and worst >= offset_floor
    return {"verdict": "basis-shared" if shared else "basis-per-board",
            "share_floor": share_floor, "offset_floor_cells": offset_floor,
            "share": share, "max_client_offset_cells": worst,
            "rule": (f"a per-client correction is the right shape only when the between-client share "
                     f"is at least {share_floor} and one client's mean offset is at least "
                     f"{offset_floor} cell")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--run", default=DECLARED["source_run"])
    parser.add_argument("--output", default=str(JOURNAL))
    args = parser.parse_args(argv)

    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    from m2_stream_v4 import sample_case_v4

    started = time.time()
    identity, model = base.identity(args.run)
    model.eval()
    seed = DECLARED["seed"]
    sample = lambda group, view, split: sample_case_v4(group, view, split, seed, space=read.SPACE)
    population = read.heldout_population(trial=TRIAL)
    records, rows, dropped = [], [], []
    for row in population:
        try:
            case = sample(row["group_index"], row["view"], row["split"])
            record, facts = convention.score_case(model, row, case, CONDITION)
        except (ValueError, RuntimeError) as error:
            dropped.append({"case": row["name"], "client": row.get("client"),
                            "reason": str(error)[:200]})
            continue
        records.append(record)
        from tetris_vision.losses import targets_for
        from tetris_vision.preprocess import prepare_image
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        target = targets_for(case.frame.state, prepared)
        stage_basis, _flipped, _facts = convention.bases(case.frame.image, prepared)
        offset = offset_vector(stage_basis, base.list_basis(target["lattice"]), prepared)
        rows.append({"name": row["name"], "client": row["client"], "cells": offset["cells"],
                     "offset": offset["offset"], "displacement_cells": facts["displacement_cells"]})

    decomposition = decompose(rows)
    full = read._pooled(records, 0.0)
    f1 = read.f1(*full)
    gates = {
        "identity": {"passed": f1 is not None
                     and abs(round(f1, 6)-DECLARED["baseline_f1"]) < 1e-9,
                     "detail": f"stage F1 {None if f1 is None else round(f1, 6)} against "
                               f"{DECLARED['baseline_f1']}"},
        "population": {"passed": len(records) == len(population) and not dropped,
                       "detail": f"{len(records)} of {len(population)} boards read, "
                                 f"{len(dropped)} excluded"},
        # The vector extraction must be the same maths as cell_displacement, board for board.
        "geometry": {"passed": all(abs(row["cells"]-row["displacement_cells"]) < 1e-9 for row in rows),
                     "detail": "per-board offset magnitude equals the scorer's displacement"},
    }
    decision = decide(decomposition) if all(gate["passed"] for gate in gates.values()) else {
        "verdict": "refused", "reasons": [name for name, gate in gates.items() if not gate["passed"]],
        "rule": "a correctness gate failed, so no metric is claimable"}
    body = {"trial": TRIAL, "condition": CONDITION, "space": read.SPACE, "seed": seed,
            "checkpoint": {"run": args.run, "weights_sha256": identity.get("weights_sha256"),
                           "steps": identity.get("steps"), "status": identity.get("status")},
            "baseline_f1": DECLARED["baseline_f1"], "f1_at_zero": None if f1 is None else round(f1, 6),
            "decomposition": decomposition, "boards": rows,
            "populations": {"heldout": len(population), "clients": sorted({r["client"] for r in rows})},
            "gates": gates, "decision": decision, "dropped": dropped,
            "elapsed_seconds": round(time.time()-started, 3),
            "limitations": ("Synthetic generators only, one checkpoint, one raster per board, one seed. "
                            "The correction is not applied because the committed mix table carries no "
                            "per-client transform; the decomposition is the measured verdict, and the "
                            "score cell is the identity read.")}
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "verdict": decision["verdict"],
                      "decomposition": {k: decomposition[k] for k in
                                        ("between_client_share", "max_client_offset_cells")},
                      "f1_at_zero": body["f1_at_zero"],
                      "gates": {k: v["passed"] for k, v in gates.items()},
                      "elapsed_seconds": body["elapsed_seconds"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
