"""Read-only diagnostic: which layer does the M48 ceiling read's false positive belong to?

`docs/M48_GEOMETRY_READ.md` scores the committed 30-statistic locked-occupancy read-out at the target
lattice and records `16` false positives of `2,986` scored cells, all in rows `15`-`19`, with a margin
median of `1.01` against the true positives' `6.41`. The occurrence pattern - no false positive below
row `15`, no false negative anywhere - is what an active-piece or ghost footprint drawn over empty
locked cells would produce, but the committed receipt never joins the errors to the state's layers.

This instrument does exactly that join. It replays the same recipes the ceiling artifact was measured
on (the committed sweep's frozen code), verifies the replayed locked labels equal the committed ones,
verifies the recomputed operating point equals the committed `309/16/0`, and then classifies every
false positive as active, ghost, both, or neither (with Chebyshev-adjacency reported separately). It
also prices the ceiling under a perfect component oracle: the error a locked read would have if the
active and ghost footprints were handed to it, which is the only sense in which those cells are
"not an information limit".

Read-only: no model, no training, no weight, threshold, gate or label change, and no accuracy claim.
Nothing here is a shipped read; the committed read-out remains a teacher and instrument.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))

from pixel_query_deciding_read import population  # noqa: E402
from probe_model import require_bounded_job  # noqa: E402

DECIDING_CASES = 36
NONEMPTY_CASES = 28
FIXED_CELLS = 2986
OCCUPIED_CELLS = 309
FALSE_POSITIVES = 16
FALSE_NEGATIVES = 0
ANCESTRY_GROUPS = 12
EXPECTED_CELLS = 200
FROM_CURRENT = ("scripts/m48_fp_layers.py", "scripts/pixel_ceiling.py", "scripts/pixel_query_deciding_read.py")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def chebyshev(point, cells):
    return min((max(abs(point[0]-c[0]), abs(point[1]-c[1])) for c in cells), default=None)


def main():
    require_bounded_job()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", default="m3-occstack-lever-r2-sweep-r1")
    parser.add_argument("--pixel-ceiling", default="m3-occpix-ceiling-r1-r2")
    parser.add_argument("--reference", default="m3-occscale-registration-r2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()

    ceiling = read(ROOT/"runs"/args.pixel_ceiling/"result.json")
    if ceiling.get("status") != "passed":
        raise ValueError("the committed ceiling read-out is not a passed artifact")
    sweep = read(ROOT/"runs"/args.sweep/"result.json")
    run = ROOT/"runs"/sweep["run"]
    summary = read(run/"summary.json")
    if sweep["weights_sha256"] != summary["checkpoint_sha256"] or ceiling["weights_sha256"] != sweep["weights_sha256"]:
        raise ValueError("the committed read-out, sweep and run disagree about the measured weights")

    cases = ceiling["cases"]
    if len(cases) != NONEMPTY_CASES:
        raise ValueError("the committed read-out did not ship the twenty-eight nonempty boards")
    if any(row["known_cells"] != EXPECTED_CELLS for row in cases):
        raise ValueError("two hundred cells per board are required")
    sweep_cases = {row["sample_id"]: row for row in sweep["cases"] if row["split"] == "training"}
    nonempty = {row["sample_id"] for row in sweep_cases.values() if any(row["occupied"])}
    if {row["sample_id"] for row in cases} != nonempty:
        raise ValueError("the sweep and the ceiling read-out are not one population")

    sys.path[:0] = [str(run/"code"/"scripts"), str(run/"code")]
    sys.dont_write_bytecode = True
    from m2_curriculum import replay_case, sample_for
    from probe_population import RECORDED_TRAINING_GROUPS, training_extension_specs

    base_seed = summary["arguments"]["seed"]
    capacity, max_side = summary["config"]["component_capacity"], summary["max_side"]
    curriculum = summary["curriculum"]
    recipes = {row["sample_id"]: row for row in
               (json.loads(line) for line in (run/"training-probe.jsonl").read_text().splitlines())}
    for spec in training_extension_specs(base_seed, RECORDED_TRAINING_GROUPS, ANCESTRY_GROUPS):
        case = sample_for(spec["group_index"], spec["view"], "training", spec["base_seed"],
                          curriculum=curriculum, component_capacity=capacity, max_side=max_side)
        recipes[case.record["sample_id"]] = json.loads(json.dumps(case.record))
    if set(recipes) != set(sweep_cases):
        raise ValueError("the replayed recipes and the sweep boards are not one population")

    states, label_match = {}, {}
    for row in cases:
        sample_id = row["sample_id"]
        case = replay_case(recipes[sample_id], split="training", curriculum=curriculum,
                           component_capacity=capacity, max_side=max_side)
        state = case.frame.state
        labels = [int(bool(cell.occupied)) for row in state.board.rows for cell in row]
        states[sample_id] = state
        label_match[sample_id] = labels == [int(value) for value in sweep_cases[sample_id]["occupied"]]
    if not all(label_match.values()):
        raise ValueError("the replayed locked labels differ from the committed read-out's labels")

    reference = read(ROOT/"runs"/args.reference/"result.json")
    fixed = population(reference)
    if len(fixed) != FIXED_CELLS:
        raise ValueError("the fixed population is not the declared 2,986 cells")
    order = [row["sample_id"] for row in cases]
    cursor = {sample: index*EXPECTED_CELLS for index, sample in enumerate(order)}
    by_sample = {row["sample_id"]: row for row in cases}

    scored = {sample: [] for sample in order}
    cells = []
    for sample, model_cell, target, identity, anchored in fixed:
        if sample not in cursor:
            continue
        logits = by_sample[sample]["pixel_logits"]
        logit = float(logits[target])
        scored[sample].append(target)
        cells.append({"sample_id": sample, "target": target, "cell": [target//10, target % 10],
                      "logit": logit, "label": bool(anchored)})

    operating = {
        "true_positive": sum(1 for row in cells if row["label"] and row["logit"] > 0.),
        "false_positive": sum(1 for row in cells if not row["label"] and row["logit"] > 0.),
        "false_negative": sum(1 for row in cells if row["label"] and row["logit"] <= 0.),
    }
    scope = read(ROOT/"docs/evidence/m48-geometry-read-r2/scope.json")
    committed = scope["measured"]["target_lattice"]["counts_at_zero"]
    reproduction = {key: operating[key] == int(committed[key]) for key in operating}
    if not all(reproduction.values()):
        raise ValueError(f"the recomputed operating point differs from the committed one: {operating} vs {committed}")

    active, ghost = {}, {}
    for sample_id, state in states.items():
        active[sample_id] = set(state.active.cells) if state.active.status == "observed" else set()
        ghost[sample_id] = set(state.ghost.cells) if state.ghost.status == "observed" else set()

    false_positives, component_exposure, overlap = [], {"active": 0, "ghost": 0, "both": 0}, []
    for row in cells:
        sample = row["sample_id"]
        # state cells are (column, row); the scored cell is reported as [row, column]
        point = (row["cell"][1], row["cell"][0])
        in_active, in_ghost = point in active[sample], point in ghost[sample]
        if in_active or in_ghost:
            component_exposure["active"] += int(in_active)
            component_exposure["ghost"] += int(in_ghost)
            component_exposure["both"] += int(in_active and in_ghost)
            if row["label"]:
                overlap.append({"sample_id": sample, "cell": row["cell"], "in_active": in_active,
                                "in_ghost": in_ghost})
        if row["logit"] > 0. and not row["label"]:
            candidates = active[sample] | ghost[sample]
            false_positives.append({
                "sample_id": sample, "cell": row["cell"], "logit": row["logit"],
                "in_active": in_active, "in_ghost": in_ghost,
                "nearest_component_cells": chebyshev(point, candidates),
                "active_piece": states[sample].active.piece if in_active or in_ghost else None,
            })

    classification = {
        "active_only": sum(1 for row in false_positives if row["in_active"] and not row["in_ghost"]),
        "ghost_only": sum(1 for row in false_positives if row["in_ghost"] and not row["in_active"]),
        "both": sum(1 for row in false_positives if row["in_active"] and row["in_ghost"]),
        "neither": sum(1 for row in false_positives if not row["in_active"] and not row["in_ghost"]),
        "nearest_component_cell_1": sum(1 for row in false_positives
                                        if not row["in_active"] and not row["in_ghost"]
                                        and row["nearest_component_cells"] == 1),
        "count": len(false_positives),
    }

    errors = [row for row in cells if (row["logit"] > 0.) != row["label"]]
    oracle_errors = [row for row in errors
                     if (row["cell"][1], row["cell"][0]) not in (active[row["sample_id"]] | ghost[row["sample_id"]])]
    boards = []
    for sample in order:
        own = [row for row in cells if row["sample_id"] == sample]
        own_errors = [row for row in own if (row["logit"] > 0.) != row["label"]]
        own_oracle = [row for row in own_errors
                      if (row["cell"][1], row["cell"][0]) not in (active[sample] | ghost[sample])]
        boards.append({"sample_id": sample, "scored_cells": len(own),
                       "errors": len(own_errors), "component_errors": len(own_errors)-len(own_oracle),
                       "residual_errors": len(own_oracle),
                       "exact_raw": not own_errors, "exact_with_component_oracle": not own_oracle})

    report = {
        "status": "passed",
        "question": ("Which layer do the M48 ceiling read's false positives belong to, and what is the "
                     "locked read's error once the active and ghost footprints are accounted for?"),
        "scope": ("Read-only diagnostic of committed artifacts: replay the ceiling artifact's own recipes, "
                  "join its false positives to the replayed state's active and ghost cells, and price an "
                  "oracle component separation. No model, no training, no threshold, no label change."),
        "provenance": {"pixel_ceiling": args.pixel_ceiling, "sweep": args.sweep, "run": sweep["run"],
                       "reference_population": args.reference,
                       "weights_sha256": ceiling["weights_sha256"],
                       "sources": {name: digest(ROOT/name) for name in FROM_CURRENT}},
        "population": {"fixed_cells": len(cells), "boards": len(order),
                       "committed_label_match": all(label_match.values())},
        "reproduction": {"operating": operating, "committed": committed, "matches_committed": reproduction,
                        "source": "docs/evidence/m48-geometry-read-r2/scope.json"},
        "false_positive_layers": classification,
        "false_positives": false_positives,
        "component_exposure": component_exposure,
        "component_cells_with_locked_label": overlap,
        "read_with_perfect_component_oracle": {
            "errors": len(oracle_errors),
            "per_cell_error": len(oracle_errors)/len(cells),
            "exact_boards": sum(1 for row in boards if row["exact_with_component_oracle"]),
            "boards": len(boards),
            "residual_error_cells": [{"sample_id": row["sample_id"], "cell": row["cell"], "logit": row["logit"],
                                      "label": row["label"]} for row in oracle_errors],
        },
        "read_raw": {"errors": len(errors), "per_cell_error": len(errors)/len(cells),
                     "exact_boards": sum(1 for row in boards if row["exact_raw"]), "boards": len(boards)},
        "boards": boards,
        "elapsed_seconds": time.monotonic()-started,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in
                      ("population", "reproduction", "false_positive_layers", "component_exposure",
                       "read_with_perfect_component_oracle", "read_raw")}, indent=2))


if __name__ == "__main__":
    main()
