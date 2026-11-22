"""The per-client teacher-error table V-249 asks for, measured on the declared training mix.

A teacher is only a teacher where it was measured. EXP-030 and EXP-031 validated the deterministic
stage on the fifteen held-out development boards (`1.695097` cells); no card had ever measured it on
the training mix a student would be distilled on, and EXP-032 to EXP-034 were taught a basis that is up
to eleven cells wrong there. This writes the table those cards lacked: per training client, the
stage's mean and worst cell distance to the board's true lattice, plus the held-out block for contrast.

Read-only: it renders the declared drawings, prepares them exactly as the reader does, and compares the
stage's basis with `targets_for`'s lattice. Nothing is trained or written outside the declared artifact.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_lattice_read as base  # noqa: E402
import reader_stage_read as stage_read  # noqa: E402
import reader_trial_read as read  # noqa: E402

SEED = 20261026
SPACE = read.SPACE


def measure(rows, seed=SEED):
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    per_client = {}
    for row in rows:
        case = sample_case_v4(row["group_index"], row["view"], row["split"], seed, space=SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        target = targets_for(case.frame.state, prepared)
        basis, facts = stage_read.stage_basis(case.frame.image, prepared)
        cells = base.cell_displacement(basis, target["lattice"], prepared)
        client = case.record["client"]
        entry = per_client.setdefault(client, {"client": client, "cases": 0, "cells_sum": 0.0,
                                               "cells_max": 0.0, "blocks": facts.get("blocks")})
        entry["cases"] += 1
        entry["cells_sum"] += cells
        entry["cells_max"] = max(entry["cells_max"], cells)
    for entry in per_client.values():
        entry["cells"] = round(entry.pop("cells_sum")/max(entry["cases"], 1), 6)
        entry["max_cells"] = round(entry["cells_max"], 6)
        entry.pop("cells_max")
    return per_client


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="docs/evidence/teacher-mix-v4.json")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    started = time.time()
    _, model = base.identity("runs/exp026-fit")

    train = measure(read.training_population(), args.seed)
    heldout = measure(read.heldout_population(trial="EXP-035"), args.seed)
    worst = max(train.values(), key=lambda entry: entry["cells"])
    body = {"declared_mix": "training", "space": SPACE, "seed": args.seed,
            "checkpoint": "runs/exp026-fit",
            "teacher": "box_search.detect_box + column_consensus.anchor_lattice",
            "metric": "mean per-cell basis distance to targets_for's lattice, in cells",
            "clients": {name: entry for name, entry in sorted(train.items())},
            "clients_worst": {worst["client"]: worst["cells"]},
            "heldout": {name: entry for name, entry in sorted(heldout.items())},
            "heldout_mean": round(sum(entry["cells"]*entry["cases"] for entry in heldout.values())
                                  /max(sum(entry["cases"] for entry in heldout.values()), 1), 6),
            "training_mean": round(sum(entry["cells"]*entry["cases"] for entry in train.values())
                                   /max(sum(entry["cases"] for entry in train.values()), 1), 6),
            "rule": read.TEACHER_MIX_RULE["rule"],
            "elapsed_seconds": round(time.time()-started, 3)}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": args.output, "training_mean": body["training_mean"],
                      "heldout_mean": body["heldout_mean"],
                      "worst_client": body["clients_worst"], "clients": len(train)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
