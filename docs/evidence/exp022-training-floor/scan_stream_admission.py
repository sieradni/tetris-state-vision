"""Enumerate the declared stream's read-admissible draws, by step, without training.

For every step the arm would run, build the exact case `train_m2_stream` builds, read the record's
own `effective_cell` (the quantity `losses.targets_for` compares to its 10 px floor) and, for every
draw at or below that floor and for a control subset, compute the target's known-cell count with the
same functions the trainer uses. No model, no optimizer, no dataset writes.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "scripts" / "m2_curriculum.py").is_file():
    if ROOT == ROOT.parent:
        raise SystemExit("repository root not found")
    ROOT = ROOT.parent
OUTPUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "runs" / "exp022-stream-scan.json"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]
sys.dont_write_bytecode = True

import torch

torch.set_num_threads(1)

from m2_curriculum import training_case  # noqa: E402
from tetris_vision.losses import targets_for  # noqa: E402
from tetris_vision.preprocess import prepare_image  # noqa: E402

STEPS = 1024
SEED = 20261026
FLOOR = 10.0


def known_cells(case):
    prepared = prepare_image(case.frame.image, max_side=512)
    target = targets_for(case.frame.state, prepared, component_capacity=0, layer_evidence=False)
    return int(target["known"].sum())


rows = []
for step in range(1, STEPS + 1):
    case = training_case(step, SEED, curriculum="stream-v1", component_capacity=0,
                         profile_square=False, max_side=512, corpus="v4b")
    record = case.record
    cell = float(record["appearance"]["effective_cell"])
    entry = {"step": step, "client": record.get("client"), "effective_cell": cell,
             "capture_side": record.get("capture_side")}
    if cell < FLOOR:
        entry["known_cells"] = known_cells(case)
        rows.append(entry)
    elif step % 128 == 0:
        entry["known_cells"] = known_cells(case)
        rows.append(entry)
    if step % 128 == 0:
        print(json.dumps({"scanned": step, "sub_floor": sum(1 for r in rows if r["effective_cell"] < FLOOR)}),
              flush=True)

sub_floor = [row for row in rows if row["effective_cell"] < FLOOR]
control = [row for row in rows if row["effective_cell"] >= FLOOR]
result = {
    "status": "scanned",
    "steps": STEPS,
    "seed": SEED,
    "floor_px": FLOOR,
    "sub_floor_count": len(sub_floor),
    "first_sub_floor_step": sub_floor[0]["step"] if sub_floor else None,
    "sub_floor": sub_floor,
    "control_steps": control,
    "control_all_known": all(row["known_cells"] > 0 for row in control),
    "sub_floor_all_unknown": all(row["known_cells"] == 0 for row in sub_floor),
}
OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"output": str(OUTPUT), **{key: result[key] for key in
                  ("status", "steps", "sub_floor_count", "first_sub_floor_step",
                   "control_all_known", "sub_floor_all_unknown")}}), flush=True)
