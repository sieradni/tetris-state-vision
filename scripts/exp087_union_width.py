"""EXP-087: does the union of the two statistics beat both, and is width now the limit?

EXP-086 measured that the two declared statistics invert per client, so this pass reads their union
through the same net and reads the committed statistic through a wider one, with both earlier arms in
the same pass as controls. Exactness is the deciding statistic: EXP-086 also measured that mean per-cell
error and exact boards disagree.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
from pixel_ceiling import raster  # noqa: E402
import reader_trial_read as read  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402

FIT_GROUPS = 64
CENSUS_GROUPS = 200
CELLS = channel.CELLS
UNION_FLOOR = 332
ARMS = {"A30N": ("base", 64), "A158N": ("rich", 64),
        "A188N": ("union", 64), "A30W": ("base", 256)}


def fit_mlp(features, labels, hidden):
    import torch

    torch.manual_seed(channel.SEED)
    mean, scale, matrix = channel.standardize(np.asarray(features, dtype=np.float64))
    x = torch.tensor(matrix, dtype=torch.float32)
    y = torch.tensor(np.asarray(labels, dtype=np.float32)[:, None])
    net = torch.nn.Sequential(torch.nn.Linear(matrix.shape[1], hidden), torch.nn.GELU(),
                              torch.nn.Linear(hidden, 1))
    with torch.no_grad():
        net[-1].weight.mul_(0.01)
        net[-1].bias.zero_()
    optimizer = torch.optim.Adam(net.parameters(), lr=channel.MLP_LR)
    loss = torch.nn.BCEWithLogitsLoss()
    net.train()
    for _ in range(channel.MLP_STEPS):
        optimizer.zero_grad()
        loss(net(x), y).backward()
        optimizer.step()
    net.eval()
    return {"mean": mean, "scale": scale, "state": net.state_dict(), "hidden": hidden}


def apply_mlp(model, features):
    import torch

    net = torch.nn.Sequential(torch.nn.Linear(len(model["mean"]), model["hidden"]), torch.nn.GELU(),
                              torch.nn.Linear(model["hidden"], 1))
    net.load_state_dict(model["state"])
    net.eval()
    matrix = np.clip((np.asarray(features, dtype=np.float64) - model["mean"]) / model["scale"],
                     -channel.CLIP, channel.CLIP)
    with torch.no_grad():
        return net(torch.tensor(matrix, dtype=torch.float32))[:, 0].numpy().astype(np.float64)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require_bounded_job()

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    started = time.monotonic()

    def load(group_index, view, split):
        case = sample_case_v4(group_index, view, split, channel.SEED, space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        return case, targets_for(case.frame.state, prepared)

    def features(case):
        pixels = raster(case.frame.image)
        lattice = channel.granted_lattice(case.frame.state)
        base = channel.cell_features(pixels, lattice)
        rich = channel.rich_features(pixels, lattice)
        return {"base": base, "rich": rich, "union": np.hstack([base, rich])}

    fit_rows, fit_labels = [], []
    for group in list(read._split_groups("training"))[:FIT_GROUPS]:
        for view in (0, 1, 2):
            case, target = load(group, view, "training")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != CELLS:
                continue
            fit_rows.append({name: value[known] for name, value in features(case).items()})
            fit_labels.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
    fit_labels = np.concatenate(fit_labels)
    stacked = {kind: np.vstack([row[kind] for row in fit_rows]) for kind in ("base", "rich", "union")}
    models = {name: (fit_mlp(stacked[kind], fit_labels, hidden), kind)
              for name, (kind, hidden) in ARMS.items()}

    def score(cases):
        pools = {name: [] for name in ARMS}
        exact = {name: 0 for name in ARMS}
        per_client = {}
        for case, target in cases:
            values = features(case)
            known = target["known"].reshape(-1).numpy().astype(bool)
            labels = target["occupied"].reshape(-1).numpy().astype(bool)
            client = case.record.get("client")
            block = per_client.setdefault(client, {"boards": 0, "exact": {n: 0 for n in ARMS}})
            block["boards"] += 1
            for name, (model, kind) in models.items():
                logits = apply_mlp(model, values[kind])
                pools[name].append(channel.counts(logits, labels, known))
                if np.array_equal((logits > 0.0)[known], labels[known]):
                    exact[name] += 1
                    block["exact"][name] += 1
        arms = {}
        for name in ARMS:
            pooled = channel.pool(pools[name])
            arms[name] = {"cells": pooled["known_cells"], "counts": pooled,
                          "error": round(channel.error_rate(pooled), 6),
                          "f1_at_zero": round(channel.f1(pooled), 6),
                          "exact_boards": exact[name], "boards": len(cases),
                          "exact_rate": round(exact[name] / len(cases), 6)}
        return {"boards": len(cases), "arms": arms, "by_client": per_client}

    primary = score([load(row["group_index"], row["view"], row["split"])
                     for row in read.heldout_population(trial=channel.TRIAL)])
    census_cases = []
    for group in list(read._split_groups("development"))[:CENSUS_GROUPS]:
        for view in (0, 1, 2):
            case, target = load(group, view, "development")
            if int(target["known"].reshape(-1).numpy().astype(bool).sum()) != CELLS:
                continue
            census_cases.append((case, target))
    census = score(census_cases)

    controls = {"A30N": census["arms"]["A30N"]["exact_boards"] == 312,
                "A158N": census["arms"]["A158N"]["exact_boards"] == 301}
    if not all(controls.values()):
        verdict = "control-diverges"
    elif census["arms"]["A188N"]["exact_boards"] >= UNION_FLOOR:
        verdict = "union-expands"
    elif census["arms"]["A30W"]["exact_boards"] >= UNION_FLOOR:
        verdict = "width-expands"
    else:
        verdict = "readout-saturated"

    report = {
        "instrument": "exp087-union-width", "card": "EXP-087", "card_commit": None,
        "seed": channel.SEED, "space": read.SPACE,
        "declared": {"fit_groups": FIT_GROUPS, "census_groups": CENSUS_GROUPS,
                     "union_floor": UNION_FLOOR, "arms": {n: list(v) for n, v in ARMS.items()}},
        "fit": {"boards": len(fit_labels) // CELLS, "cells": int(len(fit_labels)),
                "prevalence": round(float(fit_labels.mean()), 6),
                "widths": {kind: int(value.shape[1]) for kind, value in stacked.items()}},
        "control": {"exact": {name: census["arms"][name]["exact_boards"] for name in ("A30N", "A158N")},
                    "expected": {"A30N": 312, "A158N": 301}, "passed": controls},
        "primary": primary, "census": census,
        "decision": {"verdict": verdict,
                     "census_exact": {name: row["exact_boards"] for name, row in census["arms"].items()}},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if all(controls.values()) else "void",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": verdict,
                      "census": {n: [row["exact_boards"], row["error"]] for n, row in census["arms"].items()},
                      "primary": {n: row["exact_boards"] for n, row in primary["arms"].items()},
                      "elapsed": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
