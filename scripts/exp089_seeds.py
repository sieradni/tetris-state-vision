"""EXP-089: is the ladder's top a seed or a result?

EXP-088 measured `380` of `446` and `14` of `15` exact at width `1024` - but width `512` fell below
`256`, so the width axis carries seed-scale variance at these sample sizes and a single seed at the top
is not yet a claim this programme may build on. This pass re-fits the same read at three declared seeds
with everything else identical, and reports the spread rather than the best draw.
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
import exp087_union_width as ladder  # noqa: E402

WIDTH = 1024
SEEDS = (20261026, 20261027, 20261028)
CONTROL_SEED, CONTROL_EXACT = 20261026, 380
STABILITY_FLOOR, STABILITY_SPREAD = 360, 20


def fit_seeded(features, labels, hidden, seed):
    import torch

    torch.manual_seed(seed)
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

    fit_base, fit_labels = [], []
    for group in list(read._split_groups("training"))[:ladder.FIT_GROUPS]:
        for view in (0, 1, 2):
            case, target = load(group, view, "training")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != ladder.CELLS:
                continue
            pixels = raster(case.frame.image)
            lattice = channel.granted_lattice(case.frame.state)
            fit_base.append(channel.cell_features(pixels, lattice)[known])
            fit_labels.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
    fit_base, fit_labels = np.vstack(fit_base), np.concatenate(fit_labels)

    def prepare_cases(rows):
        cases = []
        for row in rows:
            case, target = load(row["group_index"], row["view"], row["split"])
            if int(target["known"].reshape(-1).numpy().astype(bool).sum()) != ladder.CELLS:
                continue
            pixels = raster(case.frame.image)
            lattice = channel.granted_lattice(case.frame.state)
            cases.append((channel.cell_features(pixels, lattice),
                          target["known"].reshape(-1).numpy().astype(bool),
                          target["occupied"].reshape(-1).numpy().astype(bool),
                          case.record.get("client")))
        return cases

    primary_cases = prepare_cases(read.heldout_population(trial=channel.TRIAL))
    census_rows = []
    for group in list(read._split_groups("development"))[:ladder.CENSUS_GROUPS]:
        for view in (0, 1, 2):
            census_rows.append({"group_index": group, "view": view, "split": "development"})
    census_cases = prepare_cases(census_rows)

    def score(model, cases):
        blocks, exact, per_client = [], 0, {}
        for values, known, labels, client in cases:
            logits = ladder.apply_mlp(model, values)
            blocks.append(channel.counts(logits, labels, known))
            block = per_client.setdefault(client, {"boards": 0, "exact": 0})
            block["boards"] += 1
            if np.array_equal((logits > 0.0)[known], labels[known]):
                exact += 1
                block["exact"] += 1
        pooled = channel.pool(blocks)
        return {"cells": pooled["known_cells"], "counts": pooled,
                "error": round(channel.error_rate(pooled), 6),
                "f1_at_zero": round(channel.f1(pooled), 6),
                "exact_boards": exact, "boards": len(cases),
                "exact_rate": round(exact / len(cases), 6)}, per_client

    runs = []
    for seed in SEEDS:
        fit_started = time.monotonic()
        model = fit_seeded(fit_base, fit_labels, WIDTH, seed)
        census, census_clients = score(model, census_cases)
        primary, _ = score(model, primary_cases)
        runs.append({"seed": seed, "fit_seconds": round(time.monotonic() - fit_started, 3),
                     "census": census, "census_by_client": census_clients, "primary": primary})
        print(json.dumps({"seed": seed, "census_exact": census["exact_boards"],
                          "primary_exact": primary["exact_boards"]}), flush=True)

    control = runs[0]["census"]["exact_boards"] == CONTROL_EXACT
    counts = [run["census"]["exact_boards"] for run in runs]
    if not control:
        verdict = "control-diverges"
    elif min(counts) >= STABILITY_FLOOR and max(counts) - min(counts) <= STABILITY_SPREAD:
        verdict = "seed-stable"
    else:
        verdict = "seed-fragile"

    report = {
        "instrument": "exp089-seeds", "card": "EXP-089", "card_commit": None,
        "declared": {"width": WIDTH, "seeds": list(SEEDS), "control_seed": CONTROL_SEED,
                     "control_exact": CONTROL_EXACT, "stability_floor": STABILITY_FLOOR,
                     "stability_spread": STABILITY_SPREAD},
        "fit": {"boards": len(fit_labels) // ladder.CELLS, "cells": int(len(fit_labels)),
                "prevalence": round(float(fit_labels.mean()), 6),
                "width": int(fit_base.shape[1])},
        "control": {"seed": CONTROL_SEED, "exact": counts[0], "expected": CONTROL_EXACT,
                    "reproduced": control},
        "runs": runs,
        "decision": {"verdict": verdict, "census_exact": counts,
                     "census_min": min(counts), "census_max": max(counts),
                     "primary_exact": [run["primary"]["exact_boards"] for run in runs]},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if control else "void",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": verdict, "census_exact": counts,
                      "elapsed": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
