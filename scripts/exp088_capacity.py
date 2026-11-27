"""EXP-088: the capacity ladder - where does width stop buying exact boards?

EXP-086 and EXP-087 moved the committed thirty statistics from `34` to `312` to `334` of `446` exact
boards by changing only the estimator and its width, while the union of the two statistics at the same
width was worse than either part. This pass walks the width axis with both earlier points in the same
pass as controls, so the next question - whether the read is saturating or still capacity-limited - is
answered on a curve rather than on one point.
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

WIDTHS = (64, 256, 512, 1024)
CONTROLS = {"w64": 312, "w256": 334}
STEP_FLOOR = 20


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

    models = {"w%d" % hidden: ladder.fit_mlp(fit_base, fit_labels, hidden) for hidden in WIDTHS}

    def score(cases):
        pools = {name: [] for name in models}
        exact = {name: 0 for name in models}
        per_client = {}
        for case, target in cases:
            pixels = raster(case.frame.image)
            lattice = channel.granted_lattice(case.frame.state)
            values = channel.cell_features(pixels, lattice)
            known = target["known"].reshape(-1).numpy().astype(bool)
            labels = target["occupied"].reshape(-1).numpy().astype(bool)
            client = case.record.get("client")
            block = per_client.setdefault(client, {"boards": 0, "exact": {n: 0 for n in models}})
            block["boards"] += 1
            for name, model in models.items():
                logits = ladder.apply_mlp(model, values)
                pools[name].append(channel.counts(logits, labels, known))
                if np.array_equal((logits > 0.0)[known], labels[known]):
                    exact[name] += 1
                    block["exact"][name] += 1
        arms = {}
        for name in models:
            pooled = channel.pool(pools[name])
            arms[name] = {"height": models[name]["hidden"], "cells": pooled["known_cells"],
                          "counts": pooled,
                          "error": round(channel.error_rate(pooled), 6),
                          "f1_at_zero": round(channel.f1(pooled), 6),
                          "exact_boards": exact[name], "boards": len(cases),
                          "exact_rate": round(exact[name] / len(cases), 6)}
        return {"boards": len(cases), "arms": arms, "by_client": per_client}

    primary = score([load(row["group_index"], row["view"], row["split"])
                     for row in read.heldout_population(trial=channel.TRIAL)])
    census_cases = []
    for group in list(read._split_groups("development"))[:ladder.CENSUS_GROUPS]:
        for view in (0, 1, 2):
            case, target = load(group, view, "development")
            if int(target["known"].reshape(-1).numpy().astype(bool).sum()) != ladder.CELLS:
                continue
            census_cases.append((case, target))
    census = score(census_cases)

    control = {name: census["arms"][name]["exact_boards"] == expected
               for name, expected in CONTROLS.items()}
    top, middle = census["arms"]["w1024"], census["arms"]["w512"]
    if not all(control.values()):
        verdict = "control-diverges"
    elif top["exact_boards"] - middle["exact_boards"] >= STEP_FLOOR:
        verdict = "ladder-continues"
    else:
        verdict = "capacity-saturates"

    report = {
        "instrument": "exp088-capacity", "card": "EXP-088", "card_commit": None,
        "seed": channel.SEED, "space": read.SPACE,
        "declared": {"widths": list(WIDTHS), "controls": CONTROLS, "step_floor": STEP_FLOOR,
                     "fit_groups": ladder.FIT_GROUPS, "census_groups": ladder.CENSUS_GROUPS},
        "fit": {"boards": len(fit_labels) // ladder.CELLS, "cells": int(len(fit_labels)),
                "prevalence": round(float(fit_labels.mean()), 6),
                "width": int(fit_base.shape[1])},
        "control": {"exact": {name: census["arms"][name]["exact_boards"] for name in CONTROLS},
                    "expected": CONTROLS, "passed": control},
        "primary": primary, "census": census,
        "decision": {"verdict": verdict,
                     "census_exact": {name: row["exact_boards"] for name, row in census["arms"].items()}},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if all(control.values()) else "void",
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
