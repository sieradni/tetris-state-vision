"""EXP-086: which half of EXP-083's win was the win?

EXP-083's winning arm changed the statistic (`30` values to `158`) and the read-out (logistic to a
`64`-unit network) at once. This pass holds everything but the input width: the committed
`pixel_ceiling.cell_features` statistic through the identical declared network, fitted on the same
training boards, scored on the same deciding boards and the same census. `A158N` runs beside it as the
control, and the control is accepted only if it reproduces EXP-083's census exact rate exactly.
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
READOUT_CARRIES = 0.623
CELLS = channel.CELLS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", default=str(ROOT / "runs" / "exp083" / "report-r1.json"))
    args = parser.parse_args(argv)
    require_bounded_job()

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    started = time.monotonic()
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    if reference.get("status") != "scored":
        raise SystemExit("the EXP-083 reference is not a scored pass")

    def load(group_index, view, split):
        case = sample_case_v4(group_index, view, split, channel.SEED, space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        return case, prepared, targets_for(case.frame.state, prepared)

    fit_base, fit_rich, fit_labels = [], [], []
    for group in list(read._split_groups("training"))[:FIT_GROUPS]:
        for view in (0, 1, 2):
            case, prepared, target = load(group, view, "training")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != CELLS:
                continue
            pixels = raster(case.frame.image)
            lattice = channel.granted_lattice(case.frame.state)
            fit_base.append(channel.cell_features(pixels, lattice)[known])
            fit_rich.append(channel.rich_features(pixels, lattice)[known])
            fit_labels.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
    fit_base, fit_rich = np.vstack(fit_base), np.vstack(fit_rich)
    fit_labels = np.concatenate(fit_labels)

    models = {"A30N": (channel.fit_mlp(fit_base, fit_labels), "base"),
              "A158N": (channel.fit_mlp(fit_rich, fit_labels), "rich")}

    def score(cases):
        blocks, exact, per_client = {name: [] for name in models}, {name: 0 for name in models}, {}
        for case, prepared, target in cases:
            pixels = raster(case.frame.image)
            lattice = channel.granted_lattice(case.frame.state)
            known = target["known"].reshape(-1).numpy().astype(bool)
            labels = target["occupied"].reshape(-1).numpy().astype(bool)
            base = channel.cell_features(pixels, lattice)
            rich = channel.rich_features(pixels, lattice)
            features = {"base": base, "rich": rich}
            client = case.record.get("client")
            per_client.setdefault(client, {"boards": 0}).setdefault(
                "exact", {name: 0 for name in models})
            per_client[client]["boards"] += 1
            for name, (model, kind) in models.items():
                logits = channel.apply_mlp(model, features[kind])
                blocks[name].append(channel.counts(logits, labels, known))
                if np.array_equal((logits > 0.0)[known], labels[known]):
                    exact[name] += 1
                    per_client[client]["exact"][name] += 1
        return {name: {"cells": channel.pool(blocks[name])["known_cells"],
                       "counts": channel.pool(blocks[name]),
                       "error": round(channel.error_rate(channel.pool(blocks[name])), 6),
                       "f1_at_zero": round(channel.f1(channel.pool(blocks[name])), 6),
                       "exact_boards": exact[name], "boards": len(cases),
                       "exact_rate": round(exact[name] / len(cases), 6)}
                for name in models}, per_client

    primary_cases = [load(row["group_index"], row["view"], row["split"])
                     for row in read.heldout_population(trial=channel.TRIAL)]
    census_cases = []
    for group in list(read._split_groups("development"))[:CENSUS_GROUPS]:
        for view in (0, 1, 2):
            case, prepared, target = load(group, view, "development")
            if int(target["known"].reshape(-1).numpy().astype(bool).sum()) != CELLS:
                continue
            census_cases.append((case, prepared, target))

    primary, primary_clients = score(primary_cases)
    census, census_clients = score(census_cases)
    expected = reference["census"]["granted"]["A158N"]["exact_boards"]
    reproduced = census["A158N"]["exact_boards"] == expected and len(census_cases) == reference["census"]["boards"]

    if not reproduced:
        verdict = "control-diverges"
    elif census["A30N"]["exact_rate"] >= READOUT_CARRIES:
        verdict = "readout-carries"
    else:
        verdict = "features-carry"

    report = {
        "instrument": "exp086-attribution", "card": "EXP-086", "card_commit": None,
        "seed": channel.SEED, "space": read.SPACE,
        "declared": {"fit_groups": FIT_GROUPS, "census_groups": CENSUS_GROUPS,
                     "readout_carries_floor": READOUT_CARRIES},
        "fit": {"boards": len(fit_labels) // CELLS, "cells": int(len(fit_labels)),
                "prevalence": round(float(fit_labels.mean()), 6),
                "widths": {"base": int(fit_base.shape[1]), "rich": int(fit_rich.shape[1])}},
        "control": {"census_A158N_exact": census["A158N"]["exact_boards"],
                    "expected": expected, "boards": len(census_cases), "reproduced": reproduced},
        "primary": {"boards": len(primary_cases), "arms": primary, "by_client": primary_clients},
        "census": {"boards": len(census_cases), "arms": census, "by_client": census_clients},
        "decision": {"verdict": verdict,
                     "A30N_exact_rate": census["A30N"]["exact_rate"],
                     "A158N_exact_rate": census["A158N"]["exact_rate"]},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if reproduced else "void",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": verdict,
                      "census": {name: [census[name]["exact_boards"], census[name]["boards"],
                                        census[name]["error"]] for name in models},
                      "primary": {name: [primary[name]["exact_boards"], primary[name]["boards"],
                                         primary[name]["error"]] for name in models},
                      "elapsed": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
