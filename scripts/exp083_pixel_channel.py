"""EXP-083: the pixel channel - is `0.54%` the ceiling, and how much frame error does it tolerate?

Three declared per-cell statistics over the same raster and lattice, one committed estimator, one
declared network, one verified constraint decoder, one displacement sweep. Everything is read-only:
no reader is trained, and no corpus, checkpoint, threshold or label policy moves.

- `A30`   the committed instrument, `pixel_ceiling.cell_features`: a `3x3` grid of interior sRGB
          means plus per-channel interior spread (`30` values).
- `A158`  the same raster, sampled harder in the cell's own `(a, b)` frame: a `7x7` grid of interior
          sRGB means (`147`), the grey step across each of the four cell boundaries (`4`), the grey
          mean of each of the four neighbouring cells (`4`), and a `9x9` pixel spread (`3`).
- `A158N` `A158` through a declared `158 -> 64 -> 1` GELU network, so a linear read-out is not
          mistaken for the statistic's limit.

The read-out is fitted on the `v4b` training split at the **granted** lattice and applied unchanged to
every held-out sampling. The deciding population is EXP-045's `15` held-out boards (primary) plus a
declared census of the development split (extended, reported separately, never pooled). The exact
support decoder is EXP-082's, imported unchanged, so the decode is the verified one.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
from pixel_ceiling import cell_features, raster  # noqa: E402
import reader_trial_read as read  # noqa: E402

SEED = 20261026
TRIAL = "EXP-045"
ROWS, COLUMNS = 20, 10
CELLS = ROWS * COLUMNS
RIDGE = 1.0
ITERATIONS = 40
CLIP = 8.0
FIT_GROUPS = 64
CENSUS_GROUPS = 200
SWEEP = tuple(0.25 * step for step in range(11))
CEILING_ERROR = 0.0054
EXPANSION_MARGIN = 0.10
EXACT_GATE = 0.95
SUPPORT_REQUIREMENT = 0.000870657
RICH_WIDTH = 147 + 3 + 4 + 4
MLP_HIDDEN = 64
MLP_STEPS = 2000
MLP_LR = 1e-3
SHUFFLE_BASELINE_ALLOWANCE = 0.05
SHUFFLE_MINIMUM_GAP = 0.10
ARMS = ("A30", "A158", "A158N")


class Lattice:
    """The three vectors the per-cell statistics read, in image pixels."""

    def __init__(self, origin, u, v):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.u = np.asarray(u, dtype=np.float64)
        self.v = np.asarray(v, dtype=np.float64)


def granted_lattice(state):
    board = state.board.lattice
    return Lattice(board.origin, board.u, board.v)


def displaced(lattice, du=0.0, dv=0.0):
    """The same basis with its origin moved `du` cells along `u` and `dv` along `v`."""
    return Lattice(lattice.origin + du * lattice.u + dv * lattice.v, lattice.u, lattice.v)


def _grid(a0, a1, b0, b1, na, nb):
    a, b = np.linspace(a0, a1, na), np.linspace(b0, b1, nb)
    aa, bb = np.meshgrid(a, b, indexing="ij")
    return aa.reshape(-1), bb.reshape(-1)


def _sample(pixels, lattice, offsets, *, da=0.0, db=0.0):
    """Nearest-pixel RGB at every cell for every `(a, b)` offset; shape `(200, K, 3)`."""
    aa, bb = offsets
    rows = (np.arange(CELLS) // COLUMNS)[:, None].astype(np.float64)
    columns = (np.arange(CELLS) % COLUMNS)[:, None].astype(np.float64)
    a = columns + da + aa[None, :]
    b = rows + db + bb[None, :]
    x = lattice.origin[0] + a * lattice.u[0] + b * lattice.v[0]
    y = lattice.origin[1] + a * lattice.u[1] + b * lattice.v[1]
    height, width = pixels.shape[:2]
    xi = np.clip(np.floor(x).astype(int), 0, width - 1)
    yi = np.clip(np.floor(y).astype(int), 0, height - 1)
    return pixels[yi, xi]


def _grey(values):
    return values.mean(axis=2)


def rich_features(pixels, lattice):
    """`158` declared per-cell values in the cell's own frame; no label is read."""
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("a decoded RGB raster is required")

    interior = _sample(pixels, lattice, _grid(0.06, 0.94, 0.06, 0.94, 7, 7)).reshape(CELLS, -1)
    spread = _sample(pixels, lattice, _grid(0.06, 0.94, 0.06, 0.94, 9, 9)).std(axis=1)

    def strip(a0, a1, b0, b1):
        return _grey(_sample(pixels, lattice, _grid(a0, a1, b0, b1, 8, 2))).mean(axis=1)

    side_pairs = (((0.78, 1.0, 0.10, 0.90), (1.0, 1.22, 0.10, 0.90)),
                  ((0.00, 0.22, 0.10, 0.90), (-0.22, 0.0, 0.10, 0.90)),
                  ((0.10, 0.90, 0.78, 1.0), (0.10, 0.90, 1.0, 1.22)),
                  ((0.10, 0.90, 0.00, 0.22), (0.10, 0.90, -0.22, 0.0)))
    edges = [np.abs(strip(*inner) - strip(*outer)) for inner, outer in side_pairs]
    neighbours = [_grey(_sample(pixels, lattice, _grid(0.2, 0.8, 0.2, 0.8, 3, 3),
                                da=da, db=db)).mean(axis=1)
                  for da, db in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))]

    matrix = np.concatenate([interior, spread, np.stack(edges, axis=1),
                             np.stack(neighbours, axis=1)], axis=1)
    if matrix.shape != (CELLS, RICH_WIDTH) or not np.isfinite(matrix).all():
        raise ValueError(f"invalid rich feature matrix {matrix.shape}")
    return matrix


def standardize(features):
    mean, scale = features.mean(0), features.std(0)
    scale[scale < 1e-9] = 1.0
    return mean, scale, np.clip((features - mean) / scale, -CLIP, CLIP)


def fit_logistic(features, labels):
    """`pixel_ceiling.logistic_fit`'s estimator, unchanged, over one population."""
    mean, scale, matrix = standardize(np.asarray(features, dtype=np.float64))
    design, target = np.c_[matrix, np.ones(len(matrix))], np.asarray(labels, dtype=np.float64)
    weights = np.zeros(design.shape[1])
    penalty = np.eye(design.shape[1]) * RIDGE
    penalty[-1, -1] = 0.0
    for _ in range(ITERATIONS):
        probability = 1.0 / (1.0 + np.exp(-np.clip(design @ weights, -30, 30)))
        weight = np.clip(probability * (1.0 - probability), 1e-6, None)
        adjusted = design @ weights + (target - probability) / weight
        weights = np.linalg.solve(design.T @ (weight[:, None] * design) + penalty,
                                  design.T @ (weight * adjusted))
    return {"mean": mean, "scale": scale, "weights": weights}


def apply_logistic(model, features):
    matrix = np.clip((np.asarray(features, dtype=np.float64) - model["mean"]) / model["scale"],
                     -CLIP, CLIP)
    return np.c_[matrix, np.ones(len(matrix))] @ model["weights"]


def fit_mlp(features, labels):
    import torch

    torch.manual_seed(SEED)
    mean, scale, matrix = standardize(np.asarray(features, dtype=np.float64))
    x = torch.tensor(matrix, dtype=torch.float32)
    y = torch.tensor(np.asarray(labels, dtype=np.float32)[:, None])
    net = torch.nn.Sequential(torch.nn.Linear(matrix.shape[1], MLP_HIDDEN), torch.nn.GELU(),
                              torch.nn.Linear(MLP_HIDDEN, 1))
    with torch.no_grad():
        net[-1].weight.mul_(0.01)
        net[-1].bias.zero_()
    optimizer = torch.optim.Adam(net.parameters(), lr=MLP_LR)
    loss = torch.nn.BCEWithLogitsLoss()
    net.train()
    for _ in range(MLP_STEPS):
        optimizer.zero_grad()
        value = loss(net(x), y)
        value.backward()
        optimizer.step()
    net.eval()
    return {"mean": mean, "scale": scale,
            "state": {name: tensor.detach().clone() for name, tensor in net.state_dict().items()}}


def apply_mlp(model, features):
    import torch

    net = torch.nn.Sequential(torch.nn.Linear(len(model["mean"]), MLP_HIDDEN), torch.nn.GELU(),
                              torch.nn.Linear(MLP_HIDDEN, 1))
    net.load_state_dict(model["state"])
    net.eval()
    matrix = np.clip((np.asarray(features, dtype=np.float64) - model["mean"]) / model["scale"],
                     -CLIP, CLIP)
    with torch.no_grad():
        return net(torch.tensor(matrix, dtype=torch.float32))[:, 0].numpy().astype(np.float64)


def counts(logits, labels, known):
    predicted = np.asarray(logits) > 0.0
    labels, known = np.asarray(labels).astype(bool), np.asarray(known).astype(bool)
    return {"true_positive": int(np.sum(predicted & labels & known)),
            "false_positive": int(np.sum(predicted & ~labels & known)),
            "false_negative": int(np.sum(~predicted & labels & known)),
            "true_negative": int(np.sum(~predicted & ~labels & known)),
            "known_cells": int(known.sum())}


def pool(blocks):
    total = {key: 0 for key in ("true_positive", "false_positive", "false_negative",
                                "true_negative", "known_cells")}
    for block in blocks:
        for key in total:
            total[key] += block[key]
    return total


def error_rate(block):
    return 1.0 - (block["true_positive"] + block["true_negative"]) / block["known_cells"]


def f1(block):
    denominator = 2 * block["true_positive"] + block["false_positive"] + block["false_negative"]
    return 0.0 if denominator == 0 else 2 * block["true_positive"] / denominator


def stage_lattice_for(pixels):
    """The committed deterministic stage, imported rather than re-derived."""
    import percell95_read as instrument

    snapped, _ = instrument.stage_lattice(pixels)
    return Lattice(snapped["origin"], snapped["u"], snapped["v"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--census-groups", type=int, default=CENSUS_GROUPS)
    parser.add_argument("--fit-groups", type=int, default=FIT_GROUPS)
    parser.add_argument("--skip-census", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    args = parser.parse_args(argv)
    require_bounded_job()

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image
    from exp047_exactness_price import supported
    from exact_decode import decode_exact

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    started = time.monotonic()

    def load(group_index, view, split):
        case = sample_case_v4(group_index, view, split, SEED, space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        return case, prepared, targets_for(case.frame.state, prepared)

    def per_cell(case, prepared, target, lattice):
        pixels = raster(case.frame.image)
        return {"known": target["known"].reshape(-1).numpy().astype(bool),
                "labels": target["occupied"].reshape(-1).numpy().astype(bool),
                "base": cell_features(pixels, lattice),
                "rich": rich_features(pixels, lattice)}

    # ---- fit population: the training split, at the granted lattice -------------------------
    fit_base, fit_rich, fit_labels, board_lengths, empty_fit = [], [], [], [], 0
    for group in list(read._split_groups("training"))[:args.fit_groups]:
        for view in (0, 1, 2):
            case, prepared, target = load(group, view, "training")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != CELLS:
                empty_fit += 1
                continue
            data = per_cell(case, prepared, target, granted_lattice(case.frame.state))
            fit_base.append(data["base"][known])
            fit_rich.append(data["rich"][known])
            fit_labels.append(data["labels"][known])
            board_lengths.append(int(known.sum()))
    fit_labels = np.concatenate(fit_labels)
    fit_base, fit_rich = np.vstack(fit_base), np.vstack(fit_rich)
    if not 0.0 < float(fit_labels.mean()) < 1.0:
        raise ValueError("the fit population needs both classes")

    matrices = {"A30": fit_base, "A158": fit_rich, "A158N": fit_rich}
    models = {"A30": (fit_logistic(fit_base, fit_labels), apply_logistic),
              "A158": (fit_logistic(fit_rich, fit_labels), apply_logistic),
              "A158N": (fit_mlp(fit_rich, fit_labels), apply_mlp)}
    features_for = {"A30": "base", "A158": "rich", "A158N": "rich"}

    # ---- scoring ---------------------------------------------------------------------------
    def arm_block(rows, name):
        pooled = pool([row[name]["block"] for row in rows])
        by_client = {}
        for row in rows:
            by_client.setdefault(row["client"], []).append(row)
        return {"cells": pooled["known_cells"], "counts": pooled,
                "error": round(error_rate(pooled), 6), "f1_at_zero": round(f1(pooled), 6),
                "exact_boards": sum(1 for row in rows if row[name]["exact"]),
                "boards": len(rows),
                "exact_rate": round(sum(1 for row in rows if row[name]["exact"]) / len(rows), 6),
                "by_client": {client: dict(
                    cells=pool([row[name]["block"] for row in group])["known_cells"],
                    error=round(error_rate(pool([row[name]["block"] for row in group])), 6),
                    exact_boards=sum(1 for row in group if row[name]["exact"]),
                    boards=len(group))
                    for client, group in sorted(by_client.items())}}

    def decode_arm(rows, name):
        """The committed exact support decode over the arm's own margins."""
        gates = {"truth_supported": True, "noise_reproduced": True, "decoded_supported": True}
        exact = changed = 0
        for row in rows:
            truth, known = row["truth"], row["known"]
            if not supported(truth):
                gates["truth_supported"] = False
            margin = [value if cell else 0.0 for cell, value in zip(known, row[name]["logits"])]
            # The floor must be an attainable score: EXP-082's own descent supplies it, because the
            # `0.0` crossing is not a supported board on most boards and a floor it cannot reach
            # prunes every state away.
            _, board, descent, _ = decode_exact(margin)
            board = [bool(value) for value in board]
            changed += sum(1 for cell in range(CELLS) if board[cell] != bool(descent[cell]))
            if not supported(board):
                gates["decoded_supported"] = False
            fixed = [1e3 if on else -1e3 for on in truth]
            try:
                _, replayed, _, _ = decode_exact(fixed)
                if [bool(value) for value in replayed] != truth:
                    gates["noise_reproduced"] = False
            except SystemExit:
                gates["noise_reproduced"] = False
            if all(board[cell] == truth[cell] for cell in range(CELLS) if known[cell]):
                exact += 1
        return {"boards": len(rows), "exact_boards": exact,
                "exact_rate": round(exact / len(rows), 6), "cells_changed": changed,
                "gates": gates}

    def evaluate(cases, lattice_key, with_decode=False, keep_rows=False):
        rows = []
        for case, prepared, target in cases:
            pixels = raster(case.frame.image)
            lattice = (granted_lattice(case.frame.state) if lattice_key == "granted"
                       else stage_lattice_for(pixels))
            data = per_cell(case, prepared, target, lattice)
            row = {"case": case.record.get("sample_id") or case.record.get("name"),
                   "client": case.record.get("client"),
                   "known_cells": int(data["known"].sum()),
                   "truth": data["labels"].astype(int).tolist(),
                   "known": data["known"].astype(int).tolist()}
            for name in ARMS:
                logits = models[name][1](models[name][0], data[features_for[name]])
                present = data["known"]
                row[name] = {"block": counts(logits, data["labels"], present),
                             "exact": bool(np.array_equal((logits > 0.0)[present],
                                                          data["labels"][present])),
                             "logits": logits.tolist()}
            rows.append(row)
        blocks = {name: arm_block(rows, name) for name in ARMS}
        reinforces = {name: decode_arm(rows, name) for name in ARMS} if with_decode else None
        if keep_rows:
            for row in rows:
                for name in ARMS:
                    row[name].pop("logits")
            return blocks, reinforces, rows
        return blocks, reinforces

    primary = list(read.heldout_population(trial=TRIAL))
    primary_cases = [load(row["group_index"], row["view"], row["split"]) for row in primary]
    granted, decode = evaluate(primary_cases, "granted", with_decode=True)
    stage, _ = evaluate(primary_cases, "stage")

    # ---- controls: a within-board label shuffle must collapse --------------------------------
    rng = np.random.default_rng(SEED)
    shuffled, cursor = fit_labels.copy(), 0
    for length in board_lengths:
        shuffled[cursor:cursor + length] = rng.permutation(shuffled[cursor:cursor + length])
        cursor += length
    shuffle_arms = {"A30": (fit_logistic(fit_base, shuffled), apply_logistic),
                    "A158": (fit_logistic(fit_rich, shuffled), apply_logistic)}
    shuffle_blocks = {}
    for name, (model, apply) in shuffle_arms.items():
        blocks = []
        for case, prepared, target in primary_cases:
            data = per_cell(case, prepared, target, granted_lattice(case.frame.state))
            blocks.append(counts(apply(model, data[features_for[name]]), data["labels"],
                                 data["known"]))
        shuffle_blocks[name] = {"error": round(error_rate(pool(blocks)), 6)}
    best = min(ARMS, key=lambda name: granted[name]["error"])
    e_star = float(granted[best]["error"])
    decode_rate = float(decode[best]["exact_rate"])

    # Scope note 1(a): a shuffled fit converges to the empty-predictor's error, which is prevalence.
    prevalence = float(fit_labels.mean())
    shuffled_floor = prevalence - SHUFFLE_BASELINE_ALLOWANCE
    collapse_gap = float(np.mean([block["error"] for block in shuffle_blocks.values()])) - e_star
    collapsed = (all(block["error"] >= shuffled_floor for block in shuffle_blocks.values())
                 and collapse_gap >= SHUFFLE_MINIMUM_GAP)
    controls = {
        "shuffle": {"arms": shuffle_blocks, "prevalence": round(prevalence, 6),
                    "empty_baseline_error": round(prevalence, 6),
                    "floor": round(shuffled_floor, 6),
                    "gap_to_best_arm": round(collapse_gap, 6), "collapsed": collapsed},
        "frame_monotone": {name: {"granted": granted[name]["error"],
                                  "stage": stage[name]["error"],
                                  "granted_not_worse": granted[name]["error"]
                                  <= stage[name]["error"]} for name in ARMS},
    }
    gates_ok = all(decode[best]["gates"].values()) and controls["shuffle"]["collapsed"]
    if not gates_ok:
        verdict = "instrument-invalid"
        reasons = [key for key, value in decode[best]["gates"].items() if not value]
        if not controls["shuffle"]["collapsed"]:
            reasons.append("shuffle_did_not_collapse")
    elif decode_rate >= EXACT_GATE:
        verdict, reasons = "gate-reachable", []
    elif e_star <= CEILING_ERROR * (1.0 - EXPANSION_MARGIN):
        verdict, reasons = "channel-expands", []
    else:
        verdict, reasons = "ceiling-confirmed", []

    # ---- the displacement sweep, on the primary population and the winning arm ---------------
    sweep = None
    if not args.skip_sweep:
        sweep_rows = []
        for axis, offsets in (("u", ((d, 0.0) for d in SWEEP)), ("v", ((0.0, d) for d in SWEEP))):
            for du, dv in offsets:
                if axis == "v" and du == 0.0 and dv == 0.0:
                    continue
                blocks, exact, decoded_exact = [], 0, 0
                for case, prepared, target in primary_cases:
                    pixels = raster(case.frame.image)
                    data = per_cell(case, prepared, target,
                                    displaced(granted_lattice(case.frame.state), du, dv))
                    logits = models[best][1](models[best][0], data[features_for[best]])
                    blocks.append(counts(logits, data["labels"], data["known"]))
                    present, labels = data["known"], data["labels"]
                    identity = logits > 0.0
                    if np.array_equal(identity[present], labels[present]):
                        exact += 1
                    margin = [float(value) if cell else 0.0 for cell, value in zip(present, logits)]
                    _, board, _, _ = decode_exact(margin)
                    board = [bool(value) for value in board]
                    if all(board[cell] == bool(labels[cell]) for cell in range(CELLS) if present[cell]):
                        decoded_exact += 1
                pooled = pool(blocks)
                sweep_rows.append({"axis": axis,
                                   "cells": round(du if axis == "u" else dv, 4),
                                   "error": round(error_rate(pooled), 6),
                                   "exact_boards": exact,
                                   "decoded_exact_boards": decoded_exact,
                                   "f1_at_zero": round(f1(pooled), 6)})
        baseline = next(row["error"] for row in sweep_rows if row["cells"] == 0.0)
        tolerance = baseline * (1.0 + EXPANSION_MARGIN)
        sweep = {"arm": best, "baseline_error": baseline, "tolerance": round(tolerance, 6),
                 "d_90": max([row["cells"] for row in sweep_rows if row["error"] <= tolerance],
                             default=0.0),
                 "d_gate": max([row["cells"] for row in sweep_rows
                                if row["decoded_exact_boards"] >= EXACT_GATE * len(primary_cases)],
                               default=None),
                 "rows": sweep_rows}

    # ---- the declared census of the development split ----------------------------------------
    census = None
    if not args.skip_census:
        census_cases = []
        for group in list(read._split_groups("development"))[:args.census_groups]:
            for view in (0, 1, 2):
                case, prepared, target = load(group, view, "development")
                if int(target["known"].reshape(-1).numpy().astype(bool).sum()) != CELLS:
                    continue
                census_cases.append((case, prepared, target))
        blocks, decoded = evaluate(census_cases, "granted", with_decode=True)
        census = {"boards": len(census_cases), "groups": args.census_groups,
                  "clients": sorted({case.record.get("client") for case, _, _ in census_cases}),
                  "cells": blocks[best]["cells"], "granted": blocks, "decode": decoded}

    report = {
        "instrument": "exp083-pixel-channel", "trial": TRIAL, "card": "EXP-083",
        "card_commit": "37c96bb", "seed": SEED, "space": read.SPACE,
        "declared": {"ceiling_error": CEILING_ERROR, "expansion_margin": EXPANSION_MARGIN,
                     "exact_gate": EXACT_GATE, "sweep": list(SWEEP),
                     "shuffle_baseline_allowance": SHUFFLE_BASELINE_ALLOWANCE,
                     "shuffle_minimum_gap": SHUFFLE_MINIMUM_GAP, "rich_width": RICH_WIDTH,
                     "fit_groups": args.fit_groups, "census_groups": args.census_groups,
                     "support_requirement": SUPPORT_REQUIREMENT},
        "fit": {"boards": len(fit_labels) // CELLS, "skipped": empty_fit,
                "cells": int(len(fit_labels)), "occupied": int(fit_labels.sum()),
                "prevalence": round(float(fit_labels.mean()), 6),
                "features": {"base": int(fit_base.shape[1]), "rich": int(fit_rich.shape[1])},
                "features_sha256": {"base": hashlib.sha256(fit_base.astype("<f8").tobytes()).hexdigest(),
                                    "rich": hashlib.sha256(fit_rich.astype("<f8").tobytes()).hexdigest()}},
        "primary": {"boards": len(primary), "cells": sum(block["cells"] for block in granted.values()) // len(ARMS),
                    "clients": sorted({case.record.get("client") for case, _, _ in primary_cases}),
                    "granted": granted, "stage": stage, "decode": decode},
        "controls": controls,
        "sweep": sweep,
        "census": census,
        "decision": {"verdict": verdict, "reasons": reasons, "arm": best, "e_star": e_star,
                     "expansion_bar": round(CEILING_ERROR * (1.0 - EXPANSION_MARGIN), 8),
                     "decode_rate": decode_rate,
                     "ratio_to_support_requirement": round(SUPPORT_REQUIREMENT / max(e_star, 1e-12), 2)},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if gates_ok else "void",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": verdict, "arm": best, "e_star": e_star,
                      "decode_rate": decode_rate,
                      "granted": {name: granted[name]["error"] for name in ARMS},
                      "stage": {name: stage[name]["error"] for name in ARMS},
                      "exact_granted": {name: granted[name]["exact_boards"] for name in ARMS},
                      "shuffle": controls["shuffle"]["arms"],
                      "d_90": sweep["d_90"] if sweep else None,
                      "census_boards": census["boards"] if census else None,
                      "census_error": (census["granted"][best]["error"] if census else None),
                      "elapsed": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
