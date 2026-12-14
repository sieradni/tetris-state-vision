"""EXP-195: does the fit population's spatial support carry the client the read loses?

The read is a linear map on frozen `64`-wide features fitted on `540` boards a seed, cell by cell. This card fits the same
cells of the same boards with a **depth-balanced cell weight** and nothing else:

    depth(r, c) = |r - top_c|  (distance to the column's highest filled cell; `99` when the column is empty)
    b = 0 for depth 0..2, b = 1 for 3..6, b = 2 for >= 7, b = 3 for an empty column
    weight = 1/n_b, so every bucket carries total weight 1/4

`--arm control` computes the same four buckets on the transposed board, so the same cells carry the same weight magnitudes
under a spatially wrong scoping.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, cell_read, prepare_image, run_model
from tetris_vision.state import Lattice
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import json_ready
from exp141_column_context import design  # noqa: F401  (kept for import parity with the line)
from exp193_input_contrast import auroc, client_medians, folded, git_state, median, pooled_f1

RULED = ("own", "truth")
ROWS, COLUMNS = 20, 10
BUCKETS = 4
BOARDS = 40
BUDGET = 180
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
LAMBDA = 1.0
ITERATIONS = 60
TOLERANCE = 1e-10
MARGIN = 0.020
BANKED = 0.5400303927057506
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
ARMS = ("base", "truth", "mixed", "depth", "depth_control")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "mechanism": ("the truth-refit read is fitted on the same `540` native own-frame fit cells with a depth-balanced cell "
                  "weight: each cell's depth is its distance to its column's highest filled cell, the cells are bucketed "
                  "`0`-`2`, `3`-`6`, `>= 7` and `empty column`, and each carries weight `1/n_b` so every bucket holds total "
                  "weight `1/4`; the encoder, head, checkpoint, training length and the inference image are unchanged"),
    "control": ("`depth_control` computes the same four buckets on the transposed board (rows and columns exchanged), so the "
                "same cells carry the same weight magnitudes under a spatially wrong scoping, at the same cost"),
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement is a "
                 "diagnostic no deployment can compute and is where a client's direction is measured"),
    "seed_definition": ("fit-data draw: training boards at 600000+20000*s+client_index*1000+index, index < 180, for "
                        "s in {0,1,2}; the 120 held-out boards at 700000+client_index*1000+index are identical in every "
                        "seed, and the read is fitted by deterministic Newton from zero"),
    "aggregation": ("a claim is met only if all three seeds clear every component it names; the worst seed decides and "
                    "no statistic is averaged across seeds or frames"),
    "own": {"base_pooled": 0.4556379977009091, "base_board_median": 0.39801980198019804,
            "base_client_median": {"realmatch_fourtris": 0.44047619047619047,
                                   "realmatch_fourwide": 0.3496131042106321,
                                   "realmatch_blueprint": 0.5030120481927711}},
    "truth": {"base_pooled": 0.5224876680530032},
    "prior": {"exp143_truth_own": {0: 0.5400303927057506, 1: 0.5343989453736508, 2: 0.5322066326530612},
              "exp143_truth_truth": {0: 0.47029055056277813, 1: 0.4557660474526393, 2: 0.45577617328519854},
              "exp144_mixed_own": {0: 0.5161182318066443, 1: 0.5114567468980337, 2: 0.5163052137571388},
              "exp144_mixed_truth": {0: 0.5362502459639557, 1: 0.5466961290317365, 2: 0.5382567568226883},
              "exp144_mixed_exact_fourwide": {0: 0.0, 1: 0.0, 2: 0.0},
              "exp144_mixed_exact_fourtris": {0: 0.896741, 1: 0.906297, 2: 0.897255},
              "exp144_mixed_exact_blueprint": {0: 0.873993, 1: 0.875370, 2: 0.870006}},
    "banked": {"pooled": BANKED,
               "client_median": {"realmatch_fourtris": {0: 0.708277, 1: 0.702022, 2: 0.701795},
                                 "realmatch_fourwide": {0: 0.401248, 1: 0.40483, 2: 0.390751},
                                 "realmatch_blueprint": {0: 0.687293, 1: 0.692121, 2: 0.691608}}},
    "auc": {"chance": 0.5, "oriented_above": 0.520},
    "shape": {"feature_width": 64, "parameters_added": 0, "checkpoint": "unchanged", "training": "none",
              "fit_rows_per_client": 180, "buckets": BUCKETS, "lambda": LAMBDA, "iterations": ITERATIONS,
              "inference_image": "unchanged"},
    "note": ("the bar is the banked read plus the programme's `0.020` floor; every other figure is a committed prior the "
             "admission gates reproduce per seed at the tolerance the card that published it used"),
    "diagnostics": {
        "what": ("the shipped head's own read (`logit > 0`, no refit) on the held-out boards at the shipped frame, split by "
                 "depth to the column's surface, so the card names the spatial population the fit is starved of before the "
                 "block"),
        "boards": 60,
        "rows": {"realmatch_fourtris": {"band": 0.4889, "interior": 0.4797, "all": 0.4813},
                 "realmatch_fourwide": {"band": 0.4876, "interior": 0.3235, "all": 0.3451},
                 "realmatch_blueprint": {"band": 0.6419, "interior": 0.6067, "all": 0.6128}},
        "reproduce": "scripts/exp195_depth_support.py --depth-probe",
    },
}


def depth_grid(grid):
    """Distance of each cell to its column's surface, `99` for an empty column."""
    out = np.full(grid.shape, 99, dtype=int)
    for column in range(grid.shape[1]):
        filled = np.nonzero(grid[:, column] > 0.5)[0]
        if not len(filled):
            continue
        top = int(filled.min())
        for row in range(grid.shape[0]):
            out[row, column] = abs(row-top)
    return out


def buckets(grid, transpose=False):
    """The card's four depth buckets, or the same buckets on the transposed board for the control."""
    depth = depth_grid(grid.T if transpose else grid)
    index = np.full(depth.shape, 2, dtype=int)
    index = np.where(depth <= 6, 1, index)
    index = np.where(depth <= 2, 0, index)
    return np.where(depth == 99, 3, index)


def cell_weights(grid, transpose=False):
    """`1/n_b` a cell, so every bucket carries total weight `1/4`."""
    index = buckets(grid, transpose).ravel()
    counted = np.bincount(index, minlength=BUCKETS).astype(np.float64)
    weights = np.zeros_like(counted)
    present = counted > 0
    weights[present] = 1.0/(counted[present]*float(present.sum()))
    return weights[index]


def fit_weighted(features, targets, weights, lam=LAMBDA, iterations=ITERATIONS, tolerance=TOLERANCE):
    """L2 logistic regression by Newton steps with per-row weights, so the fit is reproducible without a library."""
    design = np.concatenate((features, np.ones((features.shape[0], 1))), axis=1)
    penalty = np.full(design.shape[1], lam)
    penalty[-1] = 1e-9
    coefficients = np.zeros(design.shape[1])
    step = 0
    for step in range(iterations):
        scores = design @ coefficients
        probabilities = 1.0/(1.0+np.exp(-scores))
        gradient = design.T @ (weights*(probabilities-targets))+penalty*coefficients
        curvature = weights*probabilities*(1.0-probabilities)+1e-9
        hessian = (design*curvature[:, None]).T @ design+np.diag(penalty)
        update = np.linalg.solve(hessian, gradient)
        coefficients = coefficients-update
        if float(np.max(np.abs(update))) < tolerance:
            break
    return coefficients[:-1], float(coefficients[-1]), step+1


def depth_probe(read, boards=20):
    """The shipped head's own read split by depth, no refit."""
    rows = {}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        counts = {name: [0.0, 0.0, 0.0] for name in ("band", "interior", "all")}
        for index in range(boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            prepared = prepare_image(drawn.image, max_side=read.max_side)
            cells = cell_read(run_model(read.model, prepared), prepared)
            visible = cells["visible"].numpy()
            predicted = (cells["logits"].numpy() > 0) & visible
            truth = truth_grid(drawn.state)
            depth = depth_grid(truth)
            for name, mask in (("band", depth <= 2), ("interior", depth == 99) | (depth > 2), ("all", np.ones_like(depth, bool))):
                mask = mask & visible
                target, chosen = truth[mask], predicted[mask]
                counts[name][0] += float((target*chosen).sum())
                counts[name][1] += float(((1-target)*chosen).sum())
                counts[name][2] += float((target*(1-chosen)).sum())
        rows[client.name] = {name: round(2*values[0]/max(2*values[0]+values[1]+values[2], 1.0), 4)
                             for name, values in counts.items()}
        print(client.name, rows[client.name], flush=True)
    return rows


def summarise(per_seed, seeds):
    names = ("the_depth_balanced_fit_beats_the_banked_read", "the_control_does_not_lift")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused")) for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_depth_balanced_fit_beats_the_banked_read"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "depth-support-adopts"
    elif aggregation["the_control_does_not_lift"]["met"] and all(
            per_seed[str(block)]["claims"]["the_depth_balanced_fit_beats_the_banked_read"]["pooled_beats_banked"]
            for block in seeds):
        attribution = "depth-support-lifts-but-harms-a-client"
    else:
        attribution = "depth-support-fails"
    spread = {}
    for frame in RULED:
        for arm in ARMS:
            values = [per_seed[str(block)]["totals"][frame][arm] for block in seeds]
            spread[f"{frame}_{arm}_pooled"] = {"values": values, "spread": float(max(values)-min(values))}
    return aggregation, bool(void), verdicts, attribution, spread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--parts", type=str, default=None)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp195-depth-support.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    parser.add_argument("--depth-probe", action="store_true")
    arguments = parser.parse_args(argv)
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())

    if arguments.parts:
        parts = [json.loads(Path(name).read_text(encoding="utf-8"))
                 for name in arguments.parts.split(",") if name.strip()]
        per_seed, population, elapsed = {}, None, 0.0
        for part in parts:
            per_seed.update(part["seeds"])
            population = population or part["population"]
            elapsed += float(part.get("seconds", 0.0))
        merged = tuple(sorted(int(block) for block in per_seed))
        if population is not None:
            population = dict(population, seeds=list(merged))
        aggregation, void, verdicts, attribution, spread = summarise(per_seed, merged)
        report = {"experiment": "EXP-195", "git": git_state(), "question": parts[0]["question"],
                  "shipping_frame": BAR["ships_at"], "bar": BAR, "void": void, "verdicts": verdicts,
                  "attribution": attribution, "aggregation": aggregation, "spread": spread,
                  "seeds": per_seed, "seconds": round(elapsed, 3),
                  "merged_from": [str(name) for name in arguments.parts.split(",") if name.strip()],
                  "population": population}
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(json_ready(report), indent=1)+"\n", encoding="utf-8", newline="\n")
        print(json.dumps({"void": void, "attribution": attribution, "verdicts": verdicts,
                          "aggregation": aggregation}, indent=1))
        return 0

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    if not isinstance(model.occupancy, torch.nn.Linear):
        raise SystemExit(f"the occupancy head is {type(model.occupancy).__name__}, not the published "
                         "Linear(dimension, 1) this card refits")
    captured = []
    handle = model.occupancy.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    capture = type("Capture", (), {"live": captured})()

    def granted_lattice(state):
        frame = lattice_dict(state.board.lattice)
        return Lattice(*(tuple(frame[key]) for key in ("origin", "u", "v")))

    if arguments.depth_probe:
        print(json.dumps(depth_probe(read), indent=1))
        handle.remove()
        return 0

    started = time.perf_counter()
    training = [client for client in REAL_MATCH_CLIENTS_V4 if not client.held_out]
    decision_rows = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            granted = granted_lattice(drawn.state)
            entry = {"client": client.name, "frames": {}}
            for frame in RULED:
                placement = None if frame == "own" else granted
                entry["frames"][frame] = {"native": folded(read, capture, drawn.image, placement, "native"), "truth": truth}
            decision_rows.append(entry)
        print(f"  decision {client.name} done", flush=True)

    per_seed = {}
    for block in seeds:
        rows = []
        for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
            if client.held_out:
                continue
            for index in range(arguments.budget):
                seed = 600000+SEED_OFFSET*block+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                entry = {"label": truth_grid(drawn.state), "own": {}, "truth": {}}
                entry["own"]["native"] = folded(read, capture, drawn.image, None, "native")
                entry["truth"]["native"] = folded(read, capture, drawn.image, granted_lattice(drawn.state), "native")
                rows.append(entry)
            print(f"  seed {block} fit corpus {client.name}", flush=True)

        def stack(rows, frame, mode):
            return np.concatenate([row[frame][mode]["features"][row[frame][mode]["visible"].ravel()] for row in rows])

        def labels(rows, frame, mode):
            return np.concatenate([row["label"].ravel()[row[frame][mode]["visible"].ravel()]
                                   for row in rows]).astype(np.float64)

        def weight_vector(rows, transpose):
            return np.concatenate([cell_weights(row["label"], transpose)[row["own"]["native"]["visible"].ravel()]
                                   for row in rows])

        own = stack(rows, "own", "native")
        exact = stack(rows, "truth", "native")
        truth_own = labels(rows, "own", "native")
        truth_exact = labels(rows, "truth", "native")
        flat = np.ones(own.shape[0], dtype=np.float64)
        balanced = weight_vector(rows, False)
        transposed = weight_vector(rows, True)

        spaces = {}
        mean, deviation = own.mean(0), own.std(0)+1e-9
        weight, bias, steps = fit_weighted((own-mean)/deviation, truth_own, flat*len(flat)/max(flat.sum(), 1.0))
        spaces["truth"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation, "steps": steps}
        union = np.concatenate([own, exact])
        union_mean, union_deviation = union.mean(0), union.std(0)+1e-9
        weight, bias, steps = fit_weighted((union-union_mean)/union_deviation,
                                           np.concatenate([truth_own, truth_exact]),
                                           np.ones(union.shape[0], dtype=np.float64))
        spaces["mixed"] = {"weight": weight, "bias": bias, "mean": union_mean,
                           "deviation": union_deviation, "steps": steps}
        for arm, weights in (("depth", balanced), ("depth_control", transposed)):
            scaled = weights*len(weights)/max(weights.sum(), 1e-9)
            weight, bias, steps = fit_weighted((own-mean)/deviation, truth_own, scaled)
            spaces[arm] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation, "steps": steps,
                           "bucket_weight_max": float(weights.max()), "bucket_weight_min": float(weights.min())}

        boards = []
        pooled = {frame: {arm: [] for arm in ARMS} for frame in RULED}
        scores = {frame: {arm: {name: [] for name in CLIENTS}
                          for arm in ("base", "mixed", "depth", "depth_control")} for frame in RULED}
        for row in decision_rows:
            name = row["client"]
            record = {"client": name, "held_out": True, "arms": {}}
            for frame in RULED:
                data = row["frames"][frame]
                truth, visible = data["truth"], data["native"]["visible"]
                predicted = (data["native"]["logit"] > 0) & visible
                record["arms"][frame] = {"f1_base": float(f1(truth, predicted))}
                pooled[frame]["base"].append((truth[visible], predicted[visible]))
                scores[frame]["base"][name].append((data["native"]["logit"][visible].ravel(), truth[visible].ravel()))
                for arm in ("truth", "mixed", "depth", "depth_control"):
                    space = spaces[arm]
                    matrix = (data["native"]["features"]-space["mean"])/space["deviation"]
                    logits = (matrix @ space["weight"]+space["bias"]).reshape(truth.shape)
                    chosen = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, chosen))
                    pooled[frame][arm].append((truth[visible], chosen[visible]))
                    if arm in scores[frame]:
                        scores[frame][arm][name].append((logits[visible].ravel(), truth[visible].ravel()))
            boards.append(record)
        print(f"  seed {block} scored", flush=True)

        totals = {}
        for frame in RULED:
            summary = [board["arms"][frame] for board in boards]
            entry = {"base": pooled_f1(pooled[frame]["base"]),
                     "base_board_median": median([row["f1_base"] for row in summary]),
                     "base_client_median": client_medians(boards, frame, "f1_base")}
            for arm in ARMS:
                entry[arm] = pooled_f1(pooled[frame][arm])
                entry[f"{arm}_board_median"] = median([row[f"f1_{arm}"] for row in summary])
                entry[f"{arm}_client_median"] = client_medians(boards, frame, f"f1_{arm}")
            totals[frame] = entry

        measured = {frame: {arm: {} for arm in scores[frame]} for frame in RULED}
        for frame in RULED:
            for arm in measured[frame]:
                for name in CLIENTS:
                    pairs = scores[frame][arm][name]
                    measured[frame][arm][name] = None if not pairs else auroc(
                        np.concatenate([value for value, _ in pairs]),
                        np.concatenate([truth for _, truth in pairs]))

        gates = {
            "base_reproduced": bool(abs(totals["own"]["base"]-BAR["own"]["base_pooled"]) <= 1e-12),
            "base_truth_reproduced": bool(abs(totals["truth"]["base"]-BAR["truth"]["base_pooled"]) <= 1e-12),
            "truth_arm_reproduces_exp143": bool(
                abs(totals["own"]["truth"]-BAR["prior"]["exp143_truth_own"][block]) <= 1e-6
                and abs(totals["truth"]["truth"]-BAR["prior"]["exp143_truth_truth"][block]) <= 1e-6),
            "mixed_arm_reproduces_exp144": bool(
                abs(totals["own"]["mixed"]-BAR["prior"]["exp144_mixed_own"][block]) <= 1e-6
                and abs(totals["truth"]["mixed"]-BAR["prior"]["exp144_mixed_truth"][block]) <= 1e-6
                and abs(totals["truth"]["mixed_client_median"]["realmatch_fourwide"]
                        - BAR["prior"]["exp144_mixed_exact_fourwide"][block]) <= 1e-6
                and abs(totals["truth"]["mixed_client_median"]["realmatch_fourtris"]
                        - BAR["prior"]["exp144_mixed_exact_fourtris"][block]) <= 1e-6
                and abs(totals["truth"]["mixed_client_median"]["realmatch_blueprint"]
                        - BAR["prior"]["exp144_mixed_exact_blueprint"][block]) <= 1e-6),
            "shipped_board_median_reproduced": bool(
                abs(totals["own"]["base_board_median"]-BAR["own"]["base_board_median"]) <= 1e-9),
        }

        candidate = {"pooled": totals["own"]["depth"], "banked": BANKED, "bar": BANKED+MARGIN,
                     "pooled_beats_banked": bool(totals["own"]["depth"] >= BANKED+MARGIN),
                     "client_median_change_vs_banked": {
                         name: float(totals["own"]["depth_client_median"][name]
                                     - BAR["banked"]["client_median"][name][block]) for name in CLIENTS},
                     "fourwide_auroc": measured["truth"]["depth"]["realmatch_fourwide"],
                     "fourwide_bar": BAR["auc"]["oriented_above"]}
        candidate["no_client_harmed"] = bool(
            all(value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_above_chance"] = bool(candidate["fourwide_auroc"] is not None
                                                  and candidate["fourwide_auroc"] >= BAR["auc"]["oriented_above"])
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_above_chance"])

        control = {"depth_minus_control": float(totals["own"]["depth"]-totals["own"]["depth_control"]),
                   "margin": MARGIN}
        control["clears"] = bool(control["depth_minus_control"] >= MARGIN)

        per_seed[str(block)] = {
            "gates": gates, "totals": totals, "signal": measured,
            "claims": {"the_depth_balanced_fit_beats_the_banked_read": candidate,
                       "the_control_does_not_lift": control},
            "fit": {arm: {"steps": spaces[arm]["steps"]} for arm in spaces},
        }
        print(f"  seed {block}: base own {totals['own']['base']:.6f} truth {totals['own']['truth']:.6f} "
              f"depth {totals['own']['depth']:.6f} control {totals['own']['depth_control']:.6f} | "
              f"fourwide aur {candidate['fourwide_auroc']}", flush=True)

    handle.remove()
    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {"experiment": "EXP-195", "git": git_state(),
              "question": ("does fitting the read on a depth-balanced spatial support of the same fit boards carry the "
                           "client whose error sits in the interior, and beat the banked read?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "spread": spread,
              "seeds": per_seed, "seconds": round(time.perf_counter()-started, 3),
              "population": {"fit_clients": [client.name for client in training],
                             "fit_boards_per_client": arguments.budget,
                             "held_out_boards": len(decision_rows), "seeds": list(seeds)}}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        try:
            written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        except json.JSONDecodeError:
            written = None
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(report), indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"void": bool(void), "attribution": attribution, "verdicts": verdicts,
                      "aggregation": aggregation}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
