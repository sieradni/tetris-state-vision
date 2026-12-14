"""EXP-189: can the read's map be repaired from the client's own unlabelled manifold?

EXP-188 settled the moments: a label-free first/second-moment alignment lifts the shipped read to `0.512253`-
class and leaves `realmatch_fourwide` anti-ranked (`0.313100`-class against a `0.520` bar), while a first-order
per-client constant reproduces that client's sub-chance AUROC to the last digit. So the defect is in which
direction the map points, not in where its cells sit. EXP-145's bound says the frozen features carry the
answer (`0.955133` fitted on the client's own rows), so a per-client direction exists and no label may name it.

This card changes **the geometry the map is fitted in**, per client, from that client's own unlabelled cells:
a graph-manifold read. Each client's unlabelled cell features at one frame form a self-tuned `k`-nearest-
neighbour graph (`k = 10`, `w_ij = exp(-d_ij^2 / sigma_i^2)` with `sigma_i` the distance to that cell's own
`k`-th neighbour), and the direction is fitted by

    w = (Xs^T Xs / n_s + lambda1 I + lambda2 X^T L X / n_u)^-1 (Xs^T ys / n_s + lambda1 w0)

with `L` the symmetric normalised Laplacian of that client's graph, `Xs`/`ys` the labelled fit rows of that
seed, and `w0` the `mixed` head (EXP-144). The manifold term asks the direction to vary smoothly along the
client's own density, so a client whose cells sit on a different manifold gets a different direction without a
label. Three declared arms follow:

- `graph` - the candidate: `lambda1 = 1.0`, `lambda2 = 1.0`, `w0` the `mixed` head, source rows at a declared
  deterministic stride of `8,000`.
- `graph_swapped` - the **wrong-mechanism control**: the identical fit with the *next* client's graph
  (`L` built from another client's unlabelled cells). Same pixels, same forward pass, same cost, wrong
  structure; a mechanism lifts only the arm that uses the client's own graph.
- `composed` - the banked read (`0.540030`, EXP-143's truth refit) with `w0` its own head, the source rows
  dropped, and the same manifold term; `composed_swapped` is its identical-control.

No target label, no held-out label, no projection, no per-board term, no tuned constant: `k`, both `lambda`s,
the stride and the estimator are fixed here. Inference stays one linear map and plain `logit > 0`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser
from tetris_vision.state import Lattice
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import constrained, json_ready
from exp139_surface_distillation import Features, fit_logistic
from exp141_column_context import design

RULED = ("own", "truth")
BOARDS = 40
BUDGET = 180
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
ARMS = ("base", "truth", "mixed", "graph", "graph_swapped", "composed", "composed_swapped")
NEIGHBOURS = 10
LAMBDA_ANCHOR = 1.0
LAMBDA_GRAPH = 1.0
SOURCE_STRIDE_ROWS = 8000
MARGIN = 0.020
BANKED = 0.5400303927057506
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "estimator": ("`w = (Xs^T Xs/n_s + lambda1 I + lambda2 X^T L X/n_u)^-1 (Xs^T ys/n_s + lambda1 w0)` in the `mixed` "
                  "design's standardised space, `L = I - D^-1/2 W D^-1/2` the symmetric normalised Laplacian of the "
                  "client's own unlabelled cells at that frame, `lambda1 = lambda2 = 1.0`, `w0` the `mixed` head for the "
                  "candidate and the truth refit's head for the composed arm (which drops the source rows), and `Xs` a "
                  "deterministic stride of `8,000` rows of that seed's labelled fit design"),
    "graph": ("self-tuned `k = 10` nearest neighbours over one client's unlabelled cell features at one frame, "
              "`w_ij = exp(-d_ij^2 / sigma_i^2)` with `sigma_i` the distance to cell `i`'s own `k`-th neighbour, "
              "symmetrised by the maximum of the two directed weights; the graph is transductive over that client's "
              "own `8,000` cells and is stated as such"),
    "control": ("`graph_swapped` and `composed_swapped` are the identical estimator run on the next client's graph in "
                "declaration order - the same pixels, the same forward pass, the same cost and the wrong structure"),
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement is a "
                 "diagnostic no deployment can compute and is where a client's direction is measured"),
    "seed_definition": ("fit-data draw: training boards at 600000+20000*s+client_index*1000+index, index < 180, for "
                        "s in {0,1,2}; the 120 held-out boards at 700000+client_index*1000+index are identical in every "
                        "seed, and the fitter is deterministic Newton from zero"),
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
              "exp144_mixed_exact_blueprint": {0: 0.873993, 1: 0.875370, 2: 0.870006},
              "exp145_fourwide_mixed_auroc": {0: 0.18605, 1: 0.175564, 2: 0.17358},
              "exp188_coral_own": {0: 0.5122529644268775, 1: 0.5165684348395547, 2: 0.5159120310478655},
              "exp188_swapped_own": {0: 0.43882666666666664, 1: 0.4345401234567901, 2: 0.44060185185185184},
              "exp188_coral_fourwide_auroc": {0: 0.3131, 1: 0.3047, 2: 0.305}},
    "banked": {"pooled": BANKED,
               "client_median": {"realmatch_fourtris": {0: 0.708277, 1: 0.702022, 2: 0.701795},
                                 "realmatch_fourwide": {0: 0.401248, 1: 0.40483, 2: 0.390751},
                                 "realmatch_blueprint": {0: 0.687293, 1: 0.692121, 2: 0.691608}}},
    "auc": {"chance": 0.5, "oriented_above": 0.520},
    "note": ("the bar is the banked read plus the programme's `0.020` floor; every other figure is a committed prior "
             "the admission gates reproduce per seed at the tolerances the cards that published them used"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def median(values):
    return float(np.median(values)) if values else None


def client_medians(boards, frame, key):
    return {name: median([board["arms"][frame][key] for board in boards if board["client"] == name])
            for name in CLIENTS}


def auroc(scores, labels):
    positives = labels > 0.5
    count_pos = int(positives.sum())
    count_neg = int(labels.size-count_pos)
    if count_pos == 0 or count_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size)
    ranks[order] = np.arange(1, scores.size+1)
    return float((ranks[positives].sum()-count_pos*(count_pos+1)/2)/(count_pos*count_neg))


def graph_term(features, neighbours=NEIGHBOURS, block=1000):
    """`X^T L X / n` for the symmetric normalised Laplacian of the self-tuned kNN graph."""
    count, dimension = features.shape
    squared = np.einsum("ij,ij->i", features, features)
    rows, columns, weights = [], [], []
    for start in range(0, count, block):
        stop = min(start+block, count)
        chunk = features[start:stop]
        distance = squared[start:stop, None]+squared[None, :]-2.0*(chunk @ features.T)
        np.maximum(distance, 0.0, out=distance)
        order = np.argpartition(distance, neighbours, axis=1)[:, :neighbours+1]
        values = np.take_along_axis(distance, order, axis=1)
        sigma = np.sqrt(np.maximum(values[:, -1], 1e-12))
        kept = values[:, 1:]
        kept_index = order[:, 1:]
        pair_weights = np.exp(-kept/(sigma[:, None]**2))
        rows.append(np.repeat(np.arange(start, stop), neighbours))
        columns.append(kept_index.ravel())
        weights.append(pair_weights.ravel())
    row = np.concatenate(rows)
    column = np.concatenate(columns)
    weight = np.concatenate(weights)
    key = row*count+column
    swapped_key = column*count+row
    # symmetrise: the maximum of the two directed weights, written once per unordered pair
    lookup = {}
    for index in range(weight.size):
        pair = (min(key[index], swapped_key[index]), max(key[index], swapped_key[index]))
        if weight[index] > lookup.get(pair, 0.0):
            lookup[pair] = weight[index]
    pair_rows = np.array([pair[0]//count for pair in lookup], dtype=np.int64)
    pair_columns = np.array([pair[1] % count for pair in lookup], dtype=np.int64)
    pair_weights = np.array(list(lookup.values()), dtype=np.float64)
    degree = np.bincount(pair_rows, weights=pair_weights, minlength=count)+1e-12
    inverse = 1.0/np.sqrt(degree)
    scaled = features*inverse[:, None]
    adjacency = np.zeros((dimension, dimension))
    steps = 200000
    for start in range(0, pair_rows.size, steps):
        stop = min(start+steps, pair_rows.size)
        left = scaled[pair_rows[start:stop]]*pair_weights[start:stop, None]
        adjacency += left.T @ scaled[pair_columns[start:stop]]
    identity_mass = (scaled*degree[:, None]).T @ scaled
    return (identity_mass-adjacency)/count


def rate_matched_bias(weight, features, share):
    """The intercept that makes `share` of the client's own cells cross zero (V-399, declared).

    A new direction has its own level, and a source head's intercept is not that level. Matching the source
    head's *positive share* on that seed's labelled rows costs one scalar, uses no target label, and keeps the
    arm scored on its direction instead of on a level the source head cannot carry.
    """
    scores = features @ weight
    if not 0.0 < share < 1.0:
        return 0.0
    return float(-np.quantile(scores, 1.0-share))


def manifold_map(features, source_design, source_targets, anchor, anchor_weight):
    """The declared estimator: anchor plus the client's own graph, one 64x64 solve.

    The manifold term is divided by its own trace and multiplied by the labelled data term's trace, so the two
    carry the same total weight over the `64` dimensions whatever a client's graph happens to measure. Without
    that normalisation the term's scale is a property of the client rather than of the design and the declared
    `lambda2 = 1.0` would mean a different thing on every client (V-399, and the disclosed pilot).
    """
    dimension = anchor.shape[0]
    system = LAMBDA_ANCHOR*np.eye(dimension)
    right = LAMBDA_ANCHOR*anchor
    if source_design is not None:
        data = (source_design.T @ source_design)/source_design.shape[0]
        system = system+data
        right = right+(source_design.T @ source_targets)/source_design.shape[0]
        reference = float(np.trace(data))
    else:
        reference = float(dimension)
    manifold = graph_term(features)
    trace = float(np.trace(manifold))
    if trace > 0.0:
        manifold = manifold*(reference/trace)
    system = system+LAMBDA_GRAPH*manifold
    return np.linalg.solve(system, right)


def beats(entry, baseline, arm, prefix, margin):
    pooled_ok = entry[arm] >= baseline[f"{prefix}_pooled"]+margin
    board_ok = entry[f"{arm}_board_median"] >= baseline[f"{prefix}_board_median"]+margin
    clients_ok = all(entry[f"{arm}_client_median"][name] >= baseline[f"{prefix}_client_median"][name]+margin
                     for name in CLIENTS)
    return {"pooled": entry[arm], "pooled_clears": bool(pooled_ok),
            "board_median": entry[f"{arm}_board_median"], "board_median_clears": bool(board_ok),
            "client_medians": entry[f"{arm}_client_median"], "client_medians_clear": bool(clients_ok),
            "clears": bool(pooled_ok and board_ok and clients_ok)}


def summarise(per_seed, seeds):
    names = ("the_graph_map_beats_the_banked_read", "the_control_does_not_lift",
             "composition_is_additive")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_graph_map_beats_the_banked_read"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "graph-map-adopts"
    elif aggregation["the_graph_map_beats_the_banked_read"]["met"]:
        attribution = "graph-map-lifts-but-not-over-its-control"
    else:
        attribution = "graph-map-fails"
    spread = {}
    for frame in RULED:
        for arm in ARMS:
            values = [per_seed[str(block)]["totals"][frame][arm] for block in seeds]
            spread[f"{frame}_{arm}_pooled"] = {"values": values,
                                               "spread": float(max(values)-min(values))}
    return aggregation, bool(void), verdicts, attribution, spread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--parts", type=str, default=None,
                        help="comma list of per-seed part reports to merge instead of running")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp189-graph-map.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())

    if arguments.parts:
        parts = [json.loads(Path(name).read_text(encoding="utf-8"))
                 for name in arguments.parts.split(",") if name.strip()]
        if not parts:
            raise SystemExit("no part reports to merge")
        per_seed, population, elapsed = {}, None, 0.0
        for part in parts:
            per_seed.update(part["seeds"])
            population = population or part["population"]
            elapsed += float(part.get("seconds", 0.0))
        merged_seeds = tuple(sorted(int(block) for block in per_seed))
        if population is not None:
            population = dict(population, seeds=list(merged_seeds))
        aggregation, void, verdicts, attribution, spread = summarise(per_seed, merged_seeds)
        report = {"experiment": "EXP-189", "git": git_state(), "question": parts[0]["question"],
                  "shipping_frame": BAR["ships_at"], "bar": BAR, "void": void, "verdicts": verdicts,
                  "attribution": attribution, "aggregation": aggregation, "spread": spread,
                  "seeds": per_seed, "seconds": round(elapsed, 3),
                  "merged_from": [str(name) for name in arguments.parts.split(",") if name.strip()],
                  "population": population}
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(json_ready(report), indent=1)+"\n", encoding="utf-8",
                                    newline="\n")
        print(json.dumps({"void": void, "attribution": attribution, "verdicts": verdicts,
                          "aggregation": aggregation}, indent=1))
        return 0

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    if not isinstance(model.occupancy, torch.nn.Linear):
        raise SystemExit(f"the occupancy head is {type(model.occupancy).__name__}, not the published "
                         "Linear(dimension, 1) this card refits")
    capture = Features(model)

    def granted_lattice(state):
        frame = lattice_dict(state.board.lattice)
        return Lattice(*(tuple(frame[key]) for key in ("origin", "u", "v")))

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
                cells, features = capture.read(read, drawn.image, None if frame == "own" else granted)
                entry["frames"][frame] = {"features": design(features),
                                          "visible": cells["visible"].numpy(),
                                          "logit": cells["logits"].numpy(),
                                          "truth": truth}
            decision_rows.append(entry)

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
                truth = truth_grid(drawn.state)
                granted = granted_lattice(drawn.state)
                cells, own = capture.read(read, drawn.image, None)
                visible_own = cells["visible"].numpy().ravel()
                cells_exact, exact = capture.read(read, drawn.image, granted)
                visible_exact = cells_exact["visible"].numpy().ravel()
                rows.append({"own": design(own), "visible_own": visible_own,
                             "exact": design(exact), "visible_exact": visible_exact,
                             "truth": truth.ravel()})
            print(f"  seed {block} fit corpus {client.name} (both placements)", flush=True)

        own_design = np.concatenate([row["own"][row["visible_own"]] for row in rows])
        exact_design = np.concatenate([row["exact"][row["visible_exact"]] for row in rows])
        truth_own = np.concatenate([row["truth"][row["visible_own"]] for row in rows]).astype(np.float64)
        truth_exact = np.concatenate([row["truth"][row["visible_exact"]] for row in rows]).astype(np.float64)

        mean, deviation = own_design.mean(0), own_design.std(0)+1e-9
        union = np.concatenate([own_design, exact_design])
        union_truth = np.concatenate([truth_own, truth_exact])
        mixed_mean, mixed_deviation = union.mean(0), union.std(0)+1e-9
        standardised_union = (union-mixed_mean)/mixed_deviation

        heads = {}
        weight, bias, steps = fit_logistic((own_design-mean)/deviation, truth_own)
        heads["truth"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation,
                          "steps": steps}
        weight, bias, steps = fit_logistic(standardised_union, union_truth)
        heads["mixed"] = {"weight": weight, "bias": bias, "mean": mixed_mean,
                          "deviation": mixed_deviation, "steps": steps}

        stride = max(1, standardised_union.shape[0]//SOURCE_STRIDE_ROWS)
        source_design = standardised_union[::stride]
        source_targets = union_truth[::stride]
        source_share = float(np.mean((source_design @ heads["mixed"]["weight"]
                                      + heads["mixed"]["bias"]) > 0))
        own_share = float(np.mean((((own_design-mean)/deviation) @ heads["truth"]["weight"]
                                   + heads["truth"]["bias"]) > 0))

        # Two spaces are needed: the candidate is anchored at the `mixed` head and lives in its standardised
        # space, the composed arm is anchored at the truth refit and lives in the space its `0.540030` was
        # measured in. A weight is not portable between them, so neither arm is evaluated out of its own.
        targets = {space: {frame: {} for frame in RULED} for space in ("mixed", "own")}
        for space, shift, scale in (("mixed", mixed_mean, mixed_deviation),
                                    ("own", heads["truth"]["mean"], heads["truth"]["deviation"])):
            for frame in RULED:
                for name in CLIENTS:
                    targets[space][frame][name] = np.concatenate(
                        [((row["frames"][frame]["features"]-shift)/scale)
                         [row["frames"][frame]["visible"].ravel()]
                         for row in decision_rows if row["client"] == name])
        order = list(CLIENTS)

        maps = {}
        for frame in RULED:
            maps[frame] = {}
            for name in CLIENTS:
                swapped = order[(order.index(name)+1) % len(order)]
                maps[frame][name] = {
                    "graph": manifold_map(targets["mixed"][frame][name], source_design, source_targets,
                                          heads["mixed"]["weight"], True),
                    "graph_swapped": manifold_map(targets["mixed"][frame][swapped], source_design,
                                                  source_targets, heads["mixed"]["weight"], True),
                    "composed": manifold_map(targets["own"][frame][name], None, None,
                                             heads["truth"]["weight"], False),
                    "composed_swapped": manifold_map(targets["own"][frame][swapped], None, None,
                                                     heads["truth"]["weight"], False),
                }
                maps[frame][name]["bias"] = {
                    "graph": rate_matched_bias(maps[frame][name]["graph"],
                                               targets["mixed"][frame][name], source_share),
                    "graph_swapped": rate_matched_bias(maps[frame][name]["graph_swapped"],
                                                       targets["mixed"][frame][name], source_share),
                    "composed": rate_matched_bias(maps[frame][name]["composed"],
                                                  targets["own"][frame][name], own_share),
                    "composed_swapped": rate_matched_bias(maps[frame][name]["composed_swapped"],
                                                          targets["own"][frame][name], own_share),
                }
            print(f"  seed {block} manifolds {frame} done", flush=True)

        boards = []
        pooled = {frame: {arm: [] for arm in ARMS} for frame in RULED}
        pooled_client = {frame: {arm: {name: [] for name in CLIENTS} for arm in ARMS}
                         for frame in RULED}
        scores = {frame: {arm: {name: [] for name in CLIENTS}
                          for arm in ("base", "mixed", "graph", "composed")} for frame in RULED}
        for row in decision_rows:
            name = row["client"]
            record = {"client": name, "held_out": True, "arms": {}}
            for frame in RULED:
                data = row["frames"][frame]
                visible, truth = data["visible"], data["truth"]
                predicted = (data["logit"] > 0) & visible
                record["arms"][frame] = {"f1_base": float(f1(truth, predicted))}
                pooled[frame]["base"].append((truth[visible], predicted[visible]))
                pooled_client[frame]["base"][name].append((truth[visible], predicted[visible]))
                scores[frame]["base"][name].append((data["logit"].reshape(truth.shape)[visible].ravel(),
                                                    truth[visible].ravel()))
                for arm in ("truth", "mixed"):
                    head = heads[arm]
                    scored = (data["features"]-head["mean"])/head["deviation"]
                    logits = (scored @ head["weight"]+head["bias"]).reshape(truth.shape)
                    chosen = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, chosen))
                    pooled[frame][arm].append((truth[visible], chosen[visible]))
                    pooled_client[frame][arm][name].append((truth[visible], chosen[visible]))
                    if arm == "mixed":
                        scores[frame]["mixed"][name].append((logits[visible].ravel(),
                                                            truth[visible].ravel()))
                standardised = (data["features"]-mixed_mean)/mixed_deviation
                own_space = (data["features"]-heads["truth"]["mean"])/heads["truth"]["deviation"]
                for arm in ("graph", "graph_swapped", "composed", "composed_swapped"):
                    space = own_space if arm.startswith("composed") else standardised
                    bias = maps[frame][name]["bias"][arm]
                    logits = (space @ maps[frame][name][arm]+bias).reshape(truth.shape)
                    chosen = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, chosen))
                    pooled[frame][arm].append((truth[visible], chosen[visible]))
                    pooled_client[frame][arm][name].append((truth[visible], chosen[visible]))
                    if arm in ("graph", "composed"):
                        scores[frame][arm][name].append((logits[visible].ravel(),
                                                        truth[visible].ravel()))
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

        measured = {frame: {arm: {} for arm in ("base", "mixed", "graph", "composed")}
                    for frame in RULED}
        for frame in RULED:
            for arm in measured[frame]:
                for name in CLIENTS:
                    pairs = scores[frame][arm][name]
                    measured[frame][arm][name] = None if not pairs else auroc(
                        np.concatenate([s for s, _ in pairs]), np.concatenate([t for _, t in pairs]))
        def board_auroc(frame, arm, name):
            pairs = scores[frame][arm][name]
            values = [auroc(score, truth) for score, truth in pairs]
            return median([value for value in values if value is not None])

        median_auroc = {frame: {arm: {name: board_auroc(frame, arm, name) for name in CLIENTS}
                                for arm in measured[frame]} for frame in RULED}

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

        candidate = {"pooled": totals["own"]["graph"],
                     "banked": BANKED, "bar": BANKED+MARGIN,
                     "pooled_beats_banked": bool(totals["own"]["graph"] >= BANKED+MARGIN),
                     "client_median_change_vs_banked": {
                         name: float(totals["own"]["graph_client_median"][name]
                                     - BAR["banked"]["client_median"][name][block]) for name in CLIENTS},
                     "fourwide_auroc": measured["truth"]["graph"]["realmatch_fourwide"],
                     "fourwide_bar": BAR["auc"]["oriented_above"]}
        candidate["no_client_harmed"] = bool(
            all(value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_above_chance"] = bool(candidate["fourwide_auroc"] is not None
                                                  and candidate["fourwide_auroc"] >= BAR["auc"]["oriented_above"])
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_above_chance"])

        control = {"graph_minus_swapped": float(totals["own"]["graph"]
                                                - totals["own"]["graph_swapped"]),
                   "composed_minus_swapped": float(totals["own"]["composed"]
                                                   - totals["own"]["composed_swapped"]),
                   "margin": MARGIN}
        control["clears"] = bool(control["graph_minus_swapped"] >= MARGIN)

        composition = {"composed_pooled": totals["own"]["composed"],
                       "banked": BANKED, "candidate": totals["own"]["graph"],
                       "bar": max(BANKED, totals["own"]["graph"])+MARGIN,
                       "composed_fourwide_auroc": measured["truth"]["composed"]["realmatch_fourwide"]}
        composition["clears"] = bool(composition["composed_pooled"] >= composition["bar"])

        per_seed[str(block)] = {
            "gates": gates, "totals": totals, "signal": measured, "signal_board_median": median_auroc,
            "claims": {"the_graph_map_beats_the_banked_read": candidate,
                       "the_control_does_not_lift": control,
                       "composition_is_additive": composition},
            "fit": {arm: {"steps": heads[arm]["steps"]} for arm in heads},
            "graph": {"rows": SOURCE_STRIDE_ROWS, "neighbours": NEIGHBOURS,
                      "lambda_anchor": LAMBDA_ANCHOR, "lambda_graph": LAMBDA_GRAPH},
        }
        print(f"  seed {block}: base own {totals['own']['base']:.6f} truth {totals['own']['truth']:.6f} "
              f"graph {totals['own']['graph']:.6f} swapped {totals['own']['graph_swapped']:.6f} "
              f"composed {totals['own']['composed']:.6f} | fourwide aur graph "
              f"{candidate['fourwide_auroc']}", flush=True)

    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {"experiment": "EXP-189", "git": git_state(),
              "question": ("is the direction a held-out client needs recoverable, without labels, from the "
                           "geometry of its own unlabelled cells - a self-tuned graph on their features - and "
                           "does that beat the banked read?"),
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
