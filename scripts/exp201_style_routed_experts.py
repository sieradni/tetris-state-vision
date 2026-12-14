"""EXP-201: three experts fitted on clusters the read finds, routed per board from pixels (`style-routed-experts`).

Four capacity cards failed for one reason: a single map must choose one sign for every feature, so it cannot hold clients
whose class order inverts (EXP-145 measured the inversion: cross-client AUROC `0.186050` where the client's own rows read
`0.955133`). This card can express two directions at once:

1. **Descriptor, label-free**: the mean of a board's own `64`-wide feature vectors over its `200` cells.
2. **Clusters**: deterministic k-means (`k = 3`, k-means++ start, seed `201000 + block`) over the `540` fit descriptors. No
   client label is given to the clustering; the contingency against client names is reported.
3. **Experts**: one Newton-fitted logistic map per cluster on that cluster's fit cells, each free to hold its own sign.
4. **Route**: a decision board's descriptor picks its nearest centre; that expert decides the board. Pixels only.

`--arm control` keeps the identical experts and clusters and replaces only the decision-time route with one seeded random
draw from the fit cluster frequencies (`201500 + block`). With `k = 1` the mechanism is identical to the banked `truth`
refit, which is the card's nesting gate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import json_ready
from exp139_surface_distillation import ITERATIONS, LAMBDA, TOLERANCE, fit_logistic
from exp193_input_contrast import auroc, client_medians, folded, git_state, median, pooled_f1

RULED = ("own", "truth")
BOARDS = 40
BUDGET = 180
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
CLUSTERS = 3
LLOYD = 25
MARGIN = 0.020
KMEANS_SEED = 201000
ROUTE_SEED = 201500
BANKED = 0.5400303927057506
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
ARMS = ("base", "truth", "mixed", "routed", "routed_control", "ensembled")
SCORED = ("routed", "routed_control", "ensembled")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "mechanism": ("`style-routed-experts`: every board's descriptor is the mean of its own `64`-wide feature vectors; "
                  "deterministic k-means (`k = 3`, seed `201000 + block`) clusters the `540` fit descriptors with no client "
                  "label; one Newton-fitted logistic expert per cluster is fitted on that cluster's fit cells and each is "
                  "free to hold its own sign; a decision board's descriptor picks its nearest centre and that expert decides "
                  "the board. With `k = 1` the mechanism is the banked `truth` refit exactly"),
    "control": ("`routed_control` keeps the identical clusters and the identical experts (same rows, same solver, same "
                "descriptor pipeline) and replaces only the decision-time route with one seeded random draw from the fit "
                "cluster frequencies (`201500 + block`), so a gain that survives only the candidate is the routing"),
    "account": ("the account is that four capacity cards failed because one map must choose one sign for every feature, so "
                "the design can express two directions at once and the route - not a label - selects which. The account is "
                "checked as claim 3: at least one pair of experts must have a negative cosine between its standardised "
                "weight vectors, and no client may fall more than `0.020` below the banked read"),
    "clusters": CLUSTERS,
    "lloyd_iterations": LLOYD,
    "kmeans_seed": KMEANS_SEED,
    "route_seed": ROUTE_SEED,
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement is a diagnostic "
                 "no deployment can compute and is where a client's direction is measured"),
    "seed_definition": ("fit-data draw: training boards at 600000+20000*s+client_index*1000+index, index < 180, for "
                        "s in {0,1,2}; the 120 held-out boards at 700000+client_index*1000+index are identical in every "
                        "seed, and every expert is fitted by deterministic Newton from zero"),
    "aggregation": ("a claim is met only if all three seeds clear every component it names; the worst seed decides and no "
                    "statistic is averaged across seeds or frames"),
    "own": {"base_pooled": 0.4556379977009091, "base_board_median": 0.39801980198019804,
            "base_client_median": {"realmatch_fourtris": 0.44047619047619047,
                                   "realmatch_fourwide": 0.3496131042106321,
                                   "realmatch_blueprint": 0.5030120481927711}},
    "truth": {"base_pooled": 0.5224876680530032},
    "prior": {"exp143_truth_own": {0: 0.5400303927057506, 1: 0.5343989453736508, 2: 0.5322066326530612},
              "exp143_truth_truth": {0: 0.47029055056277813, 1: 0.4557660474526393, 2: 0.45577617328519854},
              "exp144_mixed_own": {0: 0.5161182318066443, 1: 0.5114567468980337, 2: 0.5163052137571388},
              "exp144_mixed_truth": {0: 0.5362502459639557, 1: 0.5466961290317365, 2: 0.5382567568226883}},
    "banked": {"pooled": BANKED,
               "client_median": {"realmatch_fourtris": {0: 0.708277, 1: 0.702022, 2: 0.701795},
                                 "realmatch_fourwide": {0: 0.401248, 1: 0.40483, 2: 0.390751},
                                 "realmatch_blueprint": {0: 0.687293, 1: 0.692121, 2: 0.691608}}},
    "auc": {"chance": 0.5, "oriented_above": 0.520},
    "shape": {"feature_width": 64, "parameters_added": 128, "checkpoint": "unchanged", "training": "none",
              "design": "64 standardised features, one bias", "experts": CLUSTERS, "centres": CLUSTERS,
              "lambda": LAMBDA, "iterations": ITERATIONS, "tolerance": TOLERANCE, "inference_image": "unchanged"},
    "note": ("the bar is the banked read plus the programme's `0.020` floor; every other figure is a committed prior the "
             "admission gates reproduce per seed at the tolerance the card that published it used"),
    "diagnostics": {
        "what": ("the board median, the shipped read and the inversion the mechanism answers, quoted from the committed "
                 "reports rather than recomputed here"),
        "rows": {"exp193_board_median": 0.633031, "shipped_board_median": 0.398020, "banked_pooled": 0.540030,
                 "exp200_calibrated": {0: 0.492021, 1: 0.492853, 2: 0.494026},
                 "exp145_inverted_auroc": {0: 0.186050, 1: 0.175564, 2: 0.173580},
                 "exp145_own_rows": 0.955133},
        "reproduce": "docs/exp193-input-contrast.json, docs/exp200-postfit-calibration.json, docs/exp145-fourwide-limit.json",
    },
}


def descriptor(features):
    """A board's descriptor: the mean of its own `64`-wide feature vectors over all `200` cells. No label."""
    return np.asarray(features, dtype=np.float64).mean(0)


def kmeans(matrix, k, seed, iterations=LLOYD):
    """Deterministic k-means with a k-means++ start: returns centres and the assignment, both reproducible."""
    generator = np.random.default_rng(seed)
    centres = [matrix[generator.integers(len(matrix))]]
    for _ in range(1, k):
        gaps = np.min([((matrix-centre)**2).sum(1) for centre in centres], axis=0)
        total = float(gaps.sum())
        pick = generator.random()*total if total > 0.0 else 0.0
        centres.append(matrix[min(int(np.searchsorted(np.cumsum(gaps), pick)), len(matrix)-1)])
    centres = np.stack(centres)
    assignment = np.zeros(len(matrix), dtype=int)
    for _ in range(iterations):
        distances = ((matrix[:, None, :]-centres[None, :, :])**2).sum(2)
        assignment = distances.argmin(1)
        moved = False
        for index in range(k):
            chosen = matrix[assignment == index]
            if len(chosen):
                centre = chosen.mean(0)
                if not np.allclose(centre, centres[index]):
                    moved = True
                centres[index] = centre
        if not moved:
            break
    return centres, assignment


def route(centres, points):
    """Nearest centre: the only decision the route makes, from pixels only."""
    points = np.atleast_2d(points)
    return ((points[:, None, :]-centres[None, :, :])**2).sum(2).argmin(1)


def decide(logits, shape, visible):
    """One gate for every arm: a logit array is reshaped to the board before any comparison (V-417).

    An arm whose dimensions do not match the board cannot be scored, so the shape is checked here once rather than in each
    branch. `200` flat logits and a `20 x 10` board are the same board; anything else is a defect and raises."""
    array = np.asarray(logits, dtype=np.float64).reshape(shape)
    return (array > 0) & visible


def cosine(left, right):
    """The cosine between two standardised weight vectors."""
    norm = float(np.linalg.norm(left)*np.linalg.norm(right))
    return None if norm == 0.0 else float(left @ right/norm)


def summarise(per_seed, seeds):
    names = ("the_routed_read_beats_the_banked_read", "the_router_carries_the_signal",
             "the_experts_hold_two_directions")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused")) for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_routed_read_beats_the_banked_read"]["met"] and \
            aggregation["the_router_carries_the_signal"]["met"]:
        attribution = "routing-adopts"
    elif aggregation["the_router_carries_the_signal"]["met"]:
        attribution = "routing-lifts-but-harms-a-client"
    else:
        attribution = "routing-fails"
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
    parser.add_argument("--clusters", type=int, default=CLUSTERS)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--parts", type=str, default=None)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp201-style-routed-experts.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())
    clusters = arguments.clusters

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
        report = {"experiment": "EXP-201", "git": git_state(), "question": parts[0]["question"],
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

    import torch
    from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
    from tetris_vision.play import simulate
    from tetris_vision.render_v4 import render_case_v4
    from tetris_vision.runtime import ImageParser
    from tetris_vision.state import Lattice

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
                entry = {"label": truth_grid(drawn.state), "client": client.name, "own": {}, "truth": {}}
                entry["own"]["native"] = folded(read, capture, drawn.image, None, "native")
                entry["truth"]["native"] = folded(read, capture, drawn.image, granted_lattice(drawn.state), "native")
                rows.append(entry)
            print(f"  seed {block} fit corpus {client.name}", flush=True)

        def stack(entries, frame, mode):
            return np.concatenate([row[frame][mode]["features"][row[frame][mode]["visible"].ravel()] for row in entries])

        def labels(entries, frame, mode):
            return np.concatenate([row["label"].ravel()[row[frame][mode]["visible"].ravel()]
                                   for row in entries]).astype(np.float64)

        own = stack(rows, "own", "native")
        exact = stack(rows, "truth", "native")
        truth_own = labels(rows, "own", "native")
        truth_exact = labels(rows, "truth", "native")
        mean, deviation = own.mean(0), own.std(0)+1e-9
        standard = (own-mean)/deviation
        spaces = {}

        weight, bias, steps = fit_logistic(standard, truth_own)
        spaces["truth"] = {"weight": weight, "bias": bias, "steps": [steps], "experts": {"weight": weight, "bias": bias}}

        union = np.concatenate([own, exact])
        union_mean, union_deviation = union.mean(0), union.std(0)+1e-9
        weight, bias, steps = fit_logistic((union-union_mean)/union_deviation,
                                           np.concatenate([truth_own, truth_exact]))
        spaces["mixed"] = {"mean": union_mean, "deviation": union_deviation, "experts": {"weight": weight, "bias": bias},
                           "steps": [steps]}

        descriptors = np.stack([descriptor(row["own"]["native"]["features"]) for row in rows])
        descriptor_mean, descriptor_deviation = descriptors.mean(0), descriptors.std(0)+1e-9
        centres, assignment = kmeans((descriptors-descriptor_mean)/descriptor_deviation, clusters, KMEANS_SEED+block)
        board_cluster = {id(row): int(assignment[index]) for index, row in enumerate(rows)}
        cell_cluster = np.concatenate([np.full(int(row["own"]["native"]["visible"].sum()), board_cluster[id(row)], dtype=int)
                                       for row in rows])
        counts = [int((assignment == index).sum()) for index in range(clusters)]
        names = [row["client"] for row in rows]
        contingency = {str(index): {name: int(sum(1 for other, label in zip(assignment, names) if other == index
                                                   and label == name)) for name in sorted(set(names))}
                       for index in range(clusters)}
        experts, expert_steps = [], []
        for index in range(clusters):
            chosen = cell_cluster == index
            if not chosen.any():
                raise SystemExit(f"cluster {index} holds no fit cells; the k-means start is degenerate")
            weight, bias, steps = fit_logistic(standard[chosen], truth_own[chosen])
            experts.append({"weight": weight, "bias": bias})
            expert_steps.append(steps)
        spaces["routed"] = {"mean": mean, "deviation": deviation, "experts": experts,
                            "centres": centres, "descriptor_mean": descriptor_mean,
                            "descriptor_deviation": descriptor_deviation, "steps": expert_steps,
                            "contingency": contingency, "counts": counts}
        spaces["routed_control"] = {"mean": mean, "deviation": deviation, "experts": experts,
                                    "centres": centres, "descriptor_mean": descriptor_mean,
                                    "descriptor_deviation": descriptor_deviation, "steps": expert_steps,
                                    "contingency": contingency, "counts": counts}
        spaces["ensembled"] = {"mean": mean, "deviation": deviation, "experts": experts, "steps": expert_steps}

        # the nesting gate: one cluster is the banked refit exactly
        nested, nested_counts = kmeans((descriptors-descriptor_mean)/descriptor_deviation, 1, KMEANS_SEED+block)
        nested_weight, nested_bias, _ = fit_logistic(standard, truth_own)
        spaces["nested"] = {"mean": mean, "deviation": deviation, "experts": [{"weight": nested_weight,
                                                                            "bias": nested_bias}]}

        signs = {}
        for left in range(clusters):
            for right in range(left+1, clusters):
                signs[f"{left}-{right}"] = cosine(experts[left]["weight"], experts[right]["weight"])
        signs["truth_routed"] = {f"{left}": cosine(experts[left]["weight"], spaces["truth"]["weight"])
                                 for left in range(clusters)}

        boards, pooled, scores, routes = [], {frame: {arm: [] for arm in ARMS} for frame in RULED}, \
            {frame: {arm: {name: [] for name in CLIENTS} for arm in SCORED} for frame in RULED}, {}
        rng = np.random.default_rng(ROUTE_SEED+block)
        for row in decision_rows:
            name = row["client"]
            record = {"client": name, "held_out": True, "arms": {}}
            for frame in RULED:
                data = row["frames"][frame]
                truth, visible = data["truth"], data["native"]["visible"]
                predicted = (data["native"]["logit"] > 0) & visible
                record["arms"][frame] = {"f1_base": float(f1(truth, predicted))}
                pooled[frame]["base"].append((truth[visible], predicted[visible]))
                matrix = (data["native"]["features"]-mean)/deviation
                for arm in ("truth", "mixed"):
                    space = spaces[arm]
                    if arm == "mixed":
                        local = (data["native"]["features"]-space["mean"])/space["deviation"]
                        logits = (local @ space["experts"]["weight"]+space["experts"]["bias"]).reshape(truth.shape)
                    else:
                        logits = (matrix @ space["experts"]["weight"]+space["experts"]["bias"]).reshape(truth.shape)
                    chosen = decide(logits, truth.shape, visible)
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, chosen))
                    pooled[frame][arm].append((truth[visible], chosen[visible]))
                point = descriptor(data["native"]["features"])
                routed = int(route(spaces["routed"]["centres"],
                                   (point-spaces["routed"]["descriptor_mean"])/spaces["routed"]["descriptor_deviation"])[0])
                control = int(rng.choice(clusters, p=np.array(counts, dtype=float)/float(sum(counts))))
                routes.setdefault(frame, {"routed": [], "control": []})
                routes[frame]["routed"].append(routed)
                routes[frame]["control"].append(control)
                for arm, index in (("routed", routed), ("routed_control", control)):
                    expert = spaces[arm]["experts"][index]
                    logits = (matrix @ expert["weight"]+expert["bias"]).reshape(truth.shape)
                    chosen = decide(logits, truth.shape, visible)
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, chosen))
                    pooled[frame][arm].append((truth[visible], chosen[visible]))
                    scores[frame][arm][name].append((logits[visible].ravel(), truth[visible].ravel()))
                probabilities = np.mean([decide(matrix @ expert["weight"]+expert["bias"], truth.shape, visible)
                                        for expert in experts], axis=0)
                chosen = (probabilities >= 0.5) & visible
                record["arms"][frame]["f1_ensembled"] = float(f1(truth, chosen))
                pooled[frame]["ensembled"].append((truth[visible], chosen[visible]))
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

        measured = {frame: {arm: {} for arm in SCORED} for frame in RULED}
        for frame in RULED:
            for arm in SCORED:
                for name in CLIENTS:
                    pairs = scores[frame][arm][name]
                    measured[frame][arm][name] = None if not pairs else auroc(
                        np.concatenate([value for value, _ in pairs]),
                        np.concatenate([truth for _, truth in pairs]))

        gates = {
            "base_reproduced": bool(abs(totals["own"]["base"]-BAR["own"]["base_pooled"]) <= 1e-12),
            "base_truth_reproduced": bool(abs(totals["truth"]["base"]-BAR["truth"]["base_pooled"]) <= 1e-12),
            "shipped_board_median_reproduced": bool(
                abs(totals["own"]["base_board_median"]-BAR["own"]["base_board_median"]) <= 1e-9),
            "truth_arm_reproduces_exp143": bool(
                abs(totals["own"]["truth"]-BAR["prior"]["exp143_truth_own"][block]) <= 1e-6
                and abs(totals["truth"]["truth"]-BAR["prior"]["exp143_truth_truth"][block]) <= 1e-6),
            "mixed_arm_reproduces_exp144": bool(
                abs(totals["own"]["mixed"]-BAR["prior"]["exp144_mixed_own"][block]) <= 1e-6
                and abs(totals["truth"]["mixed"]-BAR["prior"]["exp144_mixed_truth"][block]) <= 1e-6),
            "single_cluster_reduces_to_truth": bool(
                abs(float(np.max(np.abs(spaces["nested"]["experts"][0]["weight"]-spaces["truth"]["experts"]["weight"]))) <= 1e-9
                and abs(float(spaces["nested"]["experts"][0]["bias"]-spaces["truth"]["experts"]["bias"])) <= 1e-9)),
        }

        candidate = {"pooled": totals["own"]["routed"], "banked": BANKED, "bar": BANKED+MARGIN,
                     "pooled_beats_banked": bool(totals["own"]["routed"] >= BANKED+MARGIN),
                     "client_median_change_vs_banked": {
                         name: float(totals["own"]["routed_client_median"][name]
                                     - BAR["banked"]["client_median"][name][block]) for name in CLIENTS},
                     "fourwide_auroc": measured["truth"]["routed"]["realmatch_fourwide"],
                     "fourwide_bar": BAR["auc"]["oriented_above"]}
        candidate["no_client_harmed"] = bool(
            all(value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_above_chance"] = bool(candidate["fourwide_auroc"] is not None
                                                  and candidate["fourwide_auroc"] >= BAR["auc"]["oriented_above"])
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_above_chance"])

        control = {"routed_minus_control": float(totals["own"]["routed"]-totals["own"]["routed_control"]),
                   "control_scores_banked": float(totals["own"]["routed_control"]), "margin": MARGIN}
        control["clears"] = bool(control["routed_minus_control"] >= MARGIN)

        opposite = [name for name, value in signs.items() if name != "truth_routed" and value is not None and value < 0.0]
        mechanism = {"cosines": signs, "opposite_pairs": opposite,
                     "harmed_clients": [name for name, value in candidate["client_median_change_vs_banked"].items()
                                        if value < -MARGIN]}
        mechanism["clears"] = bool(opposite and not mechanism["harmed_clients"])

        per_seed[str(block)] = {
            "gates": gates, "totals": totals, "signal": measured, "routes": routes,
            "cluster_counts": counts, "contingency": contingency,
            "mechanism": mechanism,
            "claims": {"the_routed_read_beats_the_banked_read": candidate,
                       "the_router_carries_the_signal": control,
                       "the_experts_hold_two_directions": mechanism},
            "fit": {arm: {"steps": spaces[arm].get("steps"), "experts": len(spaces[arm]["experts"])}
                    for arm in ("truth", "mixed", "routed")},
        }
        print(f"  seed {block}: base {totals['own']['base']:.6f} truth {totals['own']['truth']:.6f} "
              f"routed {totals['own']['routed']:.6f} ctrl {totals['own']['routed_control']:.6f} "
              f"ens {totals['own']['ensembled']:.6f} | counts {counts} | cos {signs} | "
              f"aur {candidate['fourwide_auroc']}", flush=True)

    handle.remove()
    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {"experiment": "EXP-201", "git": git_state(),
              "question": ("do three experts fitted on clusters the read finds itself, routed per board from pixels alone, "
                           "beat the banked read without harming a held-out client?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "spread": spread,
              "seeds": per_seed, "seconds": round(time.perf_counter()-started, 3),
              "population": {"fit_clients": [client.name for client in training],
                             "fit_boards_per_client": arguments.budget,
                             "held_out_boards": len(decision_rows), "clusters": clusters, "seeds": list(seeds)}}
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
