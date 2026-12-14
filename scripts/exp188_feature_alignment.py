"""EXP-188: does a label-free moment alignment of a client's own features repair the read?

The record's largest measured deficit is cross-client, not in-domain: the same `64` frozen trunk
features carry a held-out client's occupancy at `0.955133` pooled when a linear map is fitted on that
client's own rows (EXP-145), while the map fitted on the three training clients is anti-ranked for
`realmatch_fourwide` (AUROC `0.186050`/`0.175564`/`0.173580`). Every repair the record holds acts on
the *output*: two-cluster self-labelling (EXP-146), a KL-anchored soft map (EXP-147), a choice rule
(EXP-148, EXP-149), a soft partition (EXP-150), entropy minimisation (EXP-152). None of them asks the
obvious question: **is the rotation of the cross-client map what carries the anti-ranking, and can a
label-free alignment of the client's own feature distribution repair it?**

This card measures a decomposition the record does not have. On the same frozen forward pass, the same
`540`-board fit corpus, the same `120` held-out boards, the same three seeds and the same two frames as
EXP-142 through EXP-153, the `mixed` head (fitted on both pixel placements, EXP-144) is applied to a
client's features after one of three declared, label-free transforms:

1. **`mean`** - first order only: shift every cell by the difference between the source cell mean and
   the client's own cell mean. Nothing else changes.
2. **`coral`** - first and second order: decorrelate the client's own cells with `C_T^-1/2` and
   recolour them with the source's `C_S^1/2`, then shift. This is the standard label-free
   second-order alignment; it is not in the record.
3. **`coral_swapped`** - the declared **control arm** (DIRECTION section 5, wrong-convention rule):
   each client is aligned with a *different* client's statistics, same pixels, same forward pass, same
   cost. A convention artefact lifts this arm too; a mechanism lifts only the arm aligned with the
   client's own distribution.

`mean` versus `coral` says which order of the shift carries the anti-ranking; `coral` versus
`coral_swapped` says whether the alignment is a mechanism or a lever that moves everything. No target
label, no held-out label, no projection, no exact-constraint term, no per-board term and no fit: the
transform is computed from the client's own unlabelled batch (transductive, stated as such, exactly as
EXP-146 and EXP-147 declare their own adaptation). Inference stays one linear map and plain
`logit > 0`.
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
ARMS = ("base", "truth", "mixed", "mean", "coral", "coral_swapped")
RIDGE = 1e-6
EIGEN_FLOOR = 1e-6
MARGIN = 0.020
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "alignments": {
        "mean": ("first order only: `z - mu_T + mu_S` in the fit corpus's standardised space, where "
                 "`mu_T` is the client's own unlabelled cell mean at that frame and `mu_S` the source "
                 "cell mean of the labelled fit rows"),
        "coral": ("first and second order: `(z - mu_T) C_T^-1/2 C_S^1/2 + mu_S`, symmetric square roots "
                  "from an eigendecomposition of each covariance with the ridge `1e-6` added to the "
                  "diagonal and every eigenvalue floored at `1e-6` times that covariance's own mean "
                  "eigenvalue"),
        "coral_swapped": ("the control arm: the same transform with a different client's `mu_T` and "
                          "`C_T`, rotating the three clients' target statistics in declaration order, "
                          "so the pixels, the forward pass, the head and the cost are identical"),
    },
    "source_statistics": ("`mu_S` and `C_S` are the mean and covariance of the labelled fit rows of that "
                          "seed in the `mixed` design's standardised space, the same rows and the same "
                          "space the `mixed` head is fitted in"),
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted "
                 "placement is a diagnostic no deployment can compute, so it is where the mechanism "
                 "(the anti-ranked direction) is measured and the shipped frame is where a gain would "
                 "count"),
    "seed_definition": ("fit-data draw: training boards at 600000+20000*s+client_index*1000+index, "
                        "index < 180, for s in {0,1,2}; the 120 held-out boards at "
                        "700000+client_index*1000+index are identical in every seed, and the fitter is "
                        "deterministic Newton from zero, so nothing else varies"),
    "aggregation": ("a claim is met only if all three seeds clear every component it names; the worst "
                    "seed decides and no statistic is averaged across seeds or frames"),
    "own": {"base_pooled": 0.4556379977009091, "base_board_median": 0.39801980198019804,
            "base_client_median": {"realmatch_fourtris": 0.44047619047619047,
                                   "realmatch_fourwide": 0.3496131042106321,
                                   "realmatch_blueprint": 0.5030120481927711}},
    "truth": {"base_pooled": 0.5224876680530032, "base_board_median": 0.577352},
    "prior": {"exp143_truth_own": {0: 0.5400303927057506, 1: 0.5343989453736508,
                                   2: 0.5322066326530612},
              "exp143_truth_truth": {0: 0.47029055056277813, 1: 0.4557660474526393,
                                     2: 0.45577617328519854},
              "exp144_mixed_own": {0: 0.5161182318066443, 1: 0.5114567468980337,
                                   2: 0.5163052137571388},
              "exp144_mixed_truth": {0: 0.5362502459639557, 1: 0.5466961290317365,
                                     2: 0.5382567568226883},
              "exp144_mixed_exact_fourwide": {0: 0.0, 1: 0.0, 2: 0.0},
              "exp144_mixed_exact_fourtris": {0: 0.896741, 1: 0.906297, 2: 0.897255},
              "exp144_mixed_exact_blueprint": {0: 0.873993, 1: 0.875370, 2: 0.870006},
              "exp145_fourwide_mixed_auroc": {0: 0.18605, 1: 0.175564, 2: 0.17358},
              "exp145_fourwide_own_row_bound": 0.9551330798479089},
    "auc": {"chance": 0.5, "oriented_above": 0.520},
    "note": ("every threshold is a committed prior figure plus the programme's `0.020` floor; the "
             "admission gates reproduce the shipped path, the truth refit, the `mixed` arm and the "
             "`mixed` arm's per-client medians at the tolerances the cards that published them used, "
             "so the alignment is the only change"),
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


def moments(features):
    mean = features.mean(0).astype(np.float64)
    centred = features.astype(np.float64)-mean
    covariance = (centred.T @ centred)/max(centred.shape[0]-1, 1)
    return mean, covariance+RIDGE*np.eye(covariance.shape[0])


def sqrt_power(matrix, power):
    """`matrix**power` from a symmetric eigendecomposition, with a declared eigenvalue floor."""
    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, EIGEN_FLOOR*float(np.maximum(values.mean(), 1e-12)))
    return (vectors*values**power) @ vectors.T


def align(features, target, source, order):
    """The declared label-free transform: `(z - mu_T) A + mu_S`, `A` from the requested order."""
    mu_target, covariance_target = target
    mu_source, covariance_source = source
    centred = features.astype(np.float64)-mu_target
    if order == "mean":
        return (centred+mu_source).astype(np.float32)
    transform = sqrt_power(covariance_target, -0.5) @ sqrt_power(covariance_source, 0.5)
    return (centred @ transform+mu_source).astype(np.float32)


def beats(entry, baseline, arm, prefix, margin):
    pooled_ok = entry[arm] >= baseline[f"{prefix}_pooled"]+margin
    board_ok = entry[f"{arm}_board_median"] >= baseline[f"{prefix}_board_median"]+margin
    clients_ok = all(entry[f"{arm}_client_median"][name] >= baseline[f"{prefix}_client_median"][name]+margin
                     for name in CLIENTS)
    return {"pooled": entry[arm], "pooled_clears": bool(pooled_ok),
            "board_median": entry[f"{arm}_board_median"], "board_median_clears": bool(board_ok),
            "client_medians": entry[f"{arm}_client_median"], "client_medians_clear": bool(clients_ok),
            "clears": bool(pooled_ok and board_ok and clients_ok)}


def card_rule_shipped(totals, margin):
    """Claim (2) exactly as the card wrote it: two bars plus `no client harmed` (V-398).

    The per-seed claim in the first version of this instrument applied `beats`, which asks every client's
    median to clear the shipped one by the margin. The card registered `no client's median falls more than
    the margin below the shipped path's own`, which is a different and weaker conjunction. The measurement
    stays where it was recorded; this is the registered rule applied to the same retained totals.
    """
    own, base = totals["own"], BAR["own"]
    change = {name: float(own[f"coral_client_median"][name]-base["base_client_median"][name])
              for name in CLIENTS}
    pooled = bool(own["coral"] >= base["base_pooled"]+margin)
    board = bool(own["coral_board_median"] >= base["base_board_median"]+margin)
    unharmed = bool(all(value >= -margin for value in change.values()))
    return {"pooled": own["coral"], "pooled_bar": base["base_pooled"]+margin,
            "pooled_clears": pooled, "board_median": own["coral_board_median"],
            "board_median_bar": base["base_board_median"]+margin, "board_median_clears": board,
            "client_median_change": change, "no_client_harmed": unharmed,
            "clears": bool(pooled and board and unharmed)}


def summarise(per_seed, seeds):
    """Every verdict from the per-seed blocks, so a part-merged report is the same arithmetic."""
    names = ("realignment_recovers_the_inverted_client", "realignment_lifts_the_shipped_read")
    card_rule = {str(block): card_rule_shipped(per_seed[str(block)]["totals"], MARGIN)
                 for block in seeds}
    aggregation = {names[0]: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][names[0]]["clears"])
                                            for block in seeds}}}
    aggregation[names[1]] = {"per_seed": {str(block): card_rule[str(block)]["clears"]
                                           for block in seeds}}
    aggregation["realignment_lifts_the_shipped_read"]["coded_stricter"] = {
        str(block): bool(per_seed[str(block)]["claims"][names[1]]["clears"]) for block in seeds}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    control = {"per_seed": {str(block): bool(per_seed[str(block)]["claims"]
                                             ["realignment_lifts_the_shipped_read"]["control_clears"])
                            for block in seeds}}
    control["met"] = bool(all(control["per_seed"].values()))
    control["coral_minus_swapped"] = {str(block): float(
        per_seed[str(block)]["totals"]["own"]["coral"]
        - per_seed[str(block)]["totals"]["own"]["coral_swapped"]) for block in seeds}
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}
    verdicts["the_control_does_not_lift"] = ("void" if void else
                                             ("met" if control["met"] else "refused"))
    # The card's own three branches, in the card's order (V-398): a locally invented label set is a
    # verdict that the registration never named.
    if void:
        attribution = "void"
    elif (aggregation["realignment_recovers_the_inverted_client"]["met"]
          and aggregation["realignment_lifts_the_shipped_read"]["met"] and control["met"]):
        attribution = "alignment-generalizes"
    elif (aggregation["realignment_recovers_the_inverted_client"]["met"]
          and not aggregation["realignment_lifts_the_shipped_read"]["met"]):
        attribution = "orientation-only"
    else:
        attribution = "alignment-fails"
    spread = {}
    for frame in RULED:
        for arm in ARMS:
            values = [per_seed[str(block)]["totals"][frame][arm] for block in seeds]
            spread[f"{frame}_{arm}_pooled"] = {"values": values,
                                               "spread": float(max(values)-min(values))}
    return aggregation, control, card_rule, bool(void), verdicts, attribution, spread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp188-feature-alignment.json")
    parser.add_argument("--parts", type=str, default=None,
                        help="comma list of per-seed part reports to merge instead of running")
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
        aggregation, control, card_rule, void, verdicts, attribution, spread = summarise(
            per_seed, merged_seeds)
        report = {"experiment": "EXP-188", "git": git_state(), "question": parts[0]["question"],
                  "shipping_frame": BAR["ships_at"], "bar": BAR, "void": void,
                  "verdicts": verdicts, "attribution": attribution, "aggregation": aggregation,
                  "control": control, "claims_by_the_card_rule": card_rule, "spread": spread,
                  "seeds": per_seed,
                  "seconds": round(elapsed, 3), "merged_from": [str(name) for name in
                                                                arguments.parts.split(",") if name.strip()],
                  "population": population}
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(json_ready(report), indent=1)+"\n", encoding="utf-8",
                                    newline="\n")
        print(json.dumps({"void": void, "attribution": attribution, "verdicts": verdicts,
                          "aggregation": aggregation, "control": control,
                          "claims_by_the_card_rule": card_rule}, indent=1))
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
        source = moments(standardised_union)

        targets = {}
        for frame in RULED:
            targets[frame] = {}
            for name in CLIENTS:
                features = np.concatenate(
                    [((row["frames"][frame]["features"]-mixed_mean)/mixed_deviation)
                     [row["frames"][frame]["visible"].ravel()]
                     for row in decision_rows if row["client"] == name])
                targets[frame][name] = moments(features)
        order = list(CLIENTS)

        boards = []
        pooled = {frame: {arm: [] for arm in ARMS} for frame in RULED}
        pooled_client = {frame: {arm: {name: [] for name in CLIENTS} for arm in ARMS}
                         for frame in RULED}
        scores = {frame: {arm: {name: [] for name in CLIENTS} for arm in ("base", "mixed", "mean",
                                                                         "coral")}
                  for frame in RULED}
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
                swapped = targets[frame][order[(order.index(name)+1) % len(order)]]
                for arm, target in (("mean", targets[frame][name]), ("coral", targets[frame][name]),
                                    ("coral_swapped", swapped)):
                    aligned = align(standardised, target, source, arm)
                    head = heads["mixed"]
                    logits = (aligned @ head["weight"]+head["bias"]).reshape(truth.shape)
                    chosen = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, chosen))
                    pooled[frame][arm].append((truth[visible], chosen[visible]))
                    pooled_client[frame][arm][name].append((truth[visible], chosen[visible]))
                    if arm in ("mean", "coral"):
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

        measured = {frame: {arm: {} for arm in ("base", "mixed", "mean", "coral")} for frame in RULED}
        for frame in RULED:
            for arm in measured[frame]:
                for name in CLIENTS:
                    pairs = scores[frame][arm][name]
                    if not pairs:
                        measured[frame][arm][name] = None
                        continue
                    measured[frame][arm][name] = auroc(np.concatenate([s for s, _ in pairs]),
                                                       np.concatenate([t for _, t in pairs]))

        gates = {
            "base_reproduced": bool(abs(totals["own"]["base"]-BAR["own"]["base_pooled"]) <= 1e-12),
            "base_truth_reproduced": bool(abs(totals["truth"]["base"]-BAR["truth"]["base_pooled"])
                                          <= 1e-12),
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

        reoriented = {arm: {"fourwide_exact_auroc": measured["truth"][arm]["realmatch_fourwide"],
                            "unadapted_auroc": BAR["prior"]["exp145_fourwide_mixed_auroc"][block],
                            "bar": BAR["auc"]["oriented_above"]}
                      for arm in ("mean", "coral")}
        for arm in reoriented:
            reoriented[arm]["clears"] = bool(reoriented[arm]["fourwide_exact_auroc"] is not None
                                             and reoriented[arm]["fourwide_exact_auroc"]
                                             >= BAR["auc"]["oriented_above"])

        shipped = beats(totals["own"], BAR["own"], "coral", "base", MARGIN)
        shipped["mean_arm"] = beats(totals["own"], BAR["own"], "mean", "base", MARGIN)
        shipped["swapped_arm"] = beats(totals["own"], BAR["own"], "coral_swapped", "base", MARGIN)
        shipped["coral_minus_swapped"] = float(totals["own"]["coral"]
                                               - totals["own"]["coral_swapped"])
        shipped["control_margin"] = MARGIN
        shipped["control_clears"] = bool(shipped["coral_minus_swapped"] >= MARGIN)
        harmed = {name: float(totals["own"]["coral_client_median"][name]
                              - totals["own"]["base_client_median"][name]) for name in CLIENTS}
        shipped["client_median_change"] = harmed
        shipped["no_client_harmed"] = bool(all(value >= -MARGIN for value in harmed.values()))
        shipped["clears"] = bool(shipped["clears"] and shipped["no_client_harmed"])

        per_seed[str(block)] = {
            "gates": gates, "totals": totals, "signal": measured,
            "claims": {"realignment_recovers_the_inverted_client": reoriented["coral"],
                       "first_order_is_measured": reoriented["mean"],
                       "realignment_lifts_the_shipped_read": shipped},
            "fit": {arm: {"steps": heads[arm]["steps"]} for arm in heads},
            "target_cells": {frame: {name: int(200*arguments.boards) for name in CLIENTS}
                             for frame in RULED},
        }
        print(f"  seed {block}: base own {totals['own']['base']:.6f} coral own "
              f"{totals['own']['coral']:.6f} mean own {totals['own']['mean']:.6f} swapped own "
              f"{totals['own']['coral_swapped']:.6f} | fourwide aur truth mixed "
              f"{measured['truth']['mixed']['realmatch_fourwide']:.4f} coral "
              f"{measured['truth']['coral']['realmatch_fourwide']:.4f} mean "
              f"{measured['truth']['mean']['realmatch_fourwide']:.4f}", flush=True)

    aggregation, control, card_rule, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {"experiment": "EXP-188", "git": git_state(),
              "question": ("is the cross-client anti-ranking of the occupancy read a shift of the "
                           "client's feature distribution that a label-free moment alignment can "
                           "repair?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "control": control,
              "claims_by_the_card_rule": card_rule,
              "spread": spread, "seeds": per_seed, "seconds": round(time.perf_counter()-started, 3),
              "population": {"fit_clients": [client.name for client in training],
                             "fit_boards_per_client": arguments.budget,
                             "held_out_boards": len(decision_rows),
                             "seeds": list(seeds)}}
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
                      "aggregation": aggregation, "control": control,
                      "claims_by_the_card_rule": card_rule}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
