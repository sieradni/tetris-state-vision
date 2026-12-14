"""EXP-190: does the trunk's own objective carry the cross-client direction, or only its read?

The read-side statistic line is closed: a label-free moment alignment (EXP-188) and a label-free
graph manifold over each client's unlabelled cells (EXP-189) each reach the client's structure and
neither reaches the direction, while the frozen features separate that client at `0.955133` fitted on
its own rows (EXP-145). So the object is the trunk itself.

This card changes **one** thing in the trunk: an auxiliary consistency term in the encoder's own
training step, so that one board drawn in two clients' styles exposes the same `64` numbers per cell.
The pairing is free because the corpus is procedural - the same simulated state is rendered twice -
and no held-out client's render, feature or label enters training.

    loss = BCE(occupancy(Fa), truth) + BCE(occupancy(Fb), truth) + 1.0 * mean_cells(1 - cos(Fa, Fb))

`--phase train --arm candidate` pairs one state's two renders; `--phase train --arm control` runs the
identical loss, steps, pixels and cost on the **wrong** pairing (state `t` against state `t+1`), so a
mechanism that repairs the read lifts only the arm whose pairs are the same board.

`--phase read` is the unchanged read line of EXP-143 to EXP-189: `base` (the shipped head), `truth`
(the truth refit, banked `0.540030`), `mixed` (EXP-144's union refit), then the card's arms - `trunk`
(the candidate trunk's features), `trunk_control` (the control trunk's), `composed` (the shipped and
candidate features concatenated) and `composed_control`. Inference is one linear map and `logit > 0`.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, cell_read, granted_tensor, prepare_image, run_model
from tetris_vision.state import Lattice
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import json_ready
from exp139_surface_distillation import fit_logistic
from exp141_column_context import design

RULED = ("own", "truth")
ROWS, COLUMNS = 20, 10
CELLS = ROWS*COLUMNS
BOARDS = 40
BUDGET = 180
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
TRAIN_BLOCK = 800000
STEPS = 300
LEARNING_RATE = 3e-4
TRUNK_SEED = 20261214
CONSISTENCY = 1.0
MARGIN = 0.020
BANKED = 0.5400303927057506
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
TRUNKS = ("shipped", "candidate", "control")
ARMS = ("base", "truth", "mixed", "trunk", "trunk_control", "composed", "composed_control")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "mechanism": ("one auxiliary term in the shipped trunk's own training step: `300` AdamW steps at `lr = 3e-4` on "
                  "paired renders of one simulated state under two training clients, "
                  "`loss = BCE(head(Fa), truth) + BCE(head(Fb), truth) + 1.0 * mean_cells(1 - cos(Fa, Fb))`, model in "
                  "eval mode with the preprocessing inference uses, pairs from the training-only block `800000 + t`"),
    "control": ("`control` runs the identical loss, steps, pixels and cost with the wrong pairing: `Fa` from state `t` "
                "and `Fb` from state `t+1`, so the term is pushed toward a correspondence that does not exist"),
    "trunk_training": (f"`{STEPS}` steps, `lr = {LEARNING_RATE}`, `AdamW`, seed `{TRUNK_SEED}`, one fit an arm, fine-tuned "
                       f"from the shipped weights; the three read seeds vary only the fit-data draw"),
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
              "exp144_mixed_exact_blueprint": {0: 0.873993, 1: 0.875370, 2: 0.870006}},
    "banked": {"pooled": BANKED,
               "client_median": {"realmatch_fourtris": {0: 0.708277, 1: 0.702022, 2: 0.701795},
                                 "realmatch_fourwide": {0: 0.401248, 1: 0.40483, 2: 0.390751},
                                 "realmatch_blueprint": {0: 0.687293, 1: 0.692121, 2: 0.691608}}},
    "auc": {"chance": 0.5, "oriented_above": 0.520},
    "note": ("the bar is the banked read plus the programme's `0.020` floor; every other figure is a committed prior "
             "the admission gates reproduce per seed at the tolerance the card that published it used"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


class Capture:
    """The live occupancy-head input of one trunk, kept for the loss and for the read."""

    def __init__(self, model):
        self.model = model
        self.live = []
        self.handle = model.occupancy.register_forward_pre_hook(self._hook)

    def _hook(self, module, arguments):
        self.live.append(arguments[0] if torch.is_grad_enabled() else arguments[0].detach().cpu())

    def take(self):
        value = self.live[-1]
        self.live.clear()
        return value

    def close(self):
        self.handle.remove()


def trunk_at(parser, capture, image, lattice=None):
    """One forward: the visible cells, the `20x10` features and the read's logits, at one frame."""
    prepared = prepare_image(image, max_side=parser.max_side)
    output = run_model(parser.model, prepared,
                       None if lattice is None else granted_tensor(lattice, prepared))
    cells = cell_read(output, prepared)
    features = capture.take()
    cells["visible"] = cells["visible"].numpy()
    cells["logits"] = cells["logits"].numpy()
    if features.dim() == 3:
        features = features[0]
    board = features[:CELLS].reshape(ROWS, COLUMNS, -1).detach().cpu().numpy().astype(np.float64)
    return cells, board


def load_trunk(checkpoint, weights):
    parser = ImageParser.from_checkpoint(checkpoint)
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=False)
        parser.model.load_state_dict(state["state_dict"])
    parser.model.eval()
    return parser, Capture(parser.model)


def train_trunk(arguments):
    torch.manual_seed(TRUNK_SEED)
    np.random.seed(TRUNK_SEED)
    parser, capture = load_trunk(arguments.checkpoint, None)
    model = parser.model
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    training = [client for client in REAL_MATCH_CLIENTS_V4 if not client.held_out]
    losses, cosines, supervised = [], [], []
    started = time.perf_counter()
    for step in range(arguments.steps):
        left = training[step % len(training)]
        right = training[(step+1) % len(training)]
        world = simulate(TRAIN_BLOCK+step, ARCHETYPE_ORDER[step % len(ARCHETYPE_ORDER)],
                         queue_length=left.queue_count)
        drawn_left = render_case_v4(world, left, (TRAIN_BLOCK+step) ^ 0x5EED)
        paired = world if arguments.arm == "candidate" else simulate(
            TRAIN_BLOCK+step+1, ARCHETYPE_ORDER[(step+1) % len(ARCHETYPE_ORDER)], queue_length=right.queue_count)
        drawn_right = render_case_v4(paired, right, (TRAIN_BLOCK+step+1) ^ 0x5EED)
        truth = torch.tensor(truth_grid(drawn_left.state).reshape(-1), dtype=torch.float32)
        terms = []
        live_features = []
        for drawn in (drawn_left, drawn_right):
            prepared = prepare_image(drawn.image, max_side=parser.max_side)
            run_model(model, prepared, None)
            live = capture.live[-1]
            capture.live.clear()
            live = live[0] if live.dim() == 3 else live
            logits = model.occupancy(live).reshape(-1)[:CELLS]
            terms.append(F.binary_cross_entropy_with_logits(logits, truth))
            live_features.append(live[:CELLS])
        measured = float((1.0-F.cosine_similarity(live_features[0], live_features[1], dim=-1)).mean())
        consistency = CONSISTENCY*measured
        optimizer.zero_grad()
        loss = terms[0]+terms[1]+consistency
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        cosines.append(measured)
        supervised.append(0.5*(float(terms[0])+float(terms[1])))
    capture.close()
    state = {"state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
             "arm": arguments.arm, "steps": arguments.steps, "seed": TRUNK_SEED,
             "learning_rate": LEARNING_RATE, "consistency": CONSISTENCY,
             "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
             "disagreement_first": cosines[0] if cosines else None,
             "disagreement_last": cosines[-1] if cosines else None,
             "supervised_first": supervised[0] if supervised else None,
             "supervised_last": supervised[-1] if supervised else None,
             "seconds": round(time.perf_counter()-started, 3)}
    arguments.trunk_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, arguments.trunk_out)
    print(json.dumps({key: state[key] for key in ("arm", "steps", "loss_first", "loss_last",
                                                   "disagreement_first", "disagreement_last",
                                                   "supervised_first", "supervised_last", "seconds")}))
    return 0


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


def summarise(per_seed, seeds):
    names = ("the_trunk_beats_the_banked_read", "the_control_does_not_lift", "composition_is_additive")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_trunk_beats_the_banked_read"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "trunk-objective-adopts"
    elif aggregation["the_trunk_beats_the_banked_read"]["met"]:
        attribution = "trunk-lifts-but-not-over-its-control"
    else:
        attribution = "trunk-objective-fails"
    spread = {}
    for frame in RULED:
        for arm in ARMS:
            values = [per_seed[str(block)]["totals"][frame][arm] for block in seeds]
            spread[f"{frame}_{arm}_pooled"] = {"values": values, "spread": float(max(values)-min(values))}
    return aggregation, bool(void), verdicts, attribution, spread


def framed(parser, capture, image, granted):
    """The visible cells, the `20x10x64` features and the read's logits at one frame."""
    cells, board = trunk_at(parser, capture, image, granted)
    return {"features": design(board), "visible": cells["visible"], "logit": cells["logits"]}


def read_phase(arguments):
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
        merged = tuple(sorted(int(block) for block in per_seed))
        if population is not None:
            population = dict(population, seeds=list(merged))
        aggregation, void, verdicts, attribution, spread = summarise(per_seed, merged)
        report = {"experiment": "EXP-190", "git": git_state(), "question": parts[0]["question"],
                  "shipping_frame": BAR["ships_at"], "bar": BAR, "void": void, "verdicts": verdicts,
                  "attribution": attribution, "aggregation": aggregation, "spread": spread,
                  "seeds": per_seed, "seconds": round(elapsed, 3), "trunks": parts[0].get("trunks"),
                  "merged_from": [str(name) for name in arguments.parts.split(",") if name.strip()],
                  "population": population}
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(json_ready(report), indent=1)+"\n", encoding="utf-8",
                                    newline="\n")
        print(json.dumps({"void": void, "attribution": attribution, "verdicts": verdicts,
                          "aggregation": aggregation}, indent=1))
        return 0
    if arguments.candidate is None or arguments.control is None:
        raise SystemExit("--candidate and --control weights are required to read")

    trunks = {}
    for name, weights in (("shipped", None), ("candidate", arguments.candidate),
                          ("control", arguments.control)):
        parser, capture = load_trunk(arguments.checkpoint, weights)
        if not isinstance(parser.model.occupancy, torch.nn.Linear):
            raise SystemExit(f"the occupancy head is {type(parser.model.occupancy).__name__}, not the published "
                             "Linear(dimension, 1) this card refits")
        trunks[name] = (parser, capture)
    published = (trunks["shipped"][0].model.occupancy.weight.detach().clone(),
                 trunks["shipped"][0].model.occupancy.bias.detach().clone())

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
                entry["frames"][frame] = {"trunks": {name: framed(parser, capture, drawn.image, placement)
                                                     for name, (parser, capture) in trunks.items()},
                                          "truth": truth}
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
                truth = truth_grid(drawn.state).ravel()
                granted = granted_lattice(drawn.state)
                shipped_parser, shipped_capture = trunks["shipped"]
                entry = {"own": {}, "truth": {}, "truth_target": truth}
                for frame, placement in (("own", None), ("truth", granted)):
                    entry[frame]["shipped"] = framed(shipped_parser, shipped_capture, drawn.image, placement)
                    if frame == "own":
                        for name in ("candidate", "control"):
                            parser, capture = trunks[name]
                            entry[frame][name] = framed(parser, capture, drawn.image, None)
                rows.append(entry)
            print(f"  seed {block} fit corpus {client.name} (both placements)", flush=True)

        def stacked(rows, frame, trunk, visible_key="visible"):
            return np.concatenate([row[frame][trunk]["features"][row[frame][trunk][visible_key].ravel()]
                                   for row in rows])

        def stacked_truth(rows, frame, trunk):
            return np.concatenate([row["truth_target"][row[frame][trunk]["visible"].ravel()]
                                   for row in rows]).astype(np.float64)

        own = stacked(rows, "own", "shipped")
        exact = stacked(rows, "truth", "shipped")
        truth_own = stacked_truth(rows, "own", "shipped")
        truth_exact = stacked_truth(rows, "truth", "shipped")
        mean, deviation = own.mean(0), own.std(0)+1e-9
        union = np.concatenate([own, exact])
        union_truth = np.concatenate([truth_own, truth_exact])
        mixed_mean, mixed_deviation = union.mean(0), union.std(0)+1e-9

        candidate_own = stacked(rows, "own", "candidate")
        control_own = stacked(rows, "own", "control")
        spaces = {}
        weight, bias, steps = fit_logistic((own-mean)/deviation, truth_own)
        spaces["truth"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation, "steps": steps}
        weight, bias, steps = fit_logistic((union-mixed_mean)/mixed_deviation, union_truth)
        spaces["mixed"] = {"weight": weight, "bias": bias, "mean": mixed_mean,
                           "deviation": mixed_deviation, "steps": steps}
        for arm, design_matrix in (("trunk", candidate_own), ("trunk_control", control_own),
                                   ("composed", np.concatenate([own, candidate_own], axis=1)),
                                   ("composed_control", np.concatenate([own, control_own], axis=1))):
            arm_mean, arm_deviation = design_matrix.mean(0), design_matrix.std(0)+1e-9
            weight, bias, steps = fit_logistic((design_matrix-arm_mean)/arm_deviation, truth_own)
            spaces[arm] = {"weight": weight, "bias": bias, "mean": arm_mean,
                           "deviation": arm_deviation, "steps": steps}

        def arm_design(row, frame, arm):
            shipped = row[frame]["trunks"]["shipped"]["features"]
            if arm in ("truth", "mixed"):
                return shipped
            candidate = row[frame]["trunks"]["candidate"]["features"]
            control = row[frame]["trunks"]["control"]["features"]
            if arm == "trunk":
                return candidate
            if arm == "trunk_control":
                return control
            second = candidate if arm == "composed" else control
            return np.concatenate([shipped, second], axis=1)

        boards = []
        pooled = {frame: {arm: [] for arm in ARMS} for frame in RULED}
        scores = {frame: {arm: {name: [] for name in CLIENTS}
                          for arm in ("base", "mixed", "trunk", "trunk_control", "composed")}
                  for frame in RULED}
        for row in decision_rows:
            name = row["client"]
            record = {"client": name, "held_out": True, "arms": {}}
            for frame in RULED:
                truth = row["frames"][frame]["truth"]
                visible = row["frames"][frame]["trunks"]["shipped"]["visible"]
                predicted = (row["frames"][frame]["trunks"]["shipped"]["logit"] > 0) & visible
                record["arms"][frame] = {"f1_base": float(f1(truth, predicted))}
                pooled[frame]["base"].append((truth[visible], predicted[visible]))
                scores[frame]["base"][name].append((row["frames"][frame]["trunks"]["shipped"]["logit"][visible].ravel(),
                                                    truth[visible].ravel()))
                for arm in ("truth", "mixed", "trunk", "trunk_control", "composed", "composed_control"):
                    space = spaces[arm]
                    matrix = (arm_design(row["frames"], frame, arm)-space["mean"])/space["deviation"]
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

        candidate = {"pooled": totals["own"]["trunk"], "banked": BANKED, "bar": BANKED+MARGIN,
                     "pooled_beats_banked": bool(totals["own"]["trunk"] >= BANKED+MARGIN),
                     "client_median_change_vs_banked": {
                         name: float(totals["own"]["trunk_client_median"][name]
                                     - BAR["banked"]["client_median"][name][block]) for name in CLIENTS},
                     "fourwide_auroc": measured["truth"]["trunk"]["realmatch_fourwide"],
                     "fourwide_bar": BAR["auc"]["oriented_above"]}
        candidate["no_client_harmed"] = bool(
            all(value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_above_chance"] = bool(candidate["fourwide_auroc"] is not None
                                                  and candidate["fourwide_auroc"] >= BAR["auc"]["oriented_above"])
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_above_chance"])

        control = {"trunk_minus_control": float(totals["own"]["trunk"]-totals["own"]["trunk_control"]),
                   "composed_minus_control": float(totals["own"]["composed"]
                                                   -totals["own"]["composed_control"]),
                   "margin": MARGIN}
        control["clears"] = bool(control["trunk_minus_control"] >= MARGIN)

        composition = {"composed_pooled": totals["own"]["composed"], "banked": BANKED,
                       "candidate": totals["own"]["trunk"],
                       "bar": max(BANKED, totals["own"]["trunk"])+MARGIN,
                       "composed_fourwide_auroc": measured["truth"]["composed"]["realmatch_fourwide"]}
        composition["clears"] = bool(composition["composed_pooled"] >= composition["bar"]
                                     and composition["composed_fourwide_auroc"] is not None
                                     and composition["composed_fourwide_auroc"] >= BAR["auc"]["oriented_above"])

        per_seed[str(block)] = {
            "gates": gates, "totals": totals, "signal": measured,
            "claims": {"the_trunk_beats_the_banked_read": candidate,
                       "the_control_does_not_lift": control,
                       "composition_is_additive": composition},
            "fit": {arm: {"steps": spaces[arm]["steps"]} for arm in spaces},
        }
        print(f"  seed {block}: base own {totals['own']['base']:.6f} truth {totals['own']['truth']:.6f} "
              f"trunk {totals['own']['trunk']:.6f} control {totals['own']['trunk_control']:.6f} "
              f"composed {totals['own']['composed']:.6f} | fourwide aur trunk "
              f"{candidate['fourwide_auroc']}", flush=True)

    trunks_record = {}
    for name, weights in (("shipped", None), ("candidate", arguments.candidate),
                          ("control", arguments.control)):
        if weights is None:
            trunks_record[name] = {"weights": None, "sha256": None}
            continue
        state = torch.load(weights, map_location="cpu", weights_only=False)
        import hashlib
        digest = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
        trunks_record[name] = {"weights": str(weights), "sha256": digest,
                               "steps": state.get("steps"), "arm": state.get("arm"),
                               "disagreement_first": state.get("disagreement_first"),
                               "disagreement_last": state.get("disagreement_last"),
                               "supervised_last": state.get("supervised_last")}

    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {"experiment": "EXP-190", "git": git_state(),
              "question": ("does changing the trunk's own objective - one paired-render consistency term in the "
                           "encoder's training step - carry the cross-client direction that no read of the frozen "
                           "features could reach, and does it beat the banked read?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "spread": spread,
              "seeds": per_seed, "seconds": round(time.perf_counter()-started, 3), "trunks": trunks_record,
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phase", choices=("train", "read"), default="read")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--arm", choices=("candidate", "control"), default="candidate")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--trunk-out", type=Path, default=None)
    parser.add_argument("--candidate", type=Path, default=None)
    parser.add_argument("--control", type=Path, default=None)
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--parts", type=str, default=None)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp190-trunk-objective.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.phase == "train":
        if arguments.trunk_out is None:
            raise SystemExit("--trunk-out is required to train a trunk")
        return train_trunk(arguments)
    return read_phase(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
