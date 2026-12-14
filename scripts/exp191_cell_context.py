"""EXP-191: is a cell's field of view the term that carries the cross-client direction?

The read-side statistics are closed (EXP-188, EXP-189) and so is the trunk's loss and supervision mix (EXP-190), which
measured that the same board's per-cell features already agree across clients at cosine `0.9959`. Both lines held every
cell's field of view fixed, so this card changes exactly that: one added module between the frozen trunk and the read.

    y(r, c) = GELU(W [x(r,c), mean_{|d|=1} x, mean_{|d|=2} x] + b),   W: 192x64, b: 64

The encoder, its weights, the head shape and the checkpoint layout do not change. `W` and `b` are fitted per seed on that
seed's fit boards against the corpus truth (`200` AdamW steps, `lr = 1e-3`, minibatches of `4,096` visible cell rows), and
the read that follows is the unchanged one: standardise, one linear map, `logit > 0`.

`--arm control` runs the identical stage, inputs, steps and parameter count and gathers its neighbours from the
**column-major** layout of the same board - real context, dense, expensive, and from the wrong spatial structure.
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
STEPS = 200
LEARNING_RATE = 1e-3
BATCH = 4096
STAGE_SEED = 20261214
MARGIN = 0.020
BANKED = 0.5400303927057506
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
ARMS = ("base", "truth", "mixed", "context", "context_control", "composed", "composed_control")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "mechanism": ("one added block between the frozen trunk and the read: `y(r,c) = GELU(W [x(r,c), mean_{|d|=1} x, "
                  "mean_{|d|=2} x] + b)` with `W` `192x64` and `b` `64`, fitted per seed on that seed's fit boards against "
                  "the corpus truth, `200` AdamW steps at `lr = 1e-3` on minibatches of `4,096` visible cell rows; the "
                  "encoder is frozen and the read after it is unchanged"),
    "control": ("`context_control` runs the identical block, inputs, steps and parameter count and gathers its neighbours "
                "from the column-major layout of the same board, so the context is real and dense and the spatial "
                "structure is wrong"),
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement is a "
                 "diagnostic no deployment can compute and is where a client's direction is measured"),
    "seed_definition": ("fit-data draw: training boards at 600000+20000*s+client_index*1000+index, index < 180, for "
                        "s in {0,1,2}; the 120 held-out boards at 700000+client_index*1000+index are identical in every "
                        "seed, and both fitters are deterministic given the seed"),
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
    "shape": {"parameters_added": 192*64+64, "feature_width": 64, "checkpoint": "unchanged",
              "steps": STEPS, "learning_rate": LEARNING_RATE, "batch": BATCH},
    "note": ("the bar is the banked read plus the programme's `0.020` floor; every other figure is a committed prior the "
             "admission gates reproduce per seed at the tolerance the card that published it used"),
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


def layout_index(mode, device):
    """The cell order the neighbourhood means are gathered in - the board's, or column-major."""
    grid = np.arange(CELLS).reshape(ROWS, COLUMNS)
    order = grid.ravel() if mode == "own" else grid.T.ravel()
    return torch.tensor(order, dtype=torch.long, device=device)


def neighbourhood(grid, mode, device):
    """`[x, mean of the 4 one-cell neighbours, mean of the 8 two-cell neighbours]` for every cell."""
    order = layout_index(mode, device)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(CELLS, device=device)
    flat = grid.reshape(CELLS, -1)[order]
    shaped = flat.reshape(ROWS, COLUMNS, -1)

    def shifted(rows, columns):
        padded = F.pad(shaped.permute(2, 0, 1), (abs(columns), abs(columns), abs(rows), abs(rows)), mode="replicate")
        top = abs(rows)+rows
        left = abs(columns)+columns
        return padded[:, top:top+ROWS, left:left+COLUMNS].permute(1, 2, 0)

    near = (shifted(1, 0)+shifted(-1, 0)+shifted(0, 1)+shifted(0, -1))/4.0
    far = (shifted(2, 0)+shifted(-2, 0)+shifted(0, 2)+shifted(0, -2)
           + shifted(2, 2)+shifted(2, -2)+shifted(-2, 2)+shifted(-2, -2))/8.0
    gathered = torch.cat([shaped, near, far], dim=-1).reshape(CELLS, -1)[inverse]
    return gathered.reshape(ROWS*COLUMNS, -1)


class Stage(torch.nn.Module):
    def __init__(self, dimension, device):
        super().__init__()
        self.map = torch.nn.Linear(3*dimension, dimension).to(device)
        self.head = torch.nn.Linear(dimension, 1).to(device)

    def forward(self, grid):
        return self.map(neighbourhood(grid, self.mode, grid.device))

    mode = "own"


def fit_stage(rows, mode, device, steps=STEPS):
    stage = Stage(rows[0]["own"]["board"].shape[-1], device)
    stage.mode = mode
    torch.manual_seed(STAGE_SEED)
    generator = torch.Generator().manual_seed(STAGE_SEED)
    optimizer = torch.optim.AdamW(stage.parameters(), lr=LEARNING_RATE)
    inputs, targets = [], []
    for row in rows:
        grid = torch.tensor(row["own"]["board"], dtype=torch.float32, device=device)
        inputs.append(neighbourhood(grid, mode, device))
        targets.append(torch.tensor(row["label"].reshape(CELLS), dtype=torch.float32, device=device))
    inputs = torch.cat(inputs)
    targets = torch.cat(targets)
    mask = torch.tensor(np.concatenate([row["own"]["visible"].ravel() for row in rows]).astype(bool), device=device)
    inputs, targets = inputs[mask], targets[mask]
    count = inputs.shape[0]
    for _ in range(steps):
        index = torch.randint(0, count, (min(BATCH, count),), generator=generator).to(device)
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            stage.head(stage.map(inputs[index])).reshape(-1), targets[index])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = stage.head(stage.map(inputs)).reshape(-1)
        final = F.binary_cross_entropy_with_logits(logits, targets)
        predicted = (logits > 0).float()
        accuracy = float((predicted == targets).float().mean())
    stage.eval()
    return stage, {"mode": mode, "steps": steps, "rows": int(count), "final_bce": float(final),
                   "fit_accuracy": accuracy,
                   "parameters": int(sum(p.numel() for p in stage.map.parameters()))}


def apply_stage(stage, grid):
    with torch.no_grad():
        return stage(torch.tensor(grid, dtype=torch.float32)).cpu().numpy().reshape(ROWS, COLUMNS, -1)


def summarise(per_seed, seeds):
    names = ("the_context_stage_beats_the_banked_read", "the_control_does_not_lift", "composition_is_additive")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_context_stage_beats_the_banked_read"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "context-stage-adopts"
    elif aggregation["the_context_stage_beats_the_banked_read"]["met"]:
        attribution = "context-lifts-but-not-over-its-control"
    else:
        attribution = "context-stage-fails"
    spread = {}
    for frame in RULED:
        for arm in ARMS:
            values = [per_seed[str(block)]["totals"][frame][arm] for block in seeds]
            spread[f"{frame}_{arm}_pooled"] = {"values": values, "spread": float(max(values)-min(values))}
    return aggregation, bool(void), verdicts, attribution, spread


def folded(parser, capture, image, granted):
    prepared = prepare_image(image, max_side=parser.max_side)
    output = run_model(parser.model, prepared,
                       None if granted is None else granted_tensor(granted, prepared))
    cells = cell_read(output, prepared)
    features = capture.live[-1]
    capture.live.clear()
    if features.dim() == 3:
        features = features[0]
    board = features[:CELLS].reshape(ROWS, COLUMNS, -1).detach().cpu().numpy().astype(np.float64)
    return {"features": design(board), "visible": cells["visible"].numpy(), "logit": cells["logits"].numpy(),
            "board": board}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--parts", type=str, default=None)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp191-cell-context.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())
    device = torch.device("cpu")

    if arguments.parts:
        parts = [json.loads(Path(name).read_text(encoding="utf-8"))
                 for name in arguments.parts.split(",") if name.strip()]
        if not parts:
            raise SystemExit("no part reports to merge")
        per_seed, population, elapsed, stages = {}, None, 0.0, {}
        for part in parts:
            per_seed.update(part["seeds"])
            stages.update(part.get("stages", {}))
            population = population or part["population"]
            elapsed += float(part.get("seconds", 0.0))
        merged = tuple(sorted(int(block) for block in per_seed))
        if population is not None:
            population = dict(population, seeds=list(merged))
        aggregation, void, verdicts, attribution, spread = summarise(per_seed, merged)
        report = {"experiment": "EXP-191", "git": git_state(), "question": parts[0]["question"],
                  "shipping_frame": BAR["ships_at"], "bar": BAR, "void": void, "verdicts": verdicts,
                  "attribution": attribution, "aggregation": aggregation, "spread": spread,
                  "seeds": per_seed, "seconds": round(elapsed, 3), "stages": stages,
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
                entry["frames"][frame] = folded(read, capture, drawn.image, None if frame == "own" else granted)
                entry["frames"][frame]["truth"] = truth
            decision_rows.append(entry)
        print(f"  decision {client.name} done", flush=True)

    per_seed, stages = {}, {}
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
                entry = {"label": truth}
                for frame in RULED:
                    entry[frame] = folded(read, capture, drawn.image, None if frame == "own" else granted)
                rows.append(entry)
            print(f"  seed {block} fit corpus {client.name} (both placements)", flush=True)

        candidate_stage, candidate_info = fit_stage(rows, "own", device, arguments.steps)
        control_stage, control_info = fit_stage(rows, "permuted", device, arguments.steps)
        stages[str(block)] = {"context": candidate_info, "control": control_info}

        own = np.concatenate([row["own"]["features"][row["own"]["visible"].ravel()] for row in rows])
        exact = np.concatenate([row["truth"]["features"][row["truth"]["visible"].ravel()] for row in rows])
        truth_own = np.concatenate([row["label"].ravel()[row["own"]["visible"].ravel()] for row in rows]).astype(np.float64)
        truth_exact = np.concatenate([row["label"].ravel()[row["truth"]["visible"].ravel()] for row in rows]).astype(np.float64)
        mean, deviation = own.mean(0), own.std(0)+1e-9
        union = np.concatenate([own, exact])
        union_truth = np.concatenate([truth_own, truth_exact])
        mixed_mean, mixed_deviation = union.mean(0), union.std(0)+1e-9

        def stage_design(rows, stage, frame):
            return np.concatenate([design(apply_stage(stage, row[frame]["board"]))[row[frame]["visible"].ravel()]
                                   for row in rows])

        candidate_own = stage_design(rows, candidate_stage, "own")
        control_own = stage_design(rows, control_stage, "own")
        spaces = {}
        weight, bias, steps = fit_logistic((own-mean)/deviation, truth_own)
        spaces["truth"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation, "steps": steps}
        weight, bias, steps = fit_logistic((union-mixed_mean)/mixed_deviation, union_truth)
        spaces["mixed"] = {"weight": weight, "bias": bias, "mean": mixed_mean,
                           "deviation": mixed_deviation, "steps": steps}
        for arm, matrix in (("context", candidate_own), ("context_control", control_own),
                            ("composed", np.concatenate([own, candidate_own], axis=1)),
                            ("composed_control", np.concatenate([own, control_own], axis=1))):
            arm_mean, arm_deviation = matrix.mean(0), matrix.std(0)+1e-9
            weight, bias, steps = fit_logistic((matrix-arm_mean)/arm_deviation, truth_own)
            spaces[arm] = {"weight": weight, "bias": bias, "mean": arm_mean,
                           "deviation": arm_deviation, "steps": steps}

        def arm_design(row, frame, arm):
            if arm in ("truth", "mixed"):
                return row["frames"][frame]["features"]
            candidate = design(apply_stage(candidate_stage, row["frames"][frame]["board"]))
            control = design(apply_stage(control_stage, row["frames"][frame]["board"]))
            if arm == "context":
                return candidate
            if arm == "context_control":
                return control
            second = candidate if arm == "composed" else control
            return np.concatenate([row["frames"][frame]["features"], second], axis=1)

        boards = []
        pooled = {frame: {arm: [] for arm in ARMS} for frame in RULED}
        scores = {frame: {arm: {name: [] for name in CLIENTS}
                          for arm in ("base", "mixed", "context", "context_control", "composed")}
                  for frame in RULED}
        for row in decision_rows:
            name = row["client"]
            record = {"client": name, "held_out": True, "arms": {}}
            for frame in RULED:
                data = row["frames"][frame]
                truth, visible = data["truth"], data["visible"]
                predicted = (data["logit"] > 0) & visible
                record["arms"][frame] = {"f1_base": float(f1(truth, predicted))}
                pooled[frame]["base"].append((truth[visible], predicted[visible]))
                scores[frame]["base"][name].append((data["logit"][visible].ravel(), truth[visible].ravel()))
                for arm in ("truth", "mixed", "context", "context_control", "composed", "composed_control"):
                    space = spaces[arm]
                    matrix = (arm_design(row, frame, arm)-space["mean"])/space["deviation"]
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

        candidate = {"pooled": totals["own"]["context"], "banked": BANKED, "bar": BANKED+MARGIN,
                     "pooled_beats_banked": bool(totals["own"]["context"] >= BANKED+MARGIN),
                     "client_median_change_vs_banked": {
                         name: float(totals["own"]["context_client_median"][name]
                                     - BAR["banked"]["client_median"][name][block]) for name in CLIENTS},
                     "fourwide_auroc": measured["truth"]["context"]["realmatch_fourwide"],
                     "fourwide_bar": BAR["auc"]["oriented_above"]}
        candidate["no_client_harmed"] = bool(
            all(value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_above_chance"] = bool(candidate["fourwide_auroc"] is not None
                                                  and candidate["fourwide_auroc"] >= BAR["auc"]["oriented_above"])
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_above_chance"])

        control = {"context_minus_control": float(totals["own"]["context"]-totals["own"]["context_control"]),
                   "composed_minus_control": float(totals["own"]["composed"]
                                                   -totals["own"]["composed_control"]),
                   "margin": MARGIN}
        control["clears"] = bool(control["context_minus_control"] >= MARGIN)

        composition = {"composed_pooled": totals["own"]["composed"], "banked": BANKED,
                       "candidate": totals["own"]["context"],
                       "bar": max(BANKED, totals["own"]["context"])+MARGIN,
                       "composed_fourwide_auroc": measured["truth"]["composed"]["realmatch_fourwide"]}
        composition["clears"] = bool(composition["composed_pooled"] >= composition["bar"]
                                     and composition["composed_fourwide_auroc"] is not None
                                     and composition["composed_fourwide_auroc"] >= BAR["auc"]["oriented_above"])

        per_seed[str(block)] = {
            "gates": gates, "totals": totals, "signal": measured,
            "claims": {"the_context_stage_beats_the_banked_read": candidate,
                       "the_control_does_not_lift": control,
                       "composition_is_additive": composition},
            "fit": {arm: {"steps": spaces[arm]["steps"]} for arm in spaces},
        }
        print(f"  seed {block}: base own {totals['own']['base']:.6f} truth {totals['own']['truth']:.6f} "
              f"context {totals['own']['context']:.6f} control {totals['own']['context_control']:.6f} "
              f"composed {totals['own']['composed']:.6f} | fourwide aur context "
              f"{candidate['fourwide_auroc']}", flush=True)

    handle.remove()
    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {"experiment": "EXP-191", "git": git_state(),
              "question": ("is a cell's field of view the term that carries the cross-client direction - does one added "
                           "dilated cell-neighbourhood stage between the frozen trunk and the read beat the banked read?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "spread": spread,
              "seeds": per_seed, "seconds": round(time.perf_counter()-started, 3), "stages": stages,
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
