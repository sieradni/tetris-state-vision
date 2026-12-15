"""EXP-212: a palette-normalised frame head that localises the fourwide layout family.

EXP-211's frame head read `fourtris` and `blueprint` at `0.10`-`0.57` cells but `fourwide` at
`3.68`/`4.36`/`2.90` cells, so `fourwide` median F1 fell to `0.207`/`0.131`/`0.387` against the
banked `0.401`/`0.405`/`0.391`.  The diagnostic measured a constant wrong rectangle on `fourwide`
(origin `(0.175, 0.777)` against truth `(0.289, 0.972)`, pitch scales `0.89`/`0.71`, nearly
identical over all `40` boards) while the same head fit every training client at `0.03`-`0.06`
cells: it was keying on raw colour/appearance, not frame geometry.

Mechanism (fixed before the run), one change to EXP-211: the frame head's input is the prepared
padded image resized to `192 x 216` with per-image per-channel standardisation (each channel minus
its image mean, divided by its image standard deviation plus `1e-3`), and the frame heads train
`60` epochs (cosine) instead of `30`.  The architecture, loss, targets and read head are EXP-211's.
`TRAIN_CLIENTS_V4` (`14` clients x `60` boards = `840` boards a seed) is unchanged and no
per-client rule, palette list or layout constant enters either head.  The control head uses the
identical standardised inputs with the frame targets permuted across fit boards (seed `211999`).
`reader_oracle` remains the truth-frame diagnostic, and the decomposition reports the frame and
read components pooled and per client.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4, TRAIN_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, cell_read, prepare_image, run_model
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import json_ready

ROWS, COLUMNS = 20, 10
PXC = 16
WIDTH, HEIGHT = COLUMNS*PXC, ROWS*PXC
INPUT_H, INPUT_W = 192, 216
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
FIT_BOARDS = 60
DECISION_BOARDS = 40
FRAME_EPOCHS = 60
READ_EPOCHS = 16
BATCH = 16
INIT_SEED = 20261215
FRAME_SHUFFLE_SEED = 211000
READ_SHUFFLE_SEED = 210000
PERMUTE_SEED = 211999
MARGIN = 0.020
FRAME_BAR_CELLS = 0.50
BANKED = 0.5400303927057506
BANKED_CLIENT_MEDIAN = {
    "realmatch_fourtris": (0.708277, 0.702022, 0.701795),
    "realmatch_fourwide": (0.401248, 0.40483, 0.390751),
    "realmatch_blueprint": (0.687293, 0.692121, 0.691608),
}
EXP210_ORACLE = {0: 0.695289206917114, 1: 0.6298083192071977, 2: 0.5960138441341449}
BASE_POOLED = 0.4556379977009091
BASE_BOARD_MEDIAN = 0.39801980198019804
BASE_CLIENT_MEDIAN = {"realmatch_fourtris": 0.44047619047619047,
                      "realmatch_fourwide": 0.3496131042106321,
                      "realmatch_blueprint": 0.5030120481927711}
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
ARMS = ("base", "reader", "control")
CLAIMS = ("the_frame_reader_clears_the_banked_bar",
          "the_frame_head_localises_fourwide",
          "the_control_does_not_lift")
RESOLUTION = {"tool": "tools/power_check.py --sd 0.20 --bar 0.020", "cases_at_bar": 787,
              "mde_at_120": 0.051200}
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "mechanism": ("a learned frame head (`3 -> 16` `5 x 5` stride 2, `16 -> 32 -> 64 -> 64 -> 64` "
                  "`3 x 3`, ReLU, `64*12*14 -> 128 -> 6` GELU) over the prepared padded image resized "
                  "to `192 x 216` and per-image per-channel standardised (each channel minus its image "
                  "mean, divided by its image standard deviation plus `1e-3`), outputting the "
                  "`(origin, u, v)` lattice in padded normalized coordinates, trained with "
                  "Adam(`lr=1e-3`, `weight_decay=1e-4`, batch `16`, `60` epochs, cosine) by the mean "
                  "cell-unit Euclidean lattice error on `TRAIN_CLIENTS_V4` (`14` clients, `60` boards "
                  "each), feeding the EXP-210 whole-board reader (`3 -> 16 -> 32 -> 64 -> 64` stride-2 "
                  "`3 x 3`, `1 x 1` output, per-crop per-channel standardised) on crops rectified at "
                  "the predicted frame and trained `16` epochs by binary cross-entropy against the "
                  "truth grid"),
    "control": ("the identical frame and read heads trained with the frame targets permuted across "
                "the fit boards (fixed permutation seed `211999`), the crops rectified at the control "
                "frame and the read head fitted to the same truth grids"),
    "ships_at": ("the learned frame predicted from the per-image channel-standardised prepared "
                 "image; the frozen checkpoint's predicted lattice is not an input to the candidate; "
                 "`reader_oracle` at the renderer's truth lattice is a diagnostic no deployment can "
                 "compute"),
    "seed_definition": ("fit-data draw: one v4 training-roster board at "
                        "`600000 + 20000*s + client_index*1000 + index`, `index < 60`, for `s in {0,1,2}`; "
                        "the `120` held-out real-match decision boards at `700000 + client_index*1000 + index`, "
                        "`index < 40` over the three held-out real-match clients, are identical in every "
                        "seed; model initialisation (seed `20261215`), the frame shuffle seeds "
                        "(`211000 + epoch`), the read shuffle seed (`210000`) and the control permutation "
                        "seed (`211999`) are fixed"),
    "aggregation": ("a claim is met only if all three seeds clear every component it names; the worst "
                    "seed decides and no statistic is averaged across seeds or frames"),
    "resolution": RESOLUTION,
    "own": {"base_pooled": BASE_POOLED, "base_board_median": BASE_BOARD_MEDIAN,
            "base_client_median": BASE_CLIENT_MEDIAN},
    "banked": {"pooled": BANKED, "bar": BANKED + MARGIN,
               "client_median": {name: list(values) for name, values in BANKED_CLIENT_MEDIAN.items()}},
    "oracle_prior": {"source": "EXP-210 granted-frame diagnostic (read head trained at the predicted "
                               "frame, read at the renderer's truth lattice)",
                     "pooled": {str(key): value for key, value in EXP210_ORACLE.items()}},
    "diagnostics": {"what": ("`reader_oracle` evaluates this card's trained read head on crops rectified "
                             "at the renderer's own lattice; it is a diagnostic and enters no admission "
                             "test"),
                    "claimed": False},
}


class FrameNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 5, 2, 2), torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, 1, 1), torch.nn.ReLU())
        self.head = torch.nn.Sequential(torch.nn.Linear(64*12*14, 128), torch.nn.GELU(),
                                        torch.nn.Linear(128, 6))

    def forward(self, x):
        return self.head(self.body(x).flatten(1)).reshape(-1, 3, 2)


class Reader(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 1, 1))

    def forward(self, x):
        return self.body(x)[:, 0]


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def factors_of(prepared):
    return torch.tensor([prepared.padded_size[0]/prepared.scale_x,
                         prepared.padded_size[1]/prepared.scale_y], dtype=torch.float32)


def truth_geometry(prepared, frame):
    """The renderer's truth lattice in the prepared image's padded normalized coordinates."""
    factors = factors_of(prepared)
    return (torch.tensor([frame["origin"], frame["u"], frame["v"]], dtype=torch.float32)/factors).detach()


def downsize(prepared):
    return F.interpolate(prepared.pixels[None], size=(INPUT_H, INPUT_W), mode="bilinear",
                         align_corners=False)[0].half()


def frame_input(prepared):
    """The frame head's input: 192 x 216, per-image per-channel standardised."""
    image = F.interpolate(prepared.pixels[None], size=(INPUT_H, INPUT_W), mode="bilinear",
                          align_corners=False)[0].float()
    mean = image.mean(dim=(1, 2), keepdim=True)
    deviation = image.std(dim=(1, 2), keepdim=True)+1e-3
    return ((image-mean)/deviation).half()


def resize_rectify(prepared, geometry):
    """Resample the prepared image at `geometry` onto a canonical 10 x 20 board at cell centres."""
    origin, u, v = geometry[0], geometry[1], geometry[2]
    columns = (torch.arange(WIDTH, dtype=torch.float32)+0.5)/PXC
    rows = (torch.arange(HEIGHT, dtype=torch.float32)+0.5)/PXC
    row, column = torch.meshgrid(rows, columns, indexing="ij")
    points = origin[None, None, :] + column[..., None]*u[None, None, :] + row[..., None]*v[None, None, :]
    grid = (2*points-1).reshape(1, HEIGHT, WIDTH, 2)
    crop = F.grid_sample(prepared.pixels[None].float(), grid, align_corners=False,
                         mode="bilinear", padding_mode="border")
    return crop[0].half()


def standardise_batch(crops):
    x = torch.stack([crop.float() for crop in crops])
    mean = x.mean(dim=(2, 3), keepdim=True)
    deviation = x.std(dim=(2, 3), keepdim=True)+1e-3
    return (x-mean)/deviation


def cell_centres(geometry):
    rows, cols = torch.meshgrid(torch.arange(ROWS, dtype=torch.float32)+0.5,
                                torch.arange(COLUMNS, dtype=torch.float32)+0.5, indexing="ij")
    return (geometry[0][None, None, :] + cols[..., None]*geometry[1][None, None, :]
            + rows[..., None]*geometry[2][None, None, :])


def frame_error_cells(pred_padded, truth_padded, factors, pitch_px):
    """Mean/max over the 200 cell centres of predicted-to-truth distance in truth-cell units."""
    p = pred_padded*factors
    t = truth_padded*factors
    d = (cell_centres(p)-cell_centres(t)).norm(dim=-1)
    return float(d.mean()/pitch_px), float(d.max()/pitch_px), float((p[0]-t[0]).norm()/pitch_px)


def predict_frames(net, inputs, chunk=32):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(inputs), chunk):
            outputs.append(net(inputs[start:start+chunk].float()))
    return torch.cat(outputs, dim=0)


def train_frame(inputs, targets, factors, pitches, arm):
    torch.manual_seed(INIT_SEED)
    net = FrameNet()
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=FRAME_EPOCHS)
    if arm == "control":
        generator = torch.Generator().manual_seed(PERMUTE_SEED)
        permutation = torch.randperm(len(targets), generator=generator)
        targets = targets[permutation]
    n = len(inputs)
    for epoch in range(FRAME_EPOCHS):
        generator = torch.Generator().manual_seed(FRAME_SHUFFLE_SEED+epoch)
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, BATCH):
            index = order[start:start+BATCH].tolist()
            optimiser.zero_grad()
            out = net(inputs[index].float())
            error = ((out-targets[index])*factors[index][:, None, :]).norm(dim=-1)/pitches[index][:, None]
            loss = error.mean()
            loss.backward()
            optimiser.step()
        schedule.step()
    net.eval()
    return net


def train_reader(crops, labels, arm):
    torch.manual_seed(INIT_SEED)
    net = Reader()
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    y = torch.from_numpy(np.stack(labels).astype(np.float32))
    if arm == "control":
        y = torch.flip(y, dims=(1,))
    n = len(crops)
    for _ in range(READ_EPOCHS):
        generator = torch.Generator().manual_seed(READ_SHUFFLE_SEED)
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, BATCH):
            index = order[start:start+BATCH].tolist()
            optimiser.zero_grad()
            logits = net(standardise_batch([crops[i] for i in index]))
            loss = F.binary_cross_entropy_with_logits(logits, y[index])
            loss.backward()
            optimiser.step()
    net.eval()
    return net


def predict_reader(net, crops):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(crops), BATCH):
            outputs.append(net(standardise_batch(crops[start:start+BATCH])).numpy())
    return np.concatenate(outputs, axis=0)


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


def median(values):
    return float(np.median(values)) if values else None


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def summarise(per_seed, seeds):
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in CLAIMS}
    for name in CLAIMS:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in CLAIMS}
    if void:
        attribution = "void"
    elif aggregation["the_frame_reader_clears_the_banked_bar"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "frame-norm-reader-adopts"
    elif aggregation["the_control_does_not_lift"]["met"] and all(
            per_seed[str(block)]["claims"]["the_frame_reader_clears_the_banked_bar"]["pooled_beats_banked"]
            for block in seeds):
        attribution = ("frame-norm-lifts-fourwide-read-short"
                       if aggregation["the_frame_head_localises_fourwide"]["met"]
                       else "frame-norm-lifts-but-harms-a-client")
    elif aggregation["the_frame_head_localises_fourwide"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "fourwide-localises-read-short"
    else:
        attribution = "frame-norm-fails"
    spread = {}
    for arm in ARMS + ("oracle",):
        values = [per_seed[str(block)]["totals"][arm] for block in seeds]
        spread[f"{arm}_pooled"] = {"values": values, "spread": float(max(values)-min(values))}
    return aggregation, bool(void), verdicts, attribution, spread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src" / "tetris_vision" / "example-checkpoint")
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "exp211-learned-frame.json")
    parser.add_argument("--parts", type=str, default=None)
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
        merged = tuple(sorted(int(block) for block in per_seed))
        if population is not None:
            population = dict(population, seeds=list(merged))
        aggregation, void, verdicts, attribution, spread = summarise(per_seed, merged)
        report = {"experiment": "EXP-212", "git": git_state(), "question": parts[0]["question"],
                  "shipping_frame": BAR["ships_at"], "bar": BAR, "void": void, "verdicts": verdicts,
                  "attribution": attribution, "aggregation": aggregation, "spread": spread,
                  "seeds": per_seed, "seconds": round(elapsed, 3),
                  "merged_from": [str(name) for name in arguments.parts.split(",") if name.strip()],
                  "population": population}
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(json_ready(report), indent=1)+"\n", encoding="utf-8",
                                    newline="\n")
        print(json.dumps({"void": void, "attribution": attribution, "verdicts": verdicts}, indent=1))
        return 0

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    started = time.perf_counter()

    # Decision population: identical in every seed.
    decision = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(DECISION_BOARDS):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            prepared = prepare_image(drawn.image, max_side=read.max_side)
            with torch.no_grad():
                out = run_model(model, prepared, None)
            cells = cell_read(out, prepared)
            own_geometry = out["lattice"][0].detach().cpu()
            frame = lattice_dict(drawn.state.board.lattice)
            truth_geo = truth_geometry(prepared, frame)
            pitch_px = float(np.linalg.norm(np.array(frame["u"])))
            frozen_error = frame_error_cells(own_geometry, truth_geo, factors_of(prepared), pitch_px)[0]
            decision.append({"client": client.name, "client_ref": client, "client_index": client_index,
                             "index": index, "seed": seed, "truth": truth,
                             "visible": cells["visible"].numpy(),
                             "base_logits": cells["logits"].numpy(),
                             "input": frame_input(prepared), "truth_geo": truth_geo, "pitch_px": pitch_px,
                             "frozen_error_cells": frozen_error})
        print(f"  decision {client.name} done", flush=True)

    def score(logits):
        pooled = []
        board_f1 = []
        per_client = {name: [] for name in CLIENTS}
        pooled_client = {name: [] for name in CLIENTS}
        scores = {name: [] for name in CLIENTS}
        for row, logit in zip(decision, logits):
            predicted = (logit > 0) & row["visible"]
            pair = (row["truth"][row["visible"]], predicted[row["visible"]])
            pooled.append(pair)
            pooled_client[row["client"]].append(pair)
            value = float(f1(row["truth"], predicted))
            board_f1.append(value)
            per_client[row["client"]].append(value)
            scores[row["client"]].append((logit[row["visible"]].ravel(), row["truth"][row["visible"]].ravel()))
        aucs = {name: (None if not pairs else auroc(
            np.concatenate([value for value, _ in pairs]),
            np.concatenate([truth for _, truth in pairs]))) for name, pairs in scores.items()}
        return {"pooled": pooled_f1(pooled), "board_median": median(board_f1),
                "client_median": {name: median(per_client[name]) for name in CLIENTS},
                "client_pooled": {name: pooled_f1(pooled_client[name]) for name in CLIENTS},
                "client_auroc": aucs}

    base_score = score([row["base_logits"] for row in decision])
    frozen_errors = [row["frozen_error_cells"] for row in decision]
    frozen_frame = {
        "median_cells": median(frozen_errors),
        "per_client_median_cells": {name: median([row["frozen_error_cells"] for row in decision
                                                  if row["client"] == name]) for name in CLIENTS}}
    decision_seconds = time.perf_counter()-started
    print(f"  decision rows ready: base {base_score['pooled']:.9f} median {base_score['board_median']:.9f} "
          f"frozen frame {frozen_frame['median_cells']:.3f} cells", flush=True)

    per_seed = {}
    training = TRAIN_CLIENTS_V4
    for block in seeds:
        seed_started = time.perf_counter()
        inputs, targets, factors_list, pitches, fit_labels = [], [], [], [], []
        for client_index, client in enumerate(training):
            for index in range(FIT_BOARDS):
                seed = 600000+SEED_OFFSET*block+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(drawn.image, max_side=read.max_side)
                inputs.append(frame_input(prepared))
                factors = factors_of(prepared)
                frame = lattice_dict(drawn.state.board.lattice)
                targets.append(truth_geometry(prepared, frame))
                factors_list.append(factors)
                pitches.append(float(np.linalg.norm(np.array(frame["u"]))))
                fit_labels.append(truth_grid(drawn.state))
            print(f"  seed {block} fit frame corpus {client.name} ({time.perf_counter()-seed_started:.1f} s)",
                  flush=True)
        inputs_t = torch.stack(inputs)
        targets_t = torch.stack(targets)
        factors_t = torch.stack(factors_list)
        pitches_t = torch.tensor(pitches)
        del inputs, targets, factors_list, pitches
        frame_net = train_frame(inputs_t, targets_t, factors_t, pitches_t, "learned")
        control_frame = train_frame(inputs_t, targets_t, factors_t, pitches_t, "control")
        fit_predicted = predict_frames(frame_net, inputs_t)
        fit_control = predict_frames(control_frame, inputs_t)
        print(f"  seed {block} frame heads trained ({time.perf_counter()-seed_started:.1f} s)", flush=True)
        del inputs_t, targets_t, factors_t, pitches_t

        learned_crops, control_crops = [], []
        for client_index, client in enumerate(training):
            for index in range(FIT_BOARDS):
                k = client_index*FIT_BOARDS+index
                seed = 600000+SEED_OFFSET*block+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(drawn.image, max_side=read.max_side)
                learned_crops.append(resize_rectify(prepared, fit_predicted[k]))
                control_crops.append(resize_rectify(prepared, fit_control[k]))
            print(f"  seed {block} fit crop corpus {client.name} ({time.perf_counter()-seed_started:.1f} s)",
                  flush=True)
        del fit_predicted, fit_control
        reader = train_reader(learned_crops, fit_labels, "reader")
        control_reader = train_reader(control_crops, fit_labels, "control")
        print(f"  seed {block} read heads trained ({time.perf_counter()-seed_started:.1f} s)", flush=True)

        decision_inputs = torch.stack([row["input"] for row in decision])
        learned_frames = predict_frames(frame_net, decision_inputs)
        control_frames = predict_frames(control_frame, decision_inputs)
        learned_crops, control_crops, oracle_crops = [], [], []
        learned_errors, control_errors = [], []
        for k, row in enumerate(decision):
            client = row["client_ref"]
            client_index = row["client_index"]
            index = row["index"]
            seed = row["seed"]
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            prepared = prepare_image(drawn.image, max_side=read.max_side)
            learned_crops.append(resize_rectify(prepared, learned_frames[k]))
            control_crops.append(resize_rectify(prepared, control_frames[k]))
            oracle_crops.append(resize_rectify(prepared, row["truth_geo"]))
            factors = factors_of(prepared)
            learned_errors.append(frame_error_cells(learned_frames[k], row["truth_geo"], factors,
                                                    row["pitch_px"])[0])
            control_errors.append(frame_error_cells(control_frames[k], row["truth_geo"], factors,
                                                    row["pitch_px"])[0])
        reader_logits = predict_reader(reader, learned_crops)
        control_logits = predict_reader(control_reader, control_crops)
        oracle_logits = predict_reader(reader, oracle_crops)
        reader_repeat = predict_reader(reader, learned_crops)
        frame_repeat = predict_frames(frame_net, decision_inputs)
        del learned_crops, control_crops, oracle_crops

        reader_score = score(reader_logits)
        control_score = score(control_logits)
        oracle_score = score(oracle_logits)
        learned_median = median(learned_errors)
        control_median = median(control_errors)
        reduction = float(frozen_frame["median_cells"]-learned_median)

        gates = {
            "base_pooled_reproduced": bool(abs(base_score["pooled"]-BASE_POOLED) <= 1e-12),
            "base_board_median_reproduced": bool(abs(base_score["board_median"]-BASE_BOARD_MEDIAN) <= 1e-9),
            "base_client_median_reproduced": bool(all(
                abs(base_score["client_median"][name]-BASE_CLIENT_MEDIAN[name]) <= 1e-9 for name in CLIENTS)),
            "decision_population_is_120_boards": bool(len(decision) == 120),
            "fit_population_is_840_boards": bool(len(fit_labels) == 840),
            "frame_is_deterministic": bool(torch.equal(learned_frames, frame_repeat)),
            "reader_is_deterministic": bool(np.array_equal(reader_logits, reader_repeat)),
        }

        candidate = {
            "pooled": reader_score["pooled"], "banked": BANKED, "bar": BANKED+MARGIN,
            "pooled_beats_banked": bool(reader_score["pooled"] >= BANKED+MARGIN),
            "client_median": reader_score["client_median"],
            "client_median_change_vs_banked": {
                name: float(reader_score["client_median"][name]-BANKED_CLIENT_MEDIAN[name][block])
                for name in CLIENTS},
            "fourwide_change_vs_banked": float(
                reader_score["client_median"]["realmatch_fourwide"]
                - BANKED_CLIENT_MEDIAN["realmatch_fourwide"][block]),
            "fourwide_auroc": reader_score["client_auroc"]["realmatch_fourwide"],
            "fourwide_bar": 0.520,
        }
        candidate["no_client_harmed"] = bool(all(
            value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_not_harmed"] = bool(candidate["fourwide_change_vs_banked"] >= -1e-12)
        candidate["fourwide_above_chance"] = bool(
            candidate["fourwide_auroc"] is not None and candidate["fourwide_auroc"] >= 0.520)
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_not_harmed"]
                                   and candidate["fourwide_above_chance"])

        learned_per_client = {name: median([learned_errors[k] for k, row in enumerate(decision)
                                            if row["client"] == name]) for name in CLIENTS}
        localisation = {
            "learned_median_cells": learned_median, "control_median_cells": control_median,
            "frozen_median_cells": frozen_frame["median_cells"],
            "reduction_cells": reduction, "bar_cells": FRAME_BAR_CELLS,
            "fourwide_median_cells": learned_per_client["realmatch_fourwide"],
            "fourwide_change_vs_frozen_cells": float(
                frozen_frame["per_client_median_cells"]["realmatch_fourwide"]
                - learned_per_client["realmatch_fourwide"]),
            "per_client_median_cells": learned_per_client,
            "control_per_client_median_cells": {
                name: median([control_errors[k] for k, row in enumerate(decision)
                              if row["client"] == name]) for name in CLIENTS},
            "frozen_per_client_median_cells": frozen_frame["per_client_median_cells"],
        }
        localisation["fourwide_clears"] = bool(localisation["fourwide_median_cells"] <= FRAME_BAR_CELLS)
        localisation["clears"] = bool(reduction >= FRAME_BAR_CELLS and localisation["fourwide_clears"])

        control_claim = {
            "pooled": control_score["pooled"],
            "reader_minus_control": float(reader_score["pooled"]-control_score["pooled"]),
            "margin": MARGIN,
        }
        control_claim["clears"] = bool(control_claim["reader_minus_control"] >= MARGIN)

        decomposition = {
            "frame_component_pooled": float(oracle_score["pooled"]-reader_score["pooled"]),
            "read_component_vs_banked_pooled": float(oracle_score["pooled"]-BANKED),
            "reader_vs_banked_pooled": float(reader_score["pooled"]-BANKED),
            "oracle_minus_exp210_oracle_pooled": float(oracle_score["pooled"]-EXP210_ORACLE[block]),
            "per_client_frame_component_pooled": {
                name: float(oracle_score["client_pooled"][name]-reader_score["client_pooled"][name])
                for name in CLIENTS},
            "per_client_reader_vs_banked_median": {
                name: float(reader_score["client_median"][name]-BANKED_CLIENT_MEDIAN[name][block])
                for name in CLIENTS},
            "per_client_oracle_median": oracle_score["client_median"],
            "note": ("`frame_component_pooled` is the pooled F1 this card's read head gains when the "
                     "frame is the renderer's truth lattice instead of its own learned frame; "
                     "`read_component_vs_banked_pooled` is its truth-frame read against the banked "
                     "`0.540030`; `oracle_minus_exp210_oracle_pooled` compares this card's truth-frame "
                     "diagnostic with EXP-210's granted-frame diagnostic; "
                     "`per_client_frame_component_pooled` is the pooled F1 gap between the truth-frame "
                     "and learned-frame reads per client"),
        }

        per_seed[str(block)] = {
            "gates": gates,
            "seconds": round(time.perf_counter()-seed_started, 3),
            "totals": {"base": base_score["pooled"], "reader": reader_score["pooled"],
                       "control": control_score["pooled"], "oracle": oracle_score["pooled"]},
            "detail": {"base": base_score, "reader": reader_score, "control": control_score,
                       "oracle": oracle_score},
            "localisation": localisation,
            "decomposition": decomposition,
            "claims": {"the_frame_reader_clears_the_banked_bar": candidate,
                       "the_frame_head_localises_fourwide": localisation,
                       "the_control_does_not_lift": control_claim},
        }
        print(f"  seed {block}: base {base_score['pooled']:.6f} reader {reader_score['pooled']:.6f} "
              f"control {control_score['pooled']:.6f} oracle {oracle_score['pooled']:.6f} | frame "
              f"learned {learned_median:.3f} fourwide {learned_per_client['realmatch_fourwide']:.3f} "
              f"frozen {frozen_frame['median_cells']:.3f} control {control_median:.3f} cells | reader client "
              f"medians {reader_score['client_median']}",
              flush=True)

    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {
        "experiment": "EXP-212", "git": git_state(),
        "question": ("does a palette-normalised (per-image per-channel standardised) frame head trained "
                     "on the synthetic v4 roster localise the held-out fourwide layout family and lift the "
                     "trained whole-board reader over the banked pooled bar and per-client targets on the "
                     "`120` held-out real-match boards?"),
        "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void),
        "verdicts": verdicts, "attribution": attribution, "aggregation": aggregation,
        "spread": spread, "seeds": per_seed,
        "seconds": round(time.perf_counter()-started, 3),
        "decision_seconds": round(decision_seconds, 3),
        "population": {"fit_clients": [client.name for client in training],
                       "fit_boards_per_client": FIT_BOARDS,
                       "fit_boards": len(training)*FIT_BOARDS,
                       "decision_clients": list(CLIENTS),
                       "decision_boards": len(decision),
                       "seeds": list(seeds)},
    }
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
