"""EXP-214: tails, out-of-distribution stress and the residual truth-frame read gap of EXP-213.

EXP-213 cleared every in-distribution gate on the v4 roster, but only medians were gated and the
truth-frame read stayed at about `0.96`.  This card keeps the EXP-213 frame heads, population, control
form and `logit > 0` inference, and measures three things before testing a tail-calibrated fix:

1. per-client board-F1 and per-board cell-accuracy quantiles (`p50`, `p90`, `p95`, `p99`, max) at
   the learned frame and at the truth frame for the EXP-213 reader (`baseline`), the candidate and
   the control;
2. a controlled frame-stress sweep on the same 120 held-out real-match boards (translation
   `+/-0.75`, `+/-1.0`, `+1.5` cell x, diagonal `(1,1)` cell, pitch scale `0.90/0.95/1.05/1.10`,
   rotation `1/2/5` degrees) plus five s4 client-geometry variants (`aspect 0.92/1.08`, client
   `rotate +/-2`, `+5` degrees), all scored with the same truth-frame diagnostic;
3. an exact attribution of the truth-frame residual: `gap_total = 1 - F1@0` split into
   `gap_threshold = best_swept_F1 - F1@0` and `gap_scoring = 1 - best_swept_F1`, with TP/FN/FP/TN
   counts, per-client occupied/empty logit margins and FP/FN loss shares.

Candidate mechanism (`calibrated-mixture`), fixed before the run: the read head trains under a
mixture of the EXP-213 jitter and a wider tail-calibrated jitter, half the batches each: EXP-213
translation `[-0.5, 0.5]` cell and pitch scale `+/-3%`, or translation `[-0.75, 0.75]` cell and pitch
scale `+/-5%` (the seed-1 diagnostic measured learned-frame error p95 `0.447307` cells, max `0.493295`;
the wider component covers that tail plus margin).  `24` epochs, deterministic jitter seed `216000 +
epoch`, same loss, crops, architecture, `840` fit boards, `120` decision boards and `0.0` threshold.
The control uses the same mixture trainer on crops rectified at the permuted frame targets with the
flipped labels.  `baseline` reproduces EXP-213's reader exactly.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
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
import exp213_frame_jitter as e
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4, TRAIN_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, cell_read, prepare_image, run_model
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, truth_grid
from exp138_refusal_rule import json_ready

ROWS, COLUMNS = 20, 10
SEEDS = (0, 1, 2)
CLIENTS = e.CLIENTS
MARGIN = 0.020
BANKED = e.BANKED
BAR = e.BANKED + MARGIN
BANKED_CLIENT_MEDIAN = e.BANKED_CLIENT_MEDIAN
BASE_POOLED = e.BASE_POOLED
BASE_BOARD_MEDIAN = e.BASE_BOARD_MEDIAN
BASE_CLIENT_MEDIAN = e.BASE_CLIENT_MEDIAN
FRAME_BAR_CELLS = 0.50
MIX = ((0.5, 0.03), (0.75, 0.05))
MIX_EPOCHS = 24
MIX_SEED = 216000
EXP213_READER_POOLED = {0: 0.9718529165169482, 1: 0.9596020866189494, 2: 0.9789299242424243}
EXP213_READER_ORACLE = {0: 0.966345022358202, 1: 0.9630681818181818, 2: 0.9596662030598052}
QUANTILES = (50, 90, 95, 99)
STRESS = (
    ("offset_x_+0.75", 0.75, 0.0, 1.0, 0.0),
    ("offset_x_-0.75", -0.75, 0.0, 1.0, 0.0),
    ("offset_x_+1.0", 1.0, 0.0, 1.0, 0.0),
    ("offset_x_-1.0", -1.0, 0.0, 1.0, 0.0),
    ("offset_x_+1.5", 1.5, 0.0, 1.0, 0.0),
    ("offset_xy_1.0", 1.0, 1.0, 1.0, 0.0),
    ("scale_0.95", 0.0, 0.0, 0.95, 0.0),
    ("scale_0.90", 0.0, 0.0, 0.90, 0.0),
    ("scale_1.05", 0.0, 0.0, 1.05, 0.0),
    ("scale_1.10", 0.0, 0.0, 1.10, 0.0),
    ("rotate_1", 0.0, 0.0, 1.0, 1.0),
    ("rotate_2", 0.0, 0.0, 1.0, 2.0),
    ("rotate_5", 0.0, 0.0, 1.0, 5.0),
)
MILD_GATES = {
    "offset_x_+0.75": 0.700000, "offset_x_-0.75": 0.700000,
    "scale_0.95": 0.900000, "scale_1.05": 0.880000,
    "rotate_1": 0.930000, "rotate_2": 0.900000, "rotate_5": 0.780000,
}
CLIENT_VARIANTS = (
    ("aspect_0.92", {"aspect": 0.92}),
    ("aspect_1.08", {"aspect": 1.08}),
    ("client_rotate_+2", {"rotate": 2.0}),
    ("client_rotate_-2", {"rotate": -2.0}),
    ("client_rotate_+5", {"rotate": 5.0}),
)
GEOMETRY_GATE_VARIANTS = ("aspect_0.92", "aspect_1.08", "client_rotate_+2", "client_rotate_-2")
GEOMETRY_ABSOLUTE_BAR = 0.850000
GEOMETRY_HARM_MARGIN = 0.030
CLAIMS = ("the_calibrated_mixture_clears_banked_and_tails",
          "the_calibrated_mixture_holds_the_frame_sweep",
          "truth_frame_residual_is_attributed",
          "the_calibrated_control_does_not_lift",
          "the_client_geometry_variants_hold")
P95_BAR = 0.900000
P99_BAR = 0.800000
ACC_P50_BAR = 0.950000
ACC_P95_BAR = 0.900000
TRUTH_BAR = 0.950000


class Compact:
    """Prepared-image geometry and float pixels kept for memory-bounded stress evaluation."""

    def __init__(self, prepared):
        self.pixels = prepared.pixels
        self.padded_size = prepared.padded_size
        self.scale_x = prepared.scale_x
        self.scale_y = prepared.scale_y


def quantiles(values):
    return {f"p{point}": float(np.percentile(values, point)) for point in QUANTILES} | {
        "max": float(np.max(values)), "min": float(np.min(values))}


def perturb(geo, dx=0.0, dy=0.0, scale=1.0, rot_deg=0.0):
    o, u, v = geo[0], geo[1], geo[2]
    a = math.radians(rot_deg)
    c, s = math.cos(a), math.sin(a)
    o2 = o + dx*u + dy*v
    u2 = scale*(c*u + s*v)
    v2 = scale*(-s*u + c*v)
    return torch.stack([o2, u2, v2])


def jitter_batch_scale(batch, generator, cells, scale):
    b = batch.shape[0]
    dx = (torch.rand(b, generator=generator)*2-1)*cells*(2.0/COLUMNS)
    dy = (torch.rand(b, generator=generator)*2-1)*cells*(2.0/ROWS)
    sx = 1.0+(torch.rand(b, generator=generator)*2-1)*scale
    sy = 1.0+(torch.rand(b, generator=generator)*2-1)*scale
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = sx
    theta[:, 0, 2] = dx
    theta[:, 1, 1] = sy
    theta[:, 1, 2] = dy
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    return F.grid_sample(batch, grid, align_corners=False, mode="bilinear", padding_mode="border")


def train_reader_mix(crops, labels, arm):
    torch.manual_seed(e.INIT_SEED)
    net = e.Reader()
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    y = torch.from_numpy(np.stack(labels).astype(np.float32))
    if arm == "control":
        y = torch.flip(y, dims=(1,))
    n = len(crops)
    for epoch in range(MIX_EPOCHS):
        generator = torch.Generator().manual_seed(e.READ_SHUFFLE_SEED)
        order = torch.randperm(n, generator=generator)
        jitter = torch.Generator().manual_seed(MIX_SEED+epoch)
        for start in range(0, n, e.BATCH):
            index = order[start:start+e.BATCH].tolist()
            batch = torch.stack([crops[i].float() for i in index])
            choice = torch.rand(1, generator=jitter).item()
            cells, scale = MIX[0] if choice < 0.5 else MIX[1]
            batch = jitter_batch_scale(batch, jitter, cells, scale)
            mean = batch.mean(dim=(2, 3), keepdim=True)
            deviation = batch.std(dim=(2, 3), keepdim=True)+1e-3
            x = (batch-mean)/deviation
            optimiser.zero_grad()
            logits = net(x)
            loss = F.binary_cross_entropy_with_logits(logits, y[index])
            loss.backward()
            optimiser.step()
    net.eval()
    return net


def score_detail(rows, logits, threshold=0.0):
    pooled_pairs = []
    board_f1 = []
    pooled_client = {name: [] for name in CLIENTS}
    per_client_f1 = {name: [] for name in CLIENTS}
    per_client_acc = {name: [] for name in CLIENTS}
    score_pairs = {name: [] for name in CLIENTS}
    for row, logit in zip(rows, logits):
        visible = row["visible"]
        truth = row["truth"][visible]
        predicted = (logit[visible] > threshold)
        pair = (truth, predicted)
        pooled_pairs.append(pair)
        pooled_client[row["client"]].append(pair)
        board_f1.append(float(f1(row["truth"], (logit > threshold) & visible)))
        per_client_f1[row["client"]].append(board_f1[-1])
        per_client_acc[row["client"]].append(float((truth == predicted).mean()))
        score_pairs[row["client"]].append((logit[visible].ravel(), row["truth"][visible].ravel()))
    aucs = {name: (None if not score_pairs[name] else e.auroc(
        np.concatenate([value for value, _ in score_pairs[name]]),
        np.concatenate([truth for _, truth in score_pairs[name]]))) for name in CLIENTS}
    return {
        "pooled": e.pooled_f1(pooled_pairs), "board_median": e.median(board_f1),
        "board_f1_quantiles": quantiles(board_f1),
        "client_median": {name: e.median(per_client_f1[name]) for name in CLIENTS},
        "client_pooled": {name: e.pooled_f1(pooled_client[name]) for name in CLIENTS},
        "client_auroc": aucs,
        "client_f1_quantiles": {name: quantiles(per_client_f1[name]) for name in CLIENTS},
        "client_accuracy_quantiles": {name: quantiles(per_client_acc[name]) for name in CLIENTS},
        "board_f1": board_f1,
    }


def truth_decomposition(rows, logits):
    occ, emp = [], []
    tp = fn = fp = tn = 0
    per_client = {name: {"occ": [], "emp": [], "tp": 0, "fn": 0, "fp": 0, "tn": 0}
                  for name in CLIENTS}
    for k, row in enumerate(rows):
        visible = row["visible"]
        truth = row["truth"][visible] > 0.5
        s = logits[k][visible].astype(np.float64)
        occ.append(s[truth])
        emp.append(s[~truth])
        hit = (s > 0) & truth
        miss = (s <= 0) & truth
        false = (s > 0) & ~truth
        true_negative = (s <= 0) & ~truth
        tp += int(hit.sum()); fn += int(miss.sum())
        fp += int(false.sum()); tn += int(true_negative.sum())
        c = per_client[row["client"]]
        c["occ"].append(s[truth]); c["emp"].append(s[~truth])
        c["tp"] += int(hit.sum()); c["fn"] += int(miss.sum())
        c["fp"] += int(false.sum()); c["tn"] += int(true_negative.sum())
    occ = np.concatenate(occ)
    emp = np.concatenate(emp)
    scores = np.concatenate([logits[k][row["visible"]].astype(np.float64) for k, row in enumerate(rows)])
    labels = np.concatenate([(row["truth"][row["visible"]] > 0.5).astype(np.float64) for row in rows])
    best_f1, best_threshold = e.best_sweep(scores, labels)
    f1_zero = float(e.f1(labels.astype(bool), scores > 0))
    auc = e.auroc(scores, labels)
    gap_total = 1.0-f1_zero
    gap_threshold = float(best_f1-f1_zero)
    gap_scoring = float(1.0-best_f1)
    f1_no_fp = 2*tp/(2*tp+fn) if (2*tp+fn) > 0 else 0.0
    f1_no_fn = 2*tp/(2*tp+fp) if (2*tp+fp) > 0 else 0.0
    client_detail = {}
    for name in CLIENTS:
        c = per_client[name]
        o = np.concatenate(c["occ"]); em = np.concatenate(c["emp"])
        client_detail[name] = {
            "tp": c["tp"], "fn": c["fn"], "fp": c["fp"], "tn": c["tn"],
            "occupied_cells": int(o.size), "empty_cells": int(em.size),
            "occupied_mean_logit": float(o.mean()), "occupied_median_logit": float(np.median(o)),
            "occupied_p1": float(np.percentile(o, 1)), "occupied_p5": float(np.percentile(o, 5)),
            "occupied_neg_frac": float((o <= 0).mean()),
            "empty_mean_logit": float(em.mean()), "empty_p95": float(np.percentile(em, 95)),
            "empty_p99": float(np.percentile(em, 99)), "empty_pos_frac": float((em > 0).mean()),
        }
    return {
        "f1_at_0": f1_zero, "best_swept_f1": float(best_f1),
        "best_threshold": float(best_threshold), "auroc": float(auc),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "visible_cells": int(tp+fn+fp+tn),
        "occupied_prevalence": float(labels.mean()),
        "occupied_mean_logit": float(occ.mean()), "occupied_median_logit": float(np.median(occ)),
        "occupied_p1": float(np.percentile(occ, 1)), "occupied_p5": float(np.percentile(occ, 5)),
        "occupied_neg_frac": float((occ <= 0).mean()),
        "empty_mean_logit": float(emp.mean()), "empty_p95": float(np.percentile(emp, 95)),
        "empty_p99": float(np.percentile(emp, 99)), "empty_pos_frac": float((emp > 0).mean()),
        "gap_total": gap_total, "gap_threshold": gap_threshold, "gap_scoring": gap_scoring,
        "f1_if_no_fp": float(f1_no_fp), "f1_if_no_fn": float(f1_no_fn),
        "fp_loss_share": float((f1_no_fp-f1_zero)/gap_total) if gap_total > 0 else 0.0,
        "fn_loss_share": float((f1_no_fn-f1_zero)/gap_total) if gap_total > 0 else 0.0,
        "dominant_component": "scoring" if gap_scoring > gap_threshold else "threshold",
        "per_client": client_detail,
    }


def decompose_identity(block):
    return bool(abs(block["gap_threshold"]+block["gap_scoring"]-block["gap_total"]) <= 1e-9
                and block["tp"]+block["fn"]+block["fp"]+block["tn"] == block["visible_cells"]
                and all(c["tp"]+c["fn"]+c["fp"]+c["tn"] == c["occupied_cells"]+c["empty_cells"]
                        for c in block["per_client"].values()))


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
    elif aggregation["the_calibrated_mixture_clears_banked_and_tails"]["met"] and \
            aggregation["the_calibrated_control_does_not_lift"]["met"]:
        if aggregation["the_calibrated_mixture_holds_the_frame_sweep"]["met"] and \
                aggregation["the_client_geometry_variants_hold"]["met"]:
            attribution = "calibrated-mixture-reader-holds-ood"
        else:
            attribution = "calibrated-mixture-clears-in-distribution-but-ood-short"
    else:
        attribution = "calibrated-mixture-fails"
    spread = {}
    for arm in ("base", "baseline", "candidate", "control", "oracle", "candidate_oracle"):
        values = [per_seed[str(block)]["totals"][arm] for block in seeds]
        spread[f"{arm}_pooled"] = {"values": values, "spread": float(max(values)-min(values))}
    return aggregation, bool(void), verdicts, attribution, spread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src" / "tetris_vision" / "example-checkpoint")
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "exp214-generalization.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())
    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    started = time.perf_counter()

    # Decision metadata; prepared images are re-rendered per seed so fit tensors never overlap them.
    decision = []
    for ci, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(e.DECISION_BOARDS):
            seed = 700000+ci*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(ci+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            prepared = prepare_image(drawn.image, max_side=read.max_side)
            with torch.no_grad():
                out = run_model(model, prepared, None)
            cells = cell_read(out, prepared)
            frame = e.lattice_dict(drawn.state.board.lattice)
            truth_geo = e.truth_geometry(prepared, frame)
            pitch_px = float(np.linalg.norm(np.array(frame["u"])))
            frozen_error = e.frame_error_cells(out["lattice"][0].detach().cpu(), truth_geo,
                                               e.factors_of(prepared), pitch_px)[0]
            decision.append({"client": client.name, "client_ref": client, "client_index": ci,
                             "index": index, "seed": seed, "truth": truth,
                             "visible": cells["visible"].numpy(),
                             "base_logits": cells["logits"].numpy(),
                             "input": e.frame_input(prepared), "truth_geo": truth_geo,
                             "pitch_px": pitch_px, "frozen_error_cells": frozen_error})
        print(f"  decision {client.name} done", flush=True)
    base_score = score_detail(decision, [row["base_logits"] for row in decision])
    frozen_errors = [row["frozen_error_cells"] for row in decision]
    frozen_frame = {
        "median_cells": e.median(frozen_errors), "quantiles": quantiles(frozen_errors),
        "per_client_median_cells": {name: e.median(
            [row["frozen_error_cells"] for row in decision if row["client"] == name])
            for name in CLIENTS},
        "per_client_quantiles": {name: quantiles(
            [row["frozen_error_cells"] for row in decision if row["client"] == name])
            for name in CLIENTS},
    }
    decision_seconds = time.perf_counter()-started
    decision_inputs = torch.stack([row["input"] for row in decision])
    print(f"  decision rows ready: base {base_score['pooled']:.9f} median "
          f"{base_score['board_median']:.9f} frozen frame {frozen_frame['median_cells']:.3f} cells",
          flush=True)

    per_seed = {}
    training = TRAIN_CLIENTS_V4
    for block in seeds:
        seed_started = time.perf_counter()
        inputs, targets, factors_list, pitches, fit_labels = [], [], [], [], []
        for ci, client in enumerate(training):
            for index in range(e.FIT_BOARDS):
                seed = 600000+e.SEED_OFFSET*block+ci*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(ci+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(drawn.image, max_side=read.max_side)
                inputs.append(e.frame_input(prepared))
                factors_list.append(e.factors_of(prepared))
                frame = e.lattice_dict(drawn.state.board.lattice)
                targets.append(e.truth_geometry(prepared, frame))
                pitches.append(float(np.linalg.norm(np.array(frame["u"]))))
                fit_labels.append(truth_grid(drawn.state))
            print(f"  seed {block} fit frame corpus {client.name} "
                  f"({time.perf_counter()-seed_started:.1f} s)", flush=True)
        inputs_t = torch.stack(inputs); targets_t = torch.stack(targets)
        factors_t = torch.stack(factors_list); pitches_t = torch.tensor(pitches)
        del inputs, targets, factors_list, pitches
        frame_net = e.train_frame(inputs_t, targets_t, factors_t, pitches_t, "learned")
        control_frame = e.train_frame(inputs_t, targets_t, factors_t, pitches_t, "control")
        fit_predicted = e.predict_frames(frame_net, inputs_t)
        fit_control = e.predict_frames(control_frame, inputs_t)
        print(f"  seed {block} frame heads trained ({time.perf_counter()-seed_started:.1f} s)", flush=True)
        del inputs_t, targets_t, factors_t, pitches_t

        learned_crops, control_crops = [], []
        for ci, client in enumerate(training):
            for index in range(e.FIT_BOARDS):
                k = ci*e.FIT_BOARDS+index
                seed = 600000+e.SEED_OFFSET*block+ci*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(ci+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(drawn.image, max_side=read.max_side)
                learned_crops.append(e.resize_rectify(prepared, fit_predicted[k]))
                control_crops.append(e.resize_rectify(prepared, fit_control[k]))
            print(f"  seed {block} fit crop corpus {client.name} "
                  f"({time.perf_counter()-seed_started:.1f} s)", flush=True)
        del fit_predicted, fit_control
        baseline_reader = e.train_reader(learned_crops, fit_labels, "reader")
        candidate_reader = train_reader_mix(learned_crops, fit_labels, "reader")
        control_reader = train_reader_mix(control_crops, fit_labels, "control")
        fit_count = len(fit_labels)
        del learned_crops, control_crops, fit_labels
        print(f"  seed {block} read heads trained ({time.perf_counter()-seed_started:.1f} s)", flush=True)

        # Re-render the 120 decision boards once per seed; compact half pixels are released after stress.
        prepared_rows = []
        decision_rows = []
        for row in decision:
            client = row["client_ref"]; ci = row["client_index"]; index = row["index"]
            seed = row["seed"]
            world = simulate(seed, ARCHETYPE_ORDER[(ci+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            prepared = prepare_image(drawn.image, max_side=read.max_side)
            prepared_rows.append(Compact(prepared))
            decision_rows.append({"client": row["client"], "truth": row["truth"],
                                  "visible": row["visible"], "truth_geo": row["truth_geo"],
                                  "prepared": prepared_rows[-1]})
        learned_frames = e.predict_frames(frame_net, decision_inputs)
        control_frames = e.predict_frames(control_frame, decision_inputs)
        learned_crops, control_crops, oracle_crops = [], [], []
        learned_errors, control_errors = [], []
        for k, row in enumerate(decision):
            prepared = prepared_rows[k]
            learned_crops.append(e.resize_rectify(prepared, learned_frames[k]))
            control_crops.append(e.resize_rectify(prepared, control_frames[k]))
            oracle_crops.append(e.resize_rectify(prepared, row["truth_geo"]))
            factors = e.factors_of(prepared)
            learned_errors.append(e.frame_error_cells(learned_frames[k], row["truth_geo"],
                                                      factors, row["pitch_px"])[0])
            control_errors.append(e.frame_error_cells(control_frames[k], row["truth_geo"],
                                                      factors, row["pitch_px"])[0])
        baseline_learned_logits = e.predict_reader(baseline_reader, learned_crops)
        baseline_oracle_logits = e.predict_reader(baseline_reader, oracle_crops)
        candidate_learned_logits = e.predict_reader(candidate_reader, learned_crops)
        candidate_oracle_logits = e.predict_reader(candidate_reader, oracle_crops)
        control_logits = e.predict_reader(control_reader, control_crops)
        baseline_repeat = e.predict_reader(baseline_reader, learned_crops)
        candidate_repeat = e.predict_reader(candidate_reader, learned_crops)
        frame_repeat = e.predict_frames(frame_net, decision_inputs)
        del learned_crops, control_crops, oracle_crops

        baseline_score = score_detail(decision, baseline_learned_logits)
        baseline_oracle_score = score_detail(decision, baseline_oracle_logits)
        candidate_score = score_detail(decision, candidate_learned_logits)
        candidate_oracle_score = score_detail(decision, candidate_oracle_logits)
        control_score = score_detail(decision, control_logits)
        decomposition = {"baseline": truth_decomposition(decision, baseline_oracle_logits),
                         "candidate": truth_decomposition(decision, candidate_oracle_logits)}
        learned_median = e.median(learned_errors)
        control_median = e.median(control_errors)
        localisation = {
            "learned_median_cells": learned_median,
            "control_median_cells": control_median,
            "frozen_median_cells": frozen_frame["median_cells"],
            "reduction_cells": float(frozen_frame["median_cells"]-learned_median),
            "learned_quantiles": quantiles(learned_errors),
            "control_quantiles": quantiles(control_errors),
            "per_client_median_cells": {name: e.median(
                [learned_errors[k] for k, row in enumerate(decision) if row["client"] == name])
                for name in CLIENTS},
            "per_client_quantiles_cells": {name: quantiles(
                [learned_errors[k] for k, row in enumerate(decision) if row["client"] == name])
                for name in CLIENTS},
            "bar_cells": FRAME_BAR_CELLS,
        }
        localisation["fourwide_clears"] = bool(
            localisation["per_client_median_cells"]["realmatch_fourwide"] <= FRAME_BAR_CELLS)
        localisation["clears"] = bool(localisation["reduction_cells"] >= FRAME_BAR_CELLS
                                      and localisation["fourwide_clears"])

        gates = {
            "base_pooled_reproduced": bool(abs(base_score["pooled"]-BASE_POOLED) <= 1e-12),
            "base_board_median_reproduced": bool(abs(base_score["board_median"]-BASE_BOARD_MEDIAN) <= 1e-9),
            "base_client_median_reproduced": bool(all(
                abs(base_score["client_median"][name]-BASE_CLIENT_MEDIAN[name]) <= 1e-9 for name in CLIENTS)),
            "decision_population_is_120_boards": bool(len(decision) == 120),
            "fit_population_is_840_boards": bool(fit_count == 840),
            "frame_is_deterministic": bool(torch.equal(learned_frames, frame_repeat)),
            "reader_is_deterministic": bool(np.array_equal(baseline_learned_logits, baseline_repeat)
                                             and np.array_equal(candidate_learned_logits, candidate_repeat)),
            "baseline_reader_reproduces_exp213": bool(
                abs(baseline_score["pooled"]-EXP213_READER_POOLED[block]) <= 1e-12
                and abs(baseline_oracle_score["pooled"]-EXP213_READER_ORACLE[block]) <= 1e-9),
        }
        candidate_claim = {
            "pooled": candidate_score["pooled"], "banked": BANKED, "bar": BAR,
            "pooled_beats_banked": bool(candidate_score["pooled"] >= BAR),
            "client_median": candidate_score["client_median"],
            "client_median_change_vs_banked": {
                name: float(candidate_score["client_median"][name]-BANKED_CLIENT_MEDIAN[name][block])
                for name in CLIENTS},
            "p95_bar": P95_BAR, "p99_bar": P99_BAR,
            "accuracy_p50_bar": ACC_P50_BAR, "accuracy_p95_bar": ACC_P95_BAR,
            "client_p95": {name: candidate_score["client_f1_quantiles"][name]["p95"] for name in CLIENTS},
            "client_p99": {name: candidate_score["client_f1_quantiles"][name]["p99"] for name in CLIENTS},
            "client_accuracy_p50": {name: candidate_score["client_accuracy_quantiles"][name]["p50"]
                                    for name in CLIENTS},
            "client_accuracy_p95": {name: candidate_score["client_accuracy_quantiles"][name]["p95"]
                                    for name in CLIENTS},
        }
        candidate_claim["no_client_p50_below_banked"] = bool(all(
            value >= -1e-12 for value in candidate_claim["client_median_change_vs_banked"].values()))
        candidate_claim["p95_clears"] = {name: bool(value >= P95_BAR)
                                         for name, value in candidate_claim["client_p95"].items()}
        candidate_claim["p99_clears"] = {name: bool(value >= P99_BAR)
                                         for name, value in candidate_claim["client_p99"].items()}
        candidate_claim["accuracy_p50_clears"] = {name: bool(value >= ACC_P50_BAR)
                                                  for name, value in candidate_claim["client_accuracy_p50"].items()}
        candidate_claim["accuracy_p95_clears"] = {name: bool(value >= ACC_P95_BAR)
                                                  for name, value in candidate_claim["client_accuracy_p95"].items()}
        candidate_claim["clears"] = bool(
            candidate_claim["pooled_beats_banked"] and candidate_claim["no_client_p50_below_banked"]
            and all(candidate_claim["p95_clears"].values()) and all(candidate_claim["p99_clears"].values())
            and all(candidate_claim["accuracy_p50_clears"].values())
            and all(candidate_claim["accuracy_p95_clears"].values()))

        # Controlled frame-stress sweep on the truth geometry; all three arms read the same crops.
        stress_scores = {"baseline": {}, "candidate": {}, "control": {}}
        stress_results = {"baseline": {}, "candidate": {}, "control": {}}
        for name, dx, dy, sc, rt in STRESS:
            crops = [e.resize_rectify(prepared_rows[k], perturb(row["truth_geo"], dx, dy, sc, rt))
                     for k, row in enumerate(decision)]
            for arm, reader in (("baseline", baseline_reader), ("candidate", candidate_reader),
                                ("control", control_reader)):
                logits = e.predict_reader(reader, crops)
                scored = score_detail(decision, logits)
                stress_scores[arm][name] = scored
                stress_results[arm][name] = {
                    "pooled": scored["pooled"], "client_pooled": scored["client_pooled"],
                    "client_median": scored["client_median"],
                    "client_p95": {n: scored["client_f1_quantiles"][n]["p95"] for n in CLIENTS},
                    "client_p99": {n: scored["client_f1_quantiles"][n]["p99"] for n in CLIENTS},
                }
            del crops
            print(f"  seed {block} stress {name} ({time.perf_counter()-seed_started:.1f} s)", flush=True)
        del prepared_rows, decision_rows
        frame_sweep = {
            "margin": MARGIN, "mild_gates": MILD_GATES,
            "conditions": {name: {
                "baseline_pooled": stress_results["baseline"][name]["pooled"],
                "candidate_pooled": stress_results["candidate"][name]["pooled"],
                "difference": float(stress_results["candidate"][name]["pooled"]
                                    - stress_results["baseline"][name]["pooled"]),
                "no_regression": bool(stress_results["candidate"][name]["pooled"]
                                      >= stress_results["baseline"][name]["pooled"]-MARGIN),
                "mild_gate": MILD_GATES.get(name),
                "mild_clears": (None if name not in MILD_GATES else bool(
                    stress_results["candidate"][name]["pooled"] >= MILD_GATES[name])),
                "client_median": stress_results["candidate"][name]["client_median"],
                "client_p95": stress_results["candidate"][name]["client_p95"],
                "client_p99": stress_results["candidate"][name]["client_p99"],
            } for name, *_ in STRESS},
        }
        baseline_mean = float(np.mean([stress_results["baseline"][name]["pooled"] for name, *_ in STRESS]))
        candidate_mean = float(np.mean([stress_results["candidate"][name]["pooled"] for name, *_ in STRESS]))
        frame_sweep["mean_baseline_pooled"] = baseline_mean
        frame_sweep["mean_candidate_pooled"] = candidate_mean
        frame_sweep["mean_difference"] = float(candidate_mean-baseline_mean)
        frame_sweep["all_no_regression"] = bool(all(
            value["no_regression"] for value in frame_sweep["conditions"].values()))
        frame_sweep["mild_clears"] = bool(all(
            value["mild_clears"] for value in frame_sweep["conditions"].values()
            if value["mild_gate"] is not None))
        frame_sweep["clears"] = bool(frame_sweep["all_no_regression"] and frame_sweep["mild_clears"])

        truth_claim = {
            "bar": TRUTH_BAR,
            "baseline_truth_pooled": baseline_oracle_score["pooled"],
            "candidate_truth_pooled": candidate_oracle_score["pooled"],
            "baseline_truth_clears": bool(baseline_oracle_score["pooled"] >= TRUTH_BAR),
            "candidate_truth_clears": bool(candidate_oracle_score["pooled"] >= TRUTH_BAR),
            "baseline_identity_ok": decompose_identity(decomposition["baseline"]),
            "candidate_identity_ok": decompose_identity(decomposition["candidate"]),
            "baseline_dominant_component": decomposition["baseline"]["dominant_component"],
            "candidate_dominant_component": decomposition["candidate"]["dominant_component"],
        }
        truth_claim["clears"] = bool(truth_claim["baseline_truth_clears"]
                                     and truth_claim["candidate_truth_clears"]
                                     and truth_claim["baseline_identity_ok"]
                                     and truth_claim["candidate_identity_ok"])

        control_claim = {
            "pooled": control_score["pooled"],
            "candidate_minus_control": float(candidate_score["pooled"]-control_score["pooled"]),
            "margin": MARGIN,
        }
        control_claim["clears"] = bool(control_claim["candidate_minus_control"] >= MARGIN)

        # s4 client-geometry variants, rendered on the same 120 boards; both frames scored.
        variant_results = {}
        for vname, kw in CLIENT_VARIANTS:
            vinputs, vrows, vprepared, vgeo, vfactors, vpitch = [], [], [], [], [], []
            for ci, client in enumerate(REAL_MATCH_CLIENTS_V4):
                if not client.held_out:
                    continue
                cc = dataclasses.replace(client, **kw)
                for index in range(e.DECISION_BOARDS):
                    seed = 700000+ci*1000+index
                    world = simulate(seed, ARCHETYPE_ORDER[(ci+index) % len(ARCHETYPE_ORDER)],
                                     queue_length=client.queue_count)
                    drawn = render_case_v4(world, cc, seed ^ 0x5EED)
                    truth = truth_grid(drawn.state)
                    prepared = prepare_image(drawn.image, max_side=read.max_side)
                    with torch.no_grad():
                        out = run_model(model, prepared, None)
                    cells = cell_read(out, prepared)
                    frame = e.lattice_dict(drawn.state.board.lattice)
                    tgeo = e.truth_geometry(prepared, frame)
                    vinputs.append(e.frame_input(prepared))
                    vprepared.append(Compact(prepared))
                    vgeo.append(tgeo)
                    vfactors.append(e.factors_of(prepared))
                    vpitch.append(float(np.linalg.norm(np.array(frame["u"]))))
                    vrows.append({"client": client.name, "truth": truth,
                                  "visible": cells["visible"].numpy()})
            vpred = e.predict_frames(frame_net, torch.stack(vinputs))
            verrors = [e.frame_error_cells(vpred[k], vgeo[k], vfactors[k], vpitch[k])[0]
                       for k in range(len(vpred))]
            vres = {"frame": {"median_cells": e.median(verrors), "quantiles": quantiles(verrors)},
                    "learned": {}, "truth": {}}
            for mode, geos in (("learned", vpred), ("truth", vgeo)):
                crops = [e.resize_rectify(vprepared[k], geos[k]) for k in range(len(vprepared))]
                for arm, reader in (("baseline", baseline_reader), ("candidate", candidate_reader),
                                    ("control", control_reader)):
                    scored = score_detail(vrows, e.predict_reader(reader, crops))
                    vres[mode][arm] = {
                        "pooled": scored["pooled"], "client_pooled": scored["client_pooled"],
                        "client_median": scored["client_median"],
                        "client_f1_quantiles": scored["client_f1_quantiles"],
                        "client_accuracy_quantiles": scored["client_accuracy_quantiles"],
                    }
                del crops
            variant_results[vname] = vres
            del vinputs, vrows, vprepared, vgeo, vfactors, vpitch, vpred, verrors
            print(f"  seed {block} variant {vname} ({time.perf_counter()-seed_started:.1f} s)", flush=True)

        geometry_claim = {"absolute_bar": GEOMETRY_ABSOLUTE_BAR,
                          "harm_margin": GEOMETRY_HARM_MARGIN, "variants": {}}
        for vname in GEOMETRY_GATE_VARIANTS:
            cand = variant_results[vname]["learned"]["candidate"]["pooled"]
            base = variant_results[vname]["learned"]["baseline"]["pooled"]
            geometry_claim["variants"][vname] = {
                "candidate_pooled": cand, "baseline_pooled": base,
                "difference": float(cand-base),
                "above_absolute": bool(cand >= GEOMETRY_ABSOLUTE_BAR),
                "no_harm": bool(cand >= base-GEOMETRY_HARM_MARGIN),
            }
        geometry_claim["diagnostic_only"] = {
            "client_rotate_+5": {
                "candidate_pooled": variant_results["client_rotate_+5"]["learned"]["candidate"]["pooled"],
                "baseline_pooled": variant_results["client_rotate_+5"]["learned"]["baseline"]["pooled"],
                "frame_median_cells": variant_results["client_rotate_+5"]["frame"]["median_cells"],
                "truth_candidate_pooled": variant_results["client_rotate_+5"]["truth"]["candidate"]["pooled"],
            }}
        geometry_claim["clears"] = bool(all(
            value["above_absolute"] and value["no_harm"]
            for value in geometry_claim["variants"].values()))

        per_seed[str(block)] = {
            "gates": gates,
            "seconds": round(time.perf_counter()-seed_started, 3),
            "totals": {"base": base_score["pooled"], "baseline": baseline_score["pooled"],
                       "candidate": candidate_score["pooled"], "control": control_score["pooled"],
                       "oracle": baseline_oracle_score["pooled"],
                       "candidate_oracle": candidate_oracle_score["pooled"]},
            "detail": {"base": base_score, "baseline": baseline_score,
                       "baseline_oracle": baseline_oracle_score,
                       "candidate": candidate_score, "candidate_oracle": candidate_oracle_score,
                       "control": control_score},
            "localisation": localisation,
            "truth_decomposition": decomposition,
            "stress": stress_results,
            "client_variants": variant_results,
            "claims": {
                "the_calibrated_mixture_clears_banked_and_tails": candidate_claim,
                "the_calibrated_mixture_holds_the_frame_sweep": frame_sweep,
                "truth_frame_residual_is_attributed": truth_claim,
                "the_calibrated_control_does_not_lift": control_claim,
                "the_client_geometry_variants_hold": geometry_claim,
            },
        }
        print(f"  seed {block}: base {base_score['pooled']:.6f} baseline {baseline_score['pooled']:.6f} "
              f"candidate {candidate_score['pooled']:.6f} control {control_score['pooled']:.6f} "
              f"baseline oracle {baseline_oracle_score['pooled']:.6f} candidate oracle "
              f"{candidate_oracle_score['pooled']:.6f} | frame {learned_median:.3f} cells | "
              f"claims {[name for name in CLAIMS if per_seed[str(block)]['claims'][name]['clears']]}",
              flush=True)

    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {
        "experiment": "EXP-214", "git": e.git_state(),
        "question": ("does a tail-calibrated mixture-jitter reader hold the EXP-213 in-distribution "
                     "bar, clear per-client p50/p95/p99 tail gates and a controlled frame-stress and "
                     "s4 client-geometry sweep, and attribute the residual truth-frame read gap on the "
                     "`120` held-out real-match boards?"),
        "void": bool(void), "verdicts": verdicts, "attribution": attribution,
        "aggregation": aggregation, "spread": spread, "seeds": per_seed,
        "seconds": round(time.perf_counter()-started, 3),
        "decision_seconds": round(decision_seconds, 3),
        "bar": {
            "seeds": list(SEEDS), "margin": MARGIN, "banked": BANKED, "pooled_bar": BAR,
            "banked_client_median": {name: list(values) for name, values in BANKED_CLIENT_MEDIAN.items()},
            "p95_bar": P95_BAR, "p99_bar": P99_BAR,
            "accuracy_p50_bar": ACC_P50_BAR, "accuracy_p95_bar": ACC_P95_BAR,
            "truth_bar": TRUTH_BAR,
            "mild_stress_gates": MILD_GATES,
            "geometry_absolute_bar": GEOMETRY_ABSOLUTE_BAR,
            "geometry_harm_margin": GEOMETRY_HARM_MARGIN,
            "baseline": "the EXP-213 frame-jitter reader (`0.5` cell, `0.03` pitch scale, `16` epochs, "
                        "seed `213000`), reproduced exactly by its own gate",
            "candidate": "the calibrated-mixture reader: half batches `0.5` cell/`0.03` pitch and half "
                         "`0.75` cell/`0.05` pitch, `24` epochs, seed `216000`",
            "control": "the same calibrated-mixture trainer on crops rectified at the permuted frame "
                       "targets (seed `211999`) with flipped labels",
            "frames": "EXP-213 frame heads unchanged (per-image per-channel standardised `192 x 216`, "
                      "`60` epochs, learned and permuted control)",
            "threshold": "shipped `logit > 0` at the predicted or truth frame; no inference jitter",
            "calibration_source": "seed-1 diagnostic measured learned-frame error p95 `0.447307`, max "
                                  "`0.493295` cells; the wider mixture component `0.75` cell covers that "
                                  "tail plus margin; no per-client or per-layout constant",
            "resolution": e.RESOLUTION,
        },
        "stress_conditions": [{"name": name, "dx_cell": dx, "dy_cell": dy, "scale": sc,
                               "rotate_deg": rt} for name, dx, dy, sc, rt in STRESS],
        "population": {"fit_clients": [client.name for client in training],
                       "fit_boards_per_client": e.FIT_BOARDS,
                       "fit_boards": len(training)*e.FIT_BOARDS,
                       "decision_clients": list(CLIENTS),
                       "decision_boards": len(decision), "seeds": list(seeds)},
        "frozen_frame": frozen_frame,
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
