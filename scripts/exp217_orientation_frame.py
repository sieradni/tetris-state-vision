"""EXP-217: a separate orientation head normalises rotated inputs before the clean frame head.

EXP-215 and EXP-216 showed that training the frame head on rotated or mixture-augmented data
closes the large-client-rotation localisation gap but lowers clean and aspect precision: a single
head at fixed capacity and epochs does not hold both orientation domains.

Mechanism (`orientation-frame`), fixed before the run: a separate orientation head predicts the
correction angle that rotates the input so its lattice `u` axis is aligned with the image x axis.
The orientation head reuses the EXP-212 convolutional body with one scalar output (radians) and
is trained for `60` epochs on the same `840` fit boards by applying an extra independent rotation
uniform in `[-8, 8]` degrees to each batch sample and regressing the exact correction angle
`-(phi + r)`, where `phi` is the sample's truth lattice orientation and `r` is the extra rotation
(seed `217000 + epoch`).  At inference the predicted correction is clamped to `[-8, 8]` degrees,
the input is resampled by that angle, the unchanged EXP-212 clean frame head predicts the lattice
in the corrected frame, and the prediction is mapped back to the original frame by the inverse
affine.  The baseline is the EXP-212 frame head on the unchanged input; the control uses the same
trainer with the frame orientation labels permuted across fit boards (seed `211999`) and the same
read-label flip.  The reader, loss, epochs, schedule, fit boards, decision boards and shipped
`logit > 0` inference are unchanged; no per-client rule or palette list enters either head.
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
import exp214_generalization as g
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4, TRAIN_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, cell_read, prepare_image, run_model
from exp135_head_at_frame import ARCHETYPE_ORDER, truth_grid
from exp138_refusal_rule import json_ready

SEEDS = (0, 1, 2)
CLIENTS = e.CLIENTS
MARGIN = 0.020
BANKED = e.BANKED
BAR = e.BANKED + MARGIN
BANKED_CLIENT_MEDIAN = e.BANKED_CLIENT_MEDIAN
BASE_POOLED = e.BASE_POOLED
BASE_BOARD_MEDIAN = e.BASE_BOARD_MEDIAN
BASE_CLIENT_MEDIAN = e.BASE_CLIENT_MEDIAN
EXP214_POOLED = {0: 0.9566473988439308, 1: 0.9462444771723122, 2: 0.969402277039848}
EXP214_TRUTH = {0: 0.9580183742295615, 1: 0.9602272727272728, 2: 0.9703271028037384}
QUANTILES = (50, 90, 95, 99)
FRAME_BAR_CELLS = 0.50
P95_BAR = 0.900000
P99_BAR = 0.800000
ACC_P50_BAR = 0.950000
ACC_P95_BAR = 0.900000
TRUTH_BAR = 0.950000
GEOMETRY_ABSOLUTE_BAR = 0.850000
GEOMETRY_HARM_MARGIN = 0.030
ANGLE_DEG = 8.0
ORIENT_SEED = 217000
ROTATION_BAR = 0.850000
ROTATION_IMPROVEMENT = 0.060000
ROTATION_FRAME_BAR = 0.350000
CLEAN_POOLED_HARM = 0.020000
CLEAN_FRAME_MEDIAN_BAR = 0.350000
CLEAN_FRAME_HARM = 0.100000
CLEAN_FRAME_P95_BAR = 0.600000
CLEAN_FRAME_P99_BAR = 0.750000
CLIENT_VARIANTS = (
    ("aspect_0.92", {"aspect": 0.92}),
    ("aspect_1.08", {"aspect": 1.08}),
    ("client_rotate_+2", {"rotate": 2.0}),
    ("client_rotate_-2", {"rotate": -2.0}),
    ("client_rotate_+5", {"rotate": 5.0}),
    ("client_rotate_-5", {"rotate": -5.0}),
    ("client_rotate_+8", {"rotate": 8.0}),
)
GEOMETRY_GATE_VARIANTS = ("aspect_0.92", "aspect_1.08", "client_rotate_+2", "client_rotate_-2")
ROTATION_GAP_VARIANTS = ("client_rotate_+5", "client_rotate_-5")
CLAIMS = ("the_orientation_head_closes_the_rotation_gap",
          "the_clean_population_is_kept",
          "the_geometry_variants_hold",
          "the_control_does_not_lift",
          "the_frame_error_is_kept_on_clean_boards")
RESOLUTION = {"tool": "tools/power_check.py --sd 0.20 --bar 0.020",
              "cases_at_bar": 787, "mde_at_120": 0.051200}
KILL = {"clean_pooled_below": BAR, "rotate_plus5_below": 0.800000,
        "clean_frame_median_above": 0.500000, "control_gap_below": MARGIN}


def rotation_matrix(padded, angles_deg):
    """The padded-normalized affine that rotates content by each angle in degrees."""
    b = padded.shape[0]
    angles = angles_deg * (math.pi/180.0)
    cosine, sine = torch.cos(angles), torch.sin(angles)
    width, height = padded[:, 0], padded[:, 1]
    fit = torch.minimum(width/(width*cosine.abs()+height*sine.abs()),
                        height/(width*sine.abs()+height*cosine.abs()))
    matrix = torch.zeros(b, 2, 2, dtype=torch.float32)
    matrix[:, 0, 0] = fit*cosine
    matrix[:, 0, 1] = -fit*sine*height/width
    matrix[:, 1, 0] = fit*sine*width/height
    matrix[:, 1, 1] = fit*cosine
    return matrix


def transform_targets(targets, matrix):
    relative = targets.clone()
    relative[:, 0, :] -= 0.5
    moved = torch.einsum("bij,bkj->bki", matrix, relative)
    moved[:, 0, :] += 0.5
    return moved


def rotate_batch(inputs, targets, padded, angles_deg):
    """Rotate each frame input about its padded-image centre; transform its lattice target."""
    b = inputs.shape[0]
    matrix = rotation_matrix(padded, angles_deg)
    inverse = torch.linalg.inv(matrix)
    theta = torch.zeros(b, 2, 3, dtype=torch.float32)
    theta[:, :, :2] = inverse
    grid = F.affine_grid(theta, inputs.shape, align_corners=False)
    warped = F.grid_sample(inputs, grid, align_corners=False, mode="bilinear", padding_mode="border")
    return warped, transform_targets(targets, matrix)


class AngleNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 5, 2, 2), torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, 1, 1), torch.nn.ReLU())
        self.head = torch.nn.Sequential(torch.nn.Linear(64*12*14, 128), torch.nn.GELU(),
                                        torch.nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.body(x).flatten(1)).squeeze(1)


def train_angle_net(inputs, targets, padded, arm):
    """Train the orientation head to predict the correction angle under synthetic rotations."""
    torch.manual_seed(e.INIT_SEED)
    net = AngleNet()
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=e.FRAME_EPOCHS)
    u_px = targets[:, 1, :] * padded
    phi = torch.atan2(u_px[:, 1], u_px[:, 0])
    if arm == "control":
        generator = torch.Generator().manual_seed(e.PERMUTE_SEED)
        phi = phi[torch.randperm(len(phi), generator=generator)]
    n = len(inputs)
    for epoch in range(e.FRAME_EPOCHS):
        generator = torch.Generator().manual_seed(e.FRAME_SHUFFLE_SEED+epoch)
        order = torch.randperm(n, generator=generator)
        angle_generator = torch.Generator().manual_seed(ORIENT_SEED+epoch)
        for start in range(0, n, e.BATCH):
            index = order[start:start+e.BATCH].tolist()
            count = len(index)
            extra = (torch.rand(count, generator=angle_generator)*2-1)*ANGLE_DEG
            batch, _ = rotate_batch(inputs[index].float(), targets[index].float(),
                                    padded[index].float(), extra)
            correction = -(phi[index] + extra*(math.pi/180.0))
            optimiser.zero_grad()
            prediction = net(batch)
            loss = F.mse_loss(prediction, correction)
            loss.backward()
            optimiser.step()
        schedule.step()
    net.eval()
    return net


def oriented_frames(frame_net, angle_net, inputs, padded, chunk=32):
    """Predict a correction angle, rectify the frame input, then map the frame back."""
    outputs, angles_all = [], []
    with torch.no_grad():
        for start in range(0, len(inputs), chunk):
            chunk_inputs = inputs[start:start+chunk].float()
            chunk_padded = padded[start:start+chunk].float()
            angles = torch.clamp(angle_net(chunk_inputs)*180.0/math.pi, -ANGLE_DEG, ANGLE_DEG)
            matrix = rotation_matrix(chunk_padded, angles)
            dummy = torch.zeros(len(chunk_inputs), 3, 2, dtype=torch.float32)
            warped, _ = rotate_batch(chunk_inputs, dummy, chunk_padded, angles)
            raw = frame_net(warped)
            outputs.append(transform_targets(raw, torch.linalg.inv(matrix)))
            angles_all.append(angles)
    return torch.cat(outputs), torch.cat(angles_all)


def correction_angles(geometries, padded):
    """The correction angle in degrees that aligns each geometry's u axis with +x."""
    u_px = geometries[:, 1, :] * padded
    return -torch.atan2(u_px[:, 1], u_px[:, 0])*180.0/math.pi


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
    elif aggregation["the_orientation_head_closes_the_rotation_gap"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        if aggregation["the_clean_population_is_kept"]["met"] and \
                aggregation["the_geometry_variants_hold"]["met"] and \
                aggregation["the_frame_error_is_kept_on_clean_boards"]["met"]:
            attribution = "orientation-head-closes-rotation-gap"
        else:
            attribution = "orientation-head-gap-closed-clean-short"
    elif aggregation["the_control_does_not_lift"]["met"] and \
            aggregation["the_clean_population_is_kept"]["met"]:
        attribution = "orientation-head-no-rotation-gain"
    else:
        attribution = "orientation-head-fails"
    spread = {}
    for arm in ("base", "baseline", "candidate", "control", "baseline_oracle", "candidate_oracle"):
        values = [per_seed[str(block)]["totals"][arm] for block in seeds]
        spread[f"{arm}_pooled"] = {"values": values, "spread": float(max(values)-min(values))}
    return aggregation, bool(void), verdicts, attribution, spread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src" / "tetris_vision" / "example-checkpoint")
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "exp217-orientation-frame.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())
    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    started = time.perf_counter()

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
    base_score = g.score_detail(decision, [row["base_logits"] for row in decision])
    frozen_errors = [row["frozen_error_cells"] for row in decision]
    frozen_frame = {
        "median_cells": e.median(frozen_errors), "quantiles": g.quantiles(frozen_errors),
        "per_client_median_cells": {name: e.median(
            [row["frozen_error_cells"] for row in decision if row["client"] == name])
            for name in CLIENTS},
        "per_client_quantiles": {name: g.quantiles(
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
        inputs, targets, factors_list, pitches, padded_list, fit_labels = [], [], [], [], [], []
        for ci, client in enumerate(training):
            for index in range(e.FIT_BOARDS):
                seed = 600000+e.SEED_OFFSET*block+ci*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(ci+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(drawn.image, max_side=read.max_side)
                inputs.append(e.frame_input(prepared))
                factors_list.append(e.factors_of(prepared))
                padded_list.append(torch.tensor([prepared.padded_size[0], prepared.padded_size[1]],
                                                dtype=torch.float32))
                frame = e.lattice_dict(drawn.state.board.lattice)
                targets.append(e.truth_geometry(prepared, frame))
                pitches.append(float(np.linalg.norm(np.array(frame["u"]))))
                fit_labels.append(truth_grid(drawn.state))
            print(f"  seed {block} fit frame corpus {client.name} "
                  f"({time.perf_counter()-seed_started:.1f} s)", flush=True)
        inputs_t = torch.stack(inputs); targets_t = torch.stack(targets)
        factors_t = torch.stack(factors_list); pitches_t = torch.tensor(pitches)
        padded_t = torch.stack(padded_list)
        del inputs, targets, factors_list, pitches, padded_list
        baseline_frame = e.train_frame(inputs_t, targets_t, factors_t, pitches_t, "learned")
        angle_net = train_angle_net(inputs_t, targets_t, padded_t, "learned")
        control_angle = train_angle_net(inputs_t, targets_t, padded_t, "control")
        fit_baseline = e.predict_frames(baseline_frame, inputs_t)
        fit_predicted, fit_angles = oriented_frames(baseline_frame, angle_net, inputs_t, padded_t)
        fit_control, fit_control_angles = oriented_frames(baseline_frame, control_angle, inputs_t, padded_t)
        print(f"  seed {block} frame and orientation heads trained ({time.perf_counter()-seed_started:.1f} s)", flush=True)
        del inputs_t, targets_t, factors_t, pitches_t, padded_t, fit_angles, fit_control_angles

        baseline_crops, learned_crops, control_crops = [], [], []
        for ci, client in enumerate(training):
            for index in range(e.FIT_BOARDS):
                k = ci*e.FIT_BOARDS+index
                seed = 600000+e.SEED_OFFSET*block+ci*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(ci+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(drawn.image, max_side=read.max_side)
                baseline_crops.append(e.resize_rectify(prepared, fit_baseline[k]))
                learned_crops.append(e.resize_rectify(prepared, fit_predicted[k]))
                control_crops.append(e.resize_rectify(prepared, fit_control[k]))
            print(f"  seed {block} fit crop corpus {client.name} "
                  f"({time.perf_counter()-seed_started:.1f} s)", flush=True)
        del fit_baseline, fit_predicted, fit_control
        baseline_reader = g.train_reader_mix(baseline_crops, fit_labels, "reader")
        candidate_reader = g.train_reader_mix(learned_crops, fit_labels, "reader")
        control_reader = g.train_reader_mix(control_crops, fit_labels, "control")
        fit_count = len(fit_labels)
        del baseline_crops, learned_crops, control_crops, fit_labels
        print(f"  seed {block} read heads trained ({time.perf_counter()-seed_started:.1f} s)", flush=True)

        prepared_rows = []
        decision_rows = []
        for row in decision:
            client = row["client_ref"]; ci = row["client_index"]; index = row["index"]
            seed = row["seed"]
            world = simulate(seed, ARCHETYPE_ORDER[(ci+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            prepared = prepare_image(drawn.image, max_side=read.max_side)
            prepared_rows.append(g.Compact(prepared))
            decision_rows.append({"client": row["client"], "truth": row["truth"],
                                  "visible": row["visible"], "truth_geo": row["truth_geo"],
                                  "prepared": prepared_rows[-1]})
        decision_padded = torch.tensor([row["prepared"].padded_size for row in decision_rows],
                                       dtype=torch.float32)
        decision_truth = torch.stack([row["truth_geo"] for row in decision])
        baseline_frames = e.predict_frames(baseline_frame, decision_inputs)
        learned_frames, candidate_angles = oriented_frames(baseline_frame, angle_net,
                                                           decision_inputs, decision_padded)
        control_frames, control_angles = oriented_frames(baseline_frame, control_angle,
                                                         decision_inputs, decision_padded)
        candidate_angle_error = torch.abs(candidate_angles
                                          - correction_angles(decision_truth, decision_padded))
        baseline_crops, learned_crops, control_crops, oracle_crops = [], [], [], []
        baseline_errors, learned_errors, control_errors = [], [], []
        for k, row in enumerate(decision):
            prepared = prepared_rows[k]
            baseline_crops.append(e.resize_rectify(prepared, baseline_frames[k]))
            learned_crops.append(e.resize_rectify(prepared, learned_frames[k]))
            control_crops.append(e.resize_rectify(prepared, control_frames[k]))
            oracle_crops.append(e.resize_rectify(prepared, row["truth_geo"]))
            factors = e.factors_of(prepared)
            baseline_errors.append(e.frame_error_cells(baseline_frames[k], row["truth_geo"],
                                                       factors, row["pitch_px"])[0])
            learned_errors.append(e.frame_error_cells(learned_frames[k], row["truth_geo"],
                                                      factors, row["pitch_px"])[0])
            control_errors.append(e.frame_error_cells(control_frames[k], row["truth_geo"],
                                                      factors, row["pitch_px"])[0])
        baseline_learned_logits = e.predict_reader(baseline_reader, baseline_crops)
        candidate_learned_logits = e.predict_reader(candidate_reader, learned_crops)
        control_logits = e.predict_reader(control_reader, control_crops)
        baseline_oracle_logits = e.predict_reader(baseline_reader, oracle_crops)
        candidate_oracle_logits = e.predict_reader(candidate_reader, oracle_crops)
        baseline_repeat = e.predict_reader(baseline_reader, baseline_crops)
        candidate_repeat = e.predict_reader(candidate_reader, learned_crops)
        baseline_frame_repeat = e.predict_frames(baseline_frame, decision_inputs)
        candidate_frame_repeat, candidate_angle_repeat = oriented_frames(
            baseline_frame, angle_net, decision_inputs, decision_padded)
        del baseline_crops, learned_crops, control_crops, oracle_crops

        baseline_score = g.score_detail(decision_rows, baseline_learned_logits)
        candidate_score = g.score_detail(decision_rows, candidate_learned_logits)
        control_score = g.score_detail(decision_rows, control_logits)
        baseline_oracle_score = g.score_detail(decision_rows, baseline_oracle_logits)
        candidate_oracle_score = g.score_detail(decision_rows, candidate_oracle_logits)
        baseline_median = e.median(baseline_errors)
        learned_median = e.median(learned_errors)
        control_median = e.median(control_errors)
        localisation = {
            "baseline_median_cells": baseline_median,
            "learned_median_cells": learned_median,
            "control_median_cells": control_median,
            "frozen_median_cells": frozen_frame["median_cells"],
            "reduction_cells": float(frozen_frame["median_cells"]-learned_median),
            "baseline_quantiles": g.quantiles(baseline_errors),
            "learned_quantiles": g.quantiles(learned_errors),
            "control_quantiles": g.quantiles(control_errors),
            "per_client_median_cells": {name: e.median(
                [learned_errors[k] for k, row in enumerate(decision) if row["client"] == name])
                for name in CLIENTS},
            "baseline_per_client_median_cells": {name: e.median(
                [baseline_errors[k] for k, row in enumerate(decision) if row["client"] == name])
                for name in CLIENTS},
            "bar_cells": FRAME_BAR_CELLS,
        }

        gates = {
            "base_pooled_reproduced": bool(abs(base_score["pooled"]-BASE_POOLED) <= 1e-12),
            "base_board_median_reproduced": bool(abs(base_score["board_median"]-BASE_BOARD_MEDIAN) <= 1e-9),
            "base_client_median_reproduced": bool(all(
                abs(base_score["client_median"][name]-BASE_CLIENT_MEDIAN[name]) <= 1e-9 for name in CLIENTS)),
            "decision_population_is_120_boards": bool(len(decision) == 120),
            "fit_population_is_840_boards": bool(fit_count == 840),
            "frame_is_deterministic": bool(torch.equal(learned_frames, candidate_frame_repeat)
                                           and torch.equal(candidate_angles, candidate_angle_repeat)
                                           and torch.equal(baseline_frames, baseline_frame_repeat)),
            "reader_is_deterministic": bool(np.array_equal(baseline_learned_logits, baseline_repeat)
                                            and np.array_equal(candidate_learned_logits, candidate_repeat)),
            "baseline_reproduces_exp214": bool(
                abs(baseline_score["pooled"]-EXP214_POOLED[block]) <= 1e-12
                and abs(baseline_oracle_score["pooled"]-EXP214_TRUTH[block]) <= 1e-9),
        }

        clean_claim = {
            "pooled": candidate_score["pooled"], "baseline_pooled": baseline_score["pooled"],
            "banked": BANKED, "bar": BAR,
            "pooled_beats_banked": bool(candidate_score["pooled"] >= BAR),
            "pooled_within_harm": bool(candidate_score["pooled"]
                                       >= baseline_score["pooled"]-CLEAN_POOLED_HARM),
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
        clean_claim["no_client_p50_below_banked"] = bool(all(
            value >= -1e-12 for value in clean_claim["client_median_change_vs_banked"].values()))
        clean_claim["p95_clears"] = {name: bool(value >= P95_BAR)
                                     for name, value in clean_claim["client_p95"].items()}
        clean_claim["p99_clears"] = {name: bool(value >= P99_BAR)
                                     for name, value in clean_claim["client_p99"].items()}
        clean_claim["accuracy_p50_clears"] = {name: bool(value >= ACC_P50_BAR)
                                              for name, value in clean_claim["client_accuracy_p50"].items()}
        clean_claim["accuracy_p95_clears"] = {name: bool(value >= ACC_P95_BAR)
                                              for name, value in clean_claim["client_accuracy_p95"].items()}
        clean_claim["clears"] = bool(
            clean_claim["pooled_beats_banked"] and clean_claim["pooled_within_harm"]
            and clean_claim["no_client_p50_below_banked"]
            and all(clean_claim["p95_clears"].values()) and all(clean_claim["p99_clears"].values())
            and all(clean_claim["accuracy_p50_clears"].values())
            and all(clean_claim["accuracy_p95_clears"].values()))

        control_claim = {
            "pooled": control_score["pooled"],
            "candidate_minus_control": float(candidate_score["pooled"]-control_score["pooled"]),
            "margin": MARGIN,
        }
        control_claim["clears"] = bool(control_claim["candidate_minus_control"] >= MARGIN)

        # Controlled frame-stress sweep on the truth geometry; same crops for all three arms.
        stress_results = {"baseline": {}, "candidate": {}, "control": {}}
        for name, dx, dy, sc, rt in g.STRESS:
            crops = [e.resize_rectify(prepared_rows[k], g.perturb(row["truth_geo"], dx, dy, sc, rt))
                     for k, row in enumerate(decision)]
            for arm, reader in (("baseline", baseline_reader), ("candidate", candidate_reader),
                                ("control", control_reader)):
                scored = g.score_detail(decision_rows, e.predict_reader(reader, crops))
                stress_results[arm][name] = {
                    "pooled": scored["pooled"], "client_pooled": scored["client_pooled"],
                    "client_median": scored["client_median"],
                }
            del crops
            print(f"  seed {block} stress {name} ({time.perf_counter()-seed_started:.1f} s)", flush=True)
        frame_sweep = {
            "margin": MARGIN, "mild_gates": g.MILD_GATES,
            "conditions": {name: {
                "baseline_pooled": stress_results["baseline"][name]["pooled"],
                "candidate_pooled": stress_results["candidate"][name]["pooled"],
                "difference": float(stress_results["candidate"][name]["pooled"]
                                    - stress_results["baseline"][name]["pooled"]),
                "no_regression": bool(stress_results["candidate"][name]["pooled"]
                                      >= stress_results["baseline"][name]["pooled"]-MARGIN),
                "mild_gate": g.MILD_GATES.get(name),
                "mild_clears": (None if name not in g.MILD_GATES else bool(
                    stress_results["candidate"][name]["pooled"] >= g.MILD_GATES[name])),
            } for name, *_ in g.STRESS},
        }
        frame_sweep["all_no_regression"] = bool(all(
            value["no_regression"] for value in frame_sweep["conditions"].values()))
        frame_sweep["mild_clears_all"] = bool(all(
            value["mild_clears"] for value in frame_sweep["conditions"].values()
            if value["mild_gate"] is not None))
        frame_sweep["clears"] = bool(frame_sweep["all_no_regression"]
                                     and frame_sweep["mild_clears_all"])

        # s4 client-geometry variants, rendered on the same 120 boards; both frames scored.
        variant_results = {}
        orientation = {
            "clean_median_predicted_correction_deg": e.median(candidate_angles.tolist()),
            "clean_median_abs_error_deg": e.median(candidate_angle_error.tolist()),
            "clean_quantiles_abs_error_deg": g.quantiles(candidate_angle_error.tolist()),
            "per_variant": {},
        }
        for vname, kw in CLIENT_VARIANTS:
            vinputs, vrows, vprepared, vgeo, vfactors, vpitch, vpadded = [], [], [], [], [], [], []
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
                    vprepared.append(g.Compact(prepared))
                    vgeo.append(tgeo)
                    vfactors.append(e.factors_of(prepared))
                    vpitch.append(float(np.linalg.norm(np.array(frame["u"]))))
                    vpadded.append(torch.tensor([prepared.padded_size[0], prepared.padded_size[1]],
                                                dtype=torch.float32))
                    vrows.append({"client": client.name, "truth": truth,
                                  "visible": cells["visible"].numpy()})
            vin = torch.stack(vinputs)
            vpad = torch.stack(vpadded)
            vbase = e.predict_frames(baseline_frame, vin)
            vpred, vpred_angles = oriented_frames(baseline_frame, angle_net, vin, vpad)
            vctrl, vctrl_angles = oriented_frames(baseline_frame, control_angle, vin, vpad)
            vtruth = torch.stack(vgeo)
            vangle_error = torch.abs(vpred_angles - correction_angles(vtruth, vpad))
            vbase_errors = [e.frame_error_cells(vbase[k], vgeo[k], vfactors[k], vpitch[k])[0]
                            for k in range(len(vpred))]
            verrors = [e.frame_error_cells(vpred[k], vgeo[k], vfactors[k], vpitch[k])[0]
                       for k in range(len(vpred))]
            vctrl_errors = [e.frame_error_cells(vctrl[k], vgeo[k], vfactors[k], vpitch[k])[0]
                            for k in range(len(vpred))]
            vres = {"frame": {
                       "baseline_median_cells": e.median(vbase_errors),
                       "baseline_quantiles": g.quantiles(vbase_errors),
                       "candidate_median_cells": e.median(verrors),
                       "candidate_quantiles": g.quantiles(verrors),
                       "control_median_cells": e.median(vctrl_errors),
                   }, "learned": {}, "truth": {}}
            for mode in ("learned", "truth"):
                arm_geos = {
                    "baseline": vbase if mode == "learned" else vgeo,
                    "candidate": vpred if mode == "learned" else vgeo,
                    "control": vctrl if mode == "learned" else vgeo,
                }
                for arm, reader in (("baseline", baseline_reader), ("candidate", candidate_reader),
                                    ("control", control_reader)):
                    crops = [e.resize_rectify(vprepared[k], arm_geos[arm][k])
                             for k in range(len(vprepared))]
                    scored = g.score_detail(vrows, e.predict_reader(reader, crops))
                    vres[mode][arm] = {
                        "pooled": scored["pooled"], "client_pooled": scored["client_pooled"],
                        "client_median": scored["client_median"],
                        "client_f1_quantiles": scored["client_f1_quantiles"],
                        "client_accuracy_quantiles": scored["client_accuracy_quantiles"],
                    }
                    del crops
            variant_results[vname] = vres
            orientation["per_variant"][vname] = {
                "median_predicted_correction_deg": e.median(vpred_angles.tolist()),
                "median_abs_error_deg": e.median(vangle_error.tolist()),
                "baseline_frame_median_cells": e.median(vbase_errors),
                "candidate_frame_median_cells": e.median(verrors),
            }
            del vinputs, vrows, vprepared, vgeo, vfactors, vpitch, vpadded, vin, vpad
            del vbase, vpred, vctrl, vpred_angles, vctrl_angles, vtruth, vangle_error
            print(f"  seed {block} variant {vname} ({time.perf_counter()-seed_started:.1f} s)", flush=True)

        rotation_claim = {"bar": ROTATION_BAR, "improvement": ROTATION_IMPROVEMENT,
                          "frame_bar": ROTATION_FRAME_BAR, "variants": {}}
        for vname in ROTATION_GAP_VARIANTS:
            cand = variant_results[vname]["learned"]["candidate"]["pooled"]
            base = variant_results[vname]["learned"]["baseline"]["pooled"]
            frame_med = variant_results[vname]["frame"]["candidate_median_cells"]
            base_frame_med = variant_results[vname]["frame"]["baseline_median_cells"]
            rotation_claim["variants"][vname] = {
                "candidate_pooled": cand, "baseline_pooled": base,
                "improvement": float(cand-base),
                "candidate_frame_median_cells": frame_med,
                "baseline_frame_median_cells": base_frame_med,
                "above_bar": bool(cand >= ROTATION_BAR),
                "improves": bool(cand-base >= ROTATION_IMPROVEMENT),
                "frame_clears": bool(frame_med <= ROTATION_FRAME_BAR),
            }
        rotation_claim["clears"] = bool(all(
            value["above_bar"] and value["improves"] and value["frame_clears"]
            for value in rotation_claim["variants"].values()))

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
        geometry_claim["clears"] = bool(all(
            value["above_absolute"] and value["no_harm"]
            for value in geometry_claim["variants"].values()))

        frame_error_claim = {
            "clean_frame_median_bar": CLEAN_FRAME_MEDIAN_BAR,
            "clean_frame_harm": CLEAN_FRAME_HARM,
            "clean_frame_p95_bar": CLEAN_FRAME_P95_BAR,
            "clean_frame_p99_bar": CLEAN_FRAME_P99_BAR,
            "baseline_median_cells": baseline_median, "candidate_median_cells": learned_median,
            "candidate_quantiles": g.quantiles(learned_errors),
        }
        frame_error_claim["median_clears"] = bool(learned_median <= CLEAN_FRAME_MEDIAN_BAR)
        frame_error_claim["no_harm"] = bool(learned_median <= baseline_median+CLEAN_FRAME_HARM)
        frame_error_claim["p95_clears"] = bool(
            frame_error_claim["candidate_quantiles"]["p95"] <= CLEAN_FRAME_P95_BAR)
        frame_error_claim["p99_clears"] = bool(
            frame_error_claim["candidate_quantiles"]["p99"] <= CLEAN_FRAME_P99_BAR)
        frame_error_claim["clears"] = bool(
            frame_error_claim["median_clears"] and frame_error_claim["no_harm"]
            and frame_error_claim["p95_clears"] and frame_error_claim["p99_clears"])

        kill_clauses = {
            "clean_pooled_below": bool(candidate_score["pooled"] < KILL["clean_pooled_below"]),
            "rotate_plus5_below": bool(
                variant_results["client_rotate_+5"]["learned"]["candidate"]["pooled"]
                < KILL["rotate_plus5_below"]),
            "clean_frame_median_above": bool(learned_median > KILL["clean_frame_median_above"]),
            "control_gap_below": bool(control_claim["candidate_minus_control"] < KILL["control_gap_below"]),
        }

        per_seed[str(block)] = {
            "gates": gates,
            "seconds": round(time.perf_counter()-seed_started, 3),
            "totals": {"base": base_score["pooled"],
                       "baseline": baseline_score["pooled"],
                       "candidate": candidate_score["pooled"],
                       "control": control_score["pooled"],
                       "baseline_oracle": baseline_oracle_score["pooled"],
                       "candidate_oracle": candidate_oracle_score["pooled"]},
            "detail": {"baseline": baseline_score, "candidate": candidate_score,
                       "control": control_score,
                       "baseline_oracle": baseline_oracle_score,
                       "candidate_oracle": candidate_oracle_score},
            "localisation": localisation,
            "orientation": orientation,
            "stress": stress_results,
            "client_variants": variant_results,
            "kill": kill_clauses,
            "claims": {
                "the_orientation_head_closes_the_rotation_gap": rotation_claim,
                "the_clean_population_is_kept": clean_claim,
                "the_geometry_variants_hold": geometry_claim,
                "the_control_does_not_lift": control_claim,
                "the_frame_error_is_kept_on_clean_boards": frame_error_claim,
            },
        }
        print(f"  seed {block}: base {base_score['pooled']:.6f} baseline {baseline_score['pooled']:.6f} "
              f"candidate {candidate_score['pooled']:.6f} control {control_score['pooled']:.6f} "
              f"baseline oracle {baseline_oracle_score['pooled']:.6f} candidate oracle "
              f"{candidate_oracle_score['pooled']:.6f} | frame {baseline_median:.3f} -> "
              f"{learned_median:.3f} cells | rotate+5 "
              f"{variant_results['client_rotate_+5']['learned']['baseline']['pooled']:.6f} -> "
              f"{variant_results['client_rotate_+5']['learned']['candidate']['pooled']:.6f} | "
              f"claims {[name for name in CLAIMS if per_seed[str(block)]['claims'][name]['clears']]}",
              flush=True)

    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    kill_fired = bool(any(any(per_seed[str(block)]["kill"].values()) for block in seeds))
    report = {
        "experiment": "EXP-217", "git": e.git_state(),
        "question": ("does a separate orientation head that predicts the correction angle from synthetic "
                     "rotations and leaves the EXP-212 clean frame head unchanged close the EXP-214 "
                     "large-client-rotation localisation gap on the `120` held-out real-match boards while "
                     "keeping the clean population and the other client-geometry variants?"),
        "void": bool(void), "verdicts": verdicts, "attribution": attribution,
        "aggregation": aggregation, "spread": spread, "seeds": per_seed,
        "kill_fired": kill_fired,
        "seconds": round(time.perf_counter()-started, 3),
        "decision_seconds": round(decision_seconds, 3),
        "bar": {
            "seeds": list(SEEDS), "margin": MARGIN, "banked": BANKED, "pooled_bar": BAR,
            "banked_client_median": {name: list(values) for name, values in BANKED_CLIENT_MEDIAN.items()},
            "p95_bar": P95_BAR, "p99_bar": P99_BAR,
            "accuracy_p50_bar": ACC_P50_BAR, "accuracy_p95_bar": ACC_P95_BAR,
            "truth_bar": TRUTH_BAR,
            "geometry_absolute_bar": GEOMETRY_ABSOLUTE_BAR,
            "geometry_harm_margin": GEOMETRY_HARM_MARGIN,
            "orientation_deg": ANGLE_DEG, "orient_seed": ORIENT_SEED,
            "rotation_bar": ROTATION_BAR, "rotation_improvement": ROTATION_IMPROVEMENT,
            "rotation_frame_bar": ROTATION_FRAME_BAR,
            "clean_pooled_harm": CLEAN_POOLED_HARM,
            "clean_frame_median_bar": CLEAN_FRAME_MEDIAN_BAR,
            "clean_frame_harm": CLEAN_FRAME_HARM,
            "clean_frame_p95_bar": CLEAN_FRAME_P95_BAR,
            "clean_frame_p99_bar": CLEAN_FRAME_P99_BAR,
            "kill": KILL,
            "baseline": ("the EXP-212 frame head (no augmentation) feeding the EXP-214 "
                         "calibrated-mixture reader (`0.75`/`0.5` cell mixture, `24` epochs, seed "
                         "`216000`), reproduced exactly by its own gate"),
            "candidate": ("the separate orientation head trained on synthetic rotations uniform in "
                          "`[-8, 8]` degrees (seed `217000 + epoch`) normalising the input, then the "
                          "unchanged EXP-212 frame head and the same EXP-214 calibrated-mixture reader"),
            "control": ("the same orientation trainer with frame orientation labels permuted across "
                        "the fit boards (seed `211999`) and flipped read labels"),
            "threshold": "shipped `logit > 0` at the predicted or truth frame; no inference jitter or augmentation",
            "resolution": RESOLUTION,
        },
        "stress_conditions": [{"name": name, "dx_cell": dx, "dy_cell": dy, "scale": sc,
                               "rotate_deg": rt} for name, dx, dy, sc, rt in g.STRESS],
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
                      "aggregation": aggregation, "kill_fired": kill_fired}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
