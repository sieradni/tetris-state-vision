"""EXP-220: confidence-selected dual frame heads with separate readers.

EXP-219 closed the teacher-anchored single-student line: the rotation-augmented student closes the
rotation gap in every seed while the clean population and the geometry variants stay refused.  The
repeated failure of a single augmented head is clean and aspect precision; the clean head and the
rotation-augmented head are specialist arms, and EXP-218's learned gate under-routed large
rotations while its shared paired-crop reader diluted the clean read.

Mechanism (`confidence-dual`), fixed before the run: reproduce two specialist arms exactly - the
unchanged EXP-212 clean frame head with the EXP-214 calibrated-mixture reader (`baseline`), and the
EXP-215 rotation-augmented frame head (rotation uniform in `[-8, 8]` degrees, seed `215000 + epoch`)
with the EXP-214 calibrated-mixture reader trained on its own fit crops (`rotated`).  Each reader is
trained on its own arm's `840` fit crops only.  At inference on every board (clean and every client
variant), both arms predict their frame and read, and the candidate selects one arm per board by the
reader's own confidence: `score = mean |logit|` over the board's visible cells, choose the rotated
arm iff `score_rotated > score_baseline`, else the baseline arm.  No gate is trained, each reader is
reproduced exactly, inference resamples nothing, and no router, per-client rule, palette list or
layout constant enters the candidate.  Control selects the opposite arm (`score_rotated <=
score_baseline` chooses rotated, else baseline).  The selected arm's frame error is the candidate
frame error on clean boards.  Architecture, `60` frame epochs, `24` reader epochs, populations,
`logit > 0` and the stress sweep are unchanged from EXP-214/EXP-215.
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
EXP215_CANDIDATE = {0: 0.9157303370786516, 1: 0.9149408284023668, 2: 0.9214125839343447}
EXP215_TRUTH = {0: 0.9647331786542923, 1: 0.9603948760136327, 2: 0.9692470837751855}
QUANTILES = (50, 90, 95, 99)
FRAME_BAR_CELLS = 0.50
P95_BAR = 0.900000
P99_BAR = 0.800000
ACC_P50_BAR = 0.950000
ACC_P95_BAR = 0.900000
TRUTH_BAR = 0.950000
GEOMETRY_ABSOLUTE_BAR = 0.850000
GEOMETRY_HARM_MARGIN = 0.030
ROTATION_DEG = 8.0
AUG_SEED = 215000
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
CLAIMS = ("the_confidence_dual_head_closes_the_rotation_gap",
          "the_clean_population_is_kept",
          "the_geometry_variants_hold",
          "the_control_does_not_lift",
          "the_frame_error_is_kept_on_clean_boards")
SELECTOR = "mean_abs_logit_over_visible_cells"
RESOLUTION = {"tool": "tools/power_check.py --sd 0.20 --bar 0.020",
              "cases_at_bar": 787, "mde_at_120": 0.051200}
KILL = {"clean_pooled_below": BAR, "rotate_plus5_below": 0.800000,
        "clean_frame_median_above": 0.500000, "control_gap_below": MARGIN}


def rotate_batch(inputs, targets, padded, angles_deg):
    """Rotate each frame input about its padded-image centre; transform its lattice target."""
    b = inputs.shape[0]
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
    inverse = torch.linalg.inv(matrix)
    theta = torch.zeros(b, 2, 3, dtype=torch.float32)
    theta[:, :, :2] = inverse
    grid = F.affine_grid(theta, inputs.shape, align_corners=False)
    warped = F.grid_sample(inputs, grid, align_corners=False, mode="bilinear", padding_mode="border")
    relative = targets.clone()
    relative[:, 0, :] -= 0.5
    moved = torch.einsum("bij,bkj->bki", matrix, relative)
    moved[:, 0, :] += 0.5
    return warped, moved


def train_frame_aug(inputs, targets, factors, pitches, padded):
    """The EXP-215 frame trainer with label-preserving rotation augmentation of input and target."""
    torch.manual_seed(e.INIT_SEED)
    net = e.FrameNet()
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=e.FRAME_EPOCHS)
    n = len(inputs)
    for epoch in range(e.FRAME_EPOCHS):
        generator = torch.Generator().manual_seed(e.FRAME_SHUFFLE_SEED+epoch)
        order = torch.randperm(n, generator=generator)
        angle_generator = torch.Generator().manual_seed(AUG_SEED+epoch)
        for start in range(0, n, e.BATCH):
            index = order[start:start+e.BATCH].tolist()
            count = len(index)
            angles = (torch.rand(count, generator=angle_generator)*2-1)*ROTATION_DEG
            batch, target = rotate_batch(inputs[index].float(), targets[index].float(),
                                         padded[index].float(), angles)
            optimiser.zero_grad()
            out = net(batch)
            error = ((out-target)*factors[index][:, None, :]).norm(dim=-1)/pitches[index][:, None]
            loss = error.mean()
            loss.backward()
            optimiser.step()
        schedule.step()
    net.eval()
    return net


def confidence(logits, visible):
    """The pre-registered selector score: mean absolute logit over a board's visible cells."""
    return [float(np.abs(logits[k][visible[k]]).mean()) for k in range(len(logits))]


def select_arms(baseline_logits, rotated_logits, visible):
    """Return candidate and control selections plus the confidence scores."""
    baseline_score = confidence(baseline_logits, visible)
    rotated_score = confidence(rotated_logits, visible)
    candidate_rotated = np.array([rotated_score[k] > baseline_score[k]
                                  for k in range(len(baseline_score))], dtype=bool)
    control_rotated = ~candidate_rotated
    def pick(selection):
        out = np.empty_like(baseline_logits)
        for k in range(len(selection)):
            out[k] = rotated_logits[k] if selection[k] else baseline_logits[k]
        return out
    return {
        "baseline_score": baseline_score, "rotated_score": rotated_score,
        "candidate_rotated": candidate_rotated, "control_rotated": control_rotated,
        "candidate_logits": pick(candidate_rotated), "control_logits": pick(control_rotated),
    }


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
    elif aggregation["the_confidence_dual_head_closes_the_rotation_gap"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        if aggregation["the_clean_population_is_kept"]["met"] and \
                aggregation["the_geometry_variants_hold"]["met"] and \
                aggregation["the_frame_error_is_kept_on_clean_boards"]["met"]:
            attribution = "confidence-dual-selection-closes-rotation-gap"
        else:
            attribution = "confidence-dual-selection-gap-closed-clean-short"
    elif aggregation["the_control_does_not_lift"]["met"] and \
            aggregation["the_clean_population_is_kept"]["met"]:
        attribution = "confidence-dual-selection-no-rotation-gain"
    else:
        attribution = "confidence-dual-selection-fails"
    spread = {}
    for arm in ("base", "baseline", "rotated", "candidate", "control",
                "baseline_oracle", "rotated_oracle", "oracle_selector"):
        values = [per_seed[str(block)]["totals"][arm] for block in seeds]
        spread[f"{arm}_pooled"] = {"values": values, "spread": float(max(values)-min(values))}
    return aggregation, bool(void), verdicts, attribution, spread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src" / "tetris_vision" / "example-checkpoint")
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "exp220-confidence-dual.json")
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
        rotated_frame = train_frame_aug(inputs_t, targets_t, factors_t, pitches_t, padded_t)
        fit_baseline = e.predict_frames(baseline_frame, inputs_t)
        fit_rotated = e.predict_frames(rotated_frame, inputs_t)
        print(f"  seed {block} frame heads trained ({time.perf_counter()-seed_started:.1f} s)",
              flush=True)
        del inputs_t, targets_t, factors_t, pitches_t, padded_t

        baseline_crops, rotated_crops = [], []
        for ci, client in enumerate(training):
            for index in range(e.FIT_BOARDS):
                k = ci*e.FIT_BOARDS+index
                seed = 600000+e.SEED_OFFSET*block+ci*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(ci+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(drawn.image, max_side=read.max_side)
                baseline_crops.append(e.resize_rectify(prepared, fit_baseline[k]))
                rotated_crops.append(e.resize_rectify(prepared, fit_rotated[k]))
            print(f"  seed {block} fit crop corpus {client.name} "
                  f"({time.perf_counter()-seed_started:.1f} s)", flush=True)
        del fit_baseline, fit_rotated
        baseline_reader = g.train_reader_mix(baseline_crops, fit_labels, "reader")
        rotated_reader = g.train_reader_mix(rotated_crops, fit_labels, "reader")
        fit_count = len(fit_labels)
        del baseline_crops, rotated_crops, fit_labels
        print(f"  seed {block} read heads trained ({time.perf_counter()-seed_started:.1f} s)",
              flush=True)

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
        baseline_frames = e.predict_frames(baseline_frame, decision_inputs)
        rotated_frames = e.predict_frames(rotated_frame, decision_inputs)
        baseline_crops, rotated_crops, oracle_crops = [], [], []
        baseline_errors, rotated_errors = [], []
        for k, row in enumerate(decision):
            prepared = prepared_rows[k]
            baseline_crops.append(e.resize_rectify(prepared, baseline_frames[k]))
            rotated_crops.append(e.resize_rectify(prepared, rotated_frames[k]))
            oracle_crops.append(e.resize_rectify(prepared, row["truth_geo"]))
            factors = e.factors_of(prepared)
            baseline_errors.append(e.frame_error_cells(baseline_frames[k], row["truth_geo"],
                                                       factors, row["pitch_px"])[0])
            rotated_errors.append(e.frame_error_cells(rotated_frames[k], row["truth_geo"],
                                                      factors, row["pitch_px"])[0])
        baseline_logits = e.predict_reader(baseline_reader, baseline_crops)
        rotated_logits = e.predict_reader(rotated_reader, rotated_crops)
        baseline_oracle_logits = e.predict_reader(baseline_reader, oracle_crops)
        rotated_oracle_logits = e.predict_reader(rotated_reader, oracle_crops)
        baseline_repeat = e.predict_reader(baseline_reader, baseline_crops)
        rotated_repeat = e.predict_reader(rotated_reader, rotated_crops)
        baseline_frame_repeat = e.predict_frames(baseline_frame, decision_inputs)
        rotated_frame_repeat = e.predict_frames(rotated_frame, decision_inputs)
        visible = [row["visible"] for row in decision]
        selection = select_arms(baseline_logits, rotated_logits, visible)
        candidate_logits = selection["candidate_logits"]
        control_logits = selection["control_logits"]
        selected_rotated = selection["candidate_rotated"]
        candidate_errors = [rotated_errors[k] if selected_rotated[k] else baseline_errors[k]
                            for k in range(len(decision))]
        control_errors = [baseline_errors[k] if selected_rotated[k] else rotated_errors[k]
                          for k in range(len(decision))]
        del baseline_crops, rotated_crops, oracle_crops

        baseline_score = g.score_detail(decision_rows, baseline_logits)
        rotated_score = g.score_detail(decision_rows, rotated_logits)
        candidate_score = g.score_detail(decision_rows, candidate_logits)
        control_score = g.score_detail(decision_rows, control_logits)
        baseline_oracle_score = g.score_detail(decision_rows, baseline_oracle_logits)
        rotated_oracle_score = g.score_detail(decision_rows, rotated_oracle_logits)
        base_board_f1 = baseline_score["board_f1"]
        rotated_board_f1 = rotated_score["board_f1"]
        oracle_selected_logits = np.empty_like(baseline_logits)
        for k in range(len(decision)):
            oracle_selected_logits[k] = (rotated_logits[k] if rotated_board_f1[k] > base_board_f1[k]
                                         else baseline_logits[k])
        oracle_selector_score = g.score_detail(decision_rows, oracle_selected_logits)
        baseline_median = e.median(baseline_errors)
        rotated_median = e.median(rotated_errors)
        candidate_median = e.median(candidate_errors)
        control_median = e.median(control_errors)
        localisation = {
            "baseline_median_cells": baseline_median,
            "rotated_median_cells": rotated_median,
            "learned_median_cells": candidate_median,
            "control_median_cells": control_median,
            "frozen_median_cells": frozen_frame["median_cells"],
            "reduction_cells": float(frozen_frame["median_cells"]-candidate_median),
            "baseline_quantiles": g.quantiles(baseline_errors),
            "rotated_quantiles": g.quantiles(rotated_errors),
            "learned_quantiles": g.quantiles(candidate_errors),
            "control_quantiles": g.quantiles(control_errors),
            "per_client_median_cells": {name: e.median(
                [candidate_errors[k] for k, row in enumerate(decision) if row["client"] == name])
                for name in CLIENTS},
            "baseline_per_client_median_cells": {name: e.median(
                [baseline_errors[k] for k, row in enumerate(decision) if row["client"] == name])
                for name in CLIENTS},
            "rotated_per_client_median_cells": {name: e.median(
                [rotated_errors[k] for k, row in enumerate(decision) if row["client"] == name])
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
            "frame_is_deterministic": bool(torch.equal(rotated_frames, rotated_frame_repeat)
                                           and torch.equal(baseline_frames, baseline_frame_repeat)),
            "reader_is_deterministic": bool(np.array_equal(baseline_logits, baseline_repeat)
                                            and np.array_equal(rotated_logits, rotated_repeat)),
            "baseline_reproduces_exp214": bool(
                abs(baseline_score["pooled"]-EXP214_POOLED[block]) <= 1e-12
                and abs(baseline_oracle_score["pooled"]-EXP214_TRUTH[block]) <= 1e-9),
            "rotated_reproduces_exp215": bool(
                abs(rotated_score["pooled"]-EXP215_CANDIDATE[block]) <= 1e-12
                and abs(rotated_oracle_score["pooled"]-EXP215_TRUTH[block]) <= 1e-9),
        }

        selection_summary = {
            "selector": SELECTOR,
            "clean_rotated_selected_share": float(selected_rotated.mean()),
            "clean_rotated_selected_boards": int(selected_rotated.sum()),
            "clean_decision_boards": len(decision),
            "clean_baseline_confidence_median": e.median(selection["baseline_score"]),
            "clean_rotated_confidence_median": e.median(selection["rotated_score"]),
            "clean_median_abs_logit_gap": float(np.median(np.asarray(selection["rotated_score"])
                                                           - np.asarray(selection["baseline_score"]))),
            "oracle_selection_pooled": oracle_selector_score["pooled"],
            "variant_rotated_selected_share": {},
        }

        clean_claim = {
            "pooled": candidate_score["pooled"], "baseline_pooled": baseline_score["pooled"],
            "rotated_pooled": rotated_score["pooled"],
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

        # Controlled frame-stress sweep on the truth geometry for the two specialist readers.
        stress_results = {"baseline": {}, "rotated": {}}
        for name, dx, dy, sc, rt in g.STRESS:
            crops = [e.resize_rectify(prepared_rows[k], g.perturb(row["truth_geo"], dx, dy, sc, rt))
                     for k, row in enumerate(decision)]
            for arm, reader in (("baseline", baseline_reader), ("rotated", rotated_reader)):
                scored = g.score_detail(decision_rows, e.predict_reader(reader, crops))
                stress_results[arm][name] = {
                    "pooled": scored["pooled"], "client_pooled": scored["client_pooled"],
                    "client_median": scored["client_median"],
                }
            del crops
            print(f"  seed {block} stress {name} ({time.perf_counter()-seed_started:.1f} s)", flush=True)

        # s4 client-geometry variants, rendered on the same 120 boards; both arms scored.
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
                    vprepared.append(g.Compact(prepared))
                    vgeo.append(tgeo)
                    vfactors.append(e.factors_of(prepared))
                    vpitch.append(float(np.linalg.norm(np.array(frame["u"]))))
                    vrows.append({"client": client.name, "truth": truth,
                                  "visible": cells["visible"].numpy()})
            vin = torch.stack(vinputs)
            vbase = e.predict_frames(baseline_frame, vin)
            vrot = e.predict_frames(rotated_frame, vin)
            vbase_errors = [e.frame_error_cells(vbase[k], vgeo[k], vfactors[k], vpitch[k])[0]
                            for k in range(len(vbase))]
            vrot_errors = [e.frame_error_cells(vrot[k], vgeo[k], vfactors[k], vpitch[k])[0]
                           for k in range(len(vrot))]
            vbase_logits = e.predict_reader(baseline_reader,
                                            [e.resize_rectify(vprepared[k], vbase[k])
                                             for k in range(len(vprepared))])
            vrot_logits = e.predict_reader(rotated_reader,
                                           [e.resize_rectify(vprepared[k], vrot[k])
                                            for k in range(len(vprepared))])
            vvisible = [row["visible"] for row in vrows]
            vselection = select_arms(vbase_logits, vrot_logits, vvisible)
            vselected = vselection["candidate_rotated"]
            vcandidate_errors = [vrot_errors[k] if vselected[k] else vbase_errors[k]
                                 for k in range(len(vselected))]
            vcontrol_errors = [vbase_errors[k] if vselected[k] else vrot_errors[k]
                               for k in range(len(vselected))]
            vres = {
                "frame": {
                    "baseline_median_cells": e.median(vbase_errors),
                    "baseline_quantiles": g.quantiles(vbase_errors),
                    "rotated_median_cells": e.median(vrot_errors),
                    "rotated_quantiles": g.quantiles(vrot_errors),
                    "candidate_median_cells": e.median(vcandidate_errors),
                    "candidate_quantiles": g.quantiles(vcandidate_errors),
                    "control_median_cells": e.median(vcontrol_errors),
                },
                "selection": {
                    "rotated_selected_share": float(vselected.mean()),
                    "rotated_selected_boards": int(vselected.sum()),
                    "baseline_confidence_median": e.median(vselection["baseline_score"]),
                    "rotated_confidence_median": e.median(vselection["rotated_score"]),
                },
                "learned": {},
            }
            for arm, logits in (("baseline", vbase_logits), ("rotated", vrot_logits),
                                ("candidate", vselection["candidate_logits"]),
                                ("control", vselection["control_logits"])):
                scored = g.score_detail(vrows, logits)
                vres["learned"][arm] = {
                    "pooled": scored["pooled"], "client_pooled": scored["client_pooled"],
                    "client_median": scored["client_median"],
                    "client_f1_quantiles": scored["client_f1_quantiles"],
                    "client_accuracy_quantiles": scored["client_accuracy_quantiles"],
                }
            variant_results[vname] = vres
            selection_summary["variant_rotated_selected_share"][vname] = float(vselected.mean())
            del vinputs, vrows, vprepared, vgeo, vfactors, vpitch, vbase, vrot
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
                "rotated_pooled": variant_results[vname]["learned"]["rotated"]["pooled"],
                "improvement": float(cand-base),
                "candidate_frame_median_cells": frame_med,
                "baseline_frame_median_cells": base_frame_med,
                "rotated_frame_median_cells": variant_results[vname]["frame"]["rotated_median_cells"],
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
                "rotated_pooled": variant_results[vname]["learned"]["rotated"]["pooled"],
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
            "baseline_median_cells": baseline_median,
            "rotated_median_cells": rotated_median,
            "candidate_median_cells": candidate_median,
            "candidate_quantiles": g.quantiles(candidate_errors),
        }
        frame_error_claim["median_clears"] = bool(candidate_median <= CLEAN_FRAME_MEDIAN_BAR)
        frame_error_claim["no_harm"] = bool(candidate_median <= baseline_median+CLEAN_FRAME_HARM)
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
            "clean_frame_median_above": bool(candidate_median > KILL["clean_frame_median_above"]),
            "control_gap_below": bool(control_claim["candidate_minus_control"] < KILL["control_gap_below"]),
        }

        per_seed[str(block)] = {
            "gates": gates,
            "seconds": round(time.perf_counter()-seed_started, 3),
            "totals": {"base": base_score["pooled"],
                       "baseline": baseline_score["pooled"],
                       "rotated": rotated_score["pooled"],
                       "candidate": candidate_score["pooled"],
                       "control": control_score["pooled"],
                       "baseline_oracle": baseline_oracle_score["pooled"],
                       "rotated_oracle": rotated_oracle_score["pooled"],
                       "oracle_selector": oracle_selector_score["pooled"]},
            "detail": {"baseline": baseline_score, "rotated": rotated_score,
                       "candidate": candidate_score, "control": control_score,
                       "baseline_oracle": baseline_oracle_score,
                       "rotated_oracle": rotated_oracle_score},
            "localisation": localisation,
            "selection": selection_summary,
            "stress": stress_results,
            "client_variants": variant_results,
            "kill": kill_clauses,
            "claims": {
                "the_confidence_dual_head_closes_the_rotation_gap": rotation_claim,
                "the_clean_population_is_kept": clean_claim,
                "the_geometry_variants_hold": geometry_claim,
                "the_control_does_not_lift": control_claim,
                "the_frame_error_is_kept_on_clean_boards": frame_error_claim,
            },
        }
        print(f"  seed {block}: base {base_score['pooled']:.6f} baseline {baseline_score['pooled']:.6f} "
              f"rotated {rotated_score['pooled']:.6f} candidate {candidate_score['pooled']:.6f} "
              f"control {control_score['pooled']:.6f} | selected rotated "
              f"{float(selected_rotated.mean()):.3f} | frame {baseline_median:.3f} -> "
              f"{candidate_median:.3f} cells | rotate+5 "
              f"{variant_results['client_rotate_+5']['learned']['baseline']['pooled']:.6f} -> "
              f"{variant_results['client_rotate_+5']['learned']['candidate']['pooled']:.6f} | "
              f"claims {[name for name in CLAIMS if per_seed[str(block)]['claims'][name]['clears']]}",
              flush=True)

    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    kill_fired = bool(any(any(per_seed[str(block)]["kill"].values()) for block in seeds))
    report = {
        "experiment": "EXP-220", "git": e.git_state(),
        "question": ("does confidence-based per-board selection between the reproduced EXP-212 clean "
                     "frame head reader arm and the EXP-215 rotation-augmented arm, each reader trained "
                     "only on its own fit crops, keep the clean population and the other client-geometry "
                     "variants while closing the EXP-214 large-client-rotation gap on the `120` held-out "
                     "real-match boards?"),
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
            "rotation_deg": ROTATION_DEG, "aug_seed": AUG_SEED,
            "rotation_bar": ROTATION_BAR, "rotation_improvement": ROTATION_IMPROVEMENT,
            "rotation_frame_bar": ROTATION_FRAME_BAR,
            "clean_pooled_harm": CLEAN_POOLED_HARM,
            "clean_frame_median_bar": CLEAN_FRAME_MEDIAN_BAR,
            "clean_frame_harm": CLEAN_FRAME_HARM,
            "clean_frame_p95_bar": CLEAN_FRAME_P95_BAR,
            "clean_frame_p99_bar": CLEAN_FRAME_P99_BAR,
            "kill": KILL,
            "selector": SELECTOR,
            "baseline": ("the EXP-212 clean frame head feeding the EXP-214 calibrated-mixture reader "
                         "trained on its own `840` fit crops, reproduced exactly by its own gate"),
            "rotated": ("the EXP-215 rotation-augmented frame head (`[-8, 8]` degrees per training "
                        "sample, seed `215000 + epoch`) feeding the EXP-214 calibrated-mixture reader "
                        "trained on its own `840` fit crops, reproduced exactly by its own gate"),
            "candidate": ("per-board selection of the baseline or rotated arm by the larger "
                          "`mean |logit|` over the board's visible cells (`rotated` iff strictly "
                          "greater, else `baseline`), with the selected arm's frame error"),
            "control": ("the opposite-arm selection (`rotated` iff `score_rotated <= score_baseline`, "
                        "else `baseline`) over the same two arms"),
            "threshold": "shipped `logit > 0` at the selected arm's predicted frame; no inference jitter or augmentation",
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
