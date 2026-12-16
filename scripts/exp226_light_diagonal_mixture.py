"""EXP-226: a light diagonal-offset mixture trainer on the wider-context whole-board reader.

EXP-225 added a quarter-weight diagonal `[0.75, 1.25]`-cell component to the EXP-224 wider-context
reader.  It closed the diagonal `(1.0, 1.0)`-cell stress shortfall in every seed (`0.664091`/
`0.667300`/`0.666940` against baseline `0.663170`/`0.669556`/`0.654781`, all inside the
`-0.020000` margin) and cleared the sweep and geometry variants in every seed, but it fell below
the `0.975000` clean bar in every seed (`0.966795`/`0.972627`/`0.956418`) and below baseline in seed
`2`, with seed `2`'s `fourtris` median `0.973913` against `1.000000`.  This experiment keeps the
EXP-224 wider reader, frame heads, crops, split, loss, `24` epochs and `logit > 0` threshold, and
makes the diagonal component lighter: half the batches keep the EXP-214 `(0.5` cell, `0.03` scale)
component, `0.375` keep the `(0.75` cell, `0.05` scale) component, and one eighth (`0.125`) draw a
diagonal offset of uniform magnitude in `[0.75, 1.0]` cells on both axes with independent random
signs and `0.05` scale, capping the magnitude at the measured `(1.0, 1.0)` stress offset.  The
baseline arm is the unchanged EXP-214 calibrated-mixture reader, reproduced exactly by its own gate.
The control uses the same wider architecture and light diagonal-offset trainer on crops rectified
at the permuted-frame control head with the labels flipped vertically.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import exp213_frame_jitter as exp213
import exp214_generalization as prev
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4, TRAIN_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, cell_read, prepare_image, run_model
from exp135_head_at_frame import ARCHETYPE_ORDER, truth_grid
from exp138_refusal_rule import json_ready

SEEDS = (0, 1, 2)
CLIENTS = exp213.CLIENTS
MIX = prev.MIX
MIX_EPOCHS = prev.MIX_EPOCHS
MIX_SEED = prev.MIX_SEED
FRAME_BAR_CELLS = prev.FRAME_BAR_CELLS
QUANTILES = prev.QUANTILES
STRESS = prev.STRESS
MILD_GATES = prev.MILD_GATES
CLIENT_VARIANTS = prev.CLIENT_VARIANTS
GEOMETRY_GATE_VARIANTS = prev.GEOMETRY_GATE_VARIANTS
GEOMETRY_ABSOLUTE_BAR = prev.GEOMETRY_ABSOLUTE_BAR
GEOMETRY_HARM_MARGIN = prev.GEOMETRY_HARM_MARGIN

EXP214_CANDIDATE_POOLED = {0: 0.9566473988439308, 1: 0.9462444771723122, 2: 0.969402277039848}
EXP214_CANDIDATE_ORACLE = {0: 0.9580183742295615, 1: 0.9602272727272728, 2: 0.9703271028037384}
CLEAN_BAR = 0.975000
TRUTH_HIGH_BAR = 0.980000
IMPROVEMENT_FLOOR = 0.020000
CONTROL_MARGIN = 0.020000
NO_HARM = 0.020000
TRUTH_DIAGNOSTIC_BAR = 0.950000
DIAGONAL_PROBABILITY = 0.125
SECOND_MIX_PROBABILITY = 0.375
DIAGONAL_MIX_LOW_CELLS = 0.75
DIAGONAL_MIX_HIGH_CELLS = 1.0
DIAGONAL_MIX_SCALE = 0.05
CLAIMS = (
    "the_light_diagonal_mixture_reader_clears_the_higher_clean_bar",
    "the_light_diagonal_mixture_reader_holds_the_client_and_sweep_populations",
    "the_light_diagonal_mixture_reader_beats_its_control",
    "the_truth_frame_residual_is_attributed",
)
KILL = (
    "if in every seed the candidate learned-frame pooled F1 is below `0.975000` and the candidate "
    "truth-frame pooled F1 is below `0.980000`, the light diagonal-offset wider-context reader "
    "ground on the calibrated-mixture pipeline is closed; if any seed clears either bar, the kill "
    "does not fire and the report states the measured cause of the remaining shortfall"
)


class WiderReader(torch.nn.Module):
    """EXP-210/214 whole-board reader plus a dilated wider-context residual branch."""

    def __init__(self):
        super().__init__()
        self.trunk = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, stride=2, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, 3, stride=2, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, stride=2, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, stride=2, padding=1), torch.nn.ReLU(),
        )
        self.base = torch.nn.Conv2d(64, 1, 1)
        self.context = torch.nn.Sequential(
            torch.nn.Conv2d(64, 64, 3, padding=2, dilation=2), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, padding=4, dilation=4), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, padding=8, dilation=8), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 1, 1),
        )
        torch.nn.init.zeros_(self.context[-1].weight)
        torch.nn.init.zeros_(self.context[-1].bias)

    def forward(self, x):
        h = self.trunk(x)
        return (self.base(h) + self.context(h))[:, 0]


def jitter_batch_diagonal(batch, generator, low_cells, high_cells, scale):
    """Resample a batch of rectified crops under diagonal-offset jitter.

    Each sample draws one magnitude uniform in `[low_cells, high_cells]` cells applied on both axes
    with independent random signs, plus independent x/y pitch scale uniform in `[1-scale, 1+scale]`.
    """
    b = batch.shape[0]
    magnitude = low_cells + torch.rand(b, generator=generator) * (high_cells - low_cells)
    sign_x = torch.randint(0, 2, (b,), generator=generator).float() * 2 - 1
    sign_y = torch.randint(0, 2, (b,), generator=generator).float() * 2 - 1
    dx = sign_x * magnitude * (2.0 / prev.COLUMNS)
    dy = sign_y * magnitude * (2.0 / prev.ROWS)
    sx = 1.0 + (torch.rand(b, generator=generator) * 2 - 1) * scale
    sy = 1.0 + (torch.rand(b, generator=generator) * 2 - 1) * scale
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = sx
    theta[:, 0, 2] = dx
    theta[:, 1, 1] = sy
    theta[:, 1, 2] = dy
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    return F.grid_sample(batch, grid, align_corners=False, mode="bilinear", padding_mode="border")


def train_reader_mix(crops, labels, arm, wide=False, diagonal=False):
    """EXP-214 calibrated-mixture trainer; `wide` swaps the reader class, `diagonal` the mixture.

    With `diagonal=False` the draw sequence is exactly EXP-214's two-component mixture, so the
    baseline arm reproduces the EXP-214 candidate to `1e-12`.  With `diagonal=True` the first `0.5`
    of batches keep the `0.5`-cell/`0.03`-scale component, the next `0.375` keep the
    `0.75`-cell/`0.05`-scale component, and the last `0.125` draw the light diagonal-offset component.
    """
    torch.manual_seed(exp213.INIT_SEED)
    net = WiderReader() if wide else exp213.Reader()
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    y = torch.from_numpy(np.stack(labels).astype(np.float32))
    if arm == "control":
        y = torch.flip(y, dims=(1,))
    n = len(crops)
    for epoch in range(MIX_EPOCHS):
        generator = torch.Generator().manual_seed(exp213.READ_SHUFFLE_SEED)
        order = torch.randperm(n, generator=generator)
        jitter = torch.Generator().manual_seed(MIX_SEED + epoch)
        for start in range(0, n, exp213.BATCH):
            index = order[start:start + exp213.BATCH].tolist()
            batch = torch.stack([crops[i].float() for i in index])
            choice = torch.rand(1, generator=jitter).item()
            if diagonal:
                if choice < 0.5:
                    batch = prev.jitter_batch_scale(batch, jitter, MIX[0][0], MIX[0][1])
                elif choice < 0.5 + SECOND_MIX_PROBABILITY:
                    batch = prev.jitter_batch_scale(batch, jitter, MIX[1][0], MIX[1][1])
                else:
                    batch = jitter_batch_diagonal(batch, jitter, DIAGONAL_MIX_LOW_CELLS,
                                                  DIAGONAL_MIX_HIGH_CELLS, DIAGONAL_MIX_SCALE)
            else:
                cells, scale = MIX[0] if choice < 0.5 else MIX[1]
                batch = prev.jitter_batch_scale(batch, jitter, cells, scale)
            mean = batch.mean(dim=(2, 3), keepdim=True)
            deviation = batch.std(dim=(2, 3), keepdim=True) + 1e-3
            x = (batch - mean) / deviation
            optimiser.zero_grad()
            logits = net(x)
            loss = F.binary_cross_entropy_with_logits(logits, y[index])
            loss.backward()
            optimiser.step()
    net.eval()
    return net


def summarise(per_seed, seeds):
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in CLAIMS}
    for name in CLAIMS:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = bool(not all(all(per_seed[str(block)]["gates"].values()) for block in seeds))
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in CLAIMS}
    kill_per_seed = {}
    for block in seeds:
        b = per_seed[str(block)]["totals"]
        kill_per_seed[str(block)] = bool(
            b["candidate"] < CLEAN_BAR and b["candidate_oracle"] < TRUTH_HIGH_BAR)
    kill_fires = bool(void is False and all(kill_per_seed.values()))
    if void:
        attribution = "void"
    elif kill_fires:
        attribution = "light-diagonal-mixture-fails"
    elif aggregation["the_light_diagonal_mixture_reader_clears_the_higher_clean_bar"]["met"] and \
            aggregation["the_light_diagonal_mixture_reader_beats_its_control"]["met"]:
        if aggregation["the_light_diagonal_mixture_reader_holds_the_client_and_sweep_populations"]["met"]:
            attribution = "light-diagonal-mixture-reader-clears"
        else:
            attribution = "light-diagonal-mixture-lifts-but-ood-short"
    else:
        attribution = "light-diagonal-mixture-subfloor-or-mixed"
    spread = {}
    for arm in ("base", "baseline", "candidate", "control", "oracle", "candidate_oracle"):
        values = [per_seed[str(block)]["totals"][arm] for block in seeds]
        spread[f"{arm}_pooled"] = {"values": values, "spread": float(max(values) - min(values))}
    return aggregation, void, verdicts, attribution, kill_fires, kill_per_seed, spread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src" / "tetris_vision" / "example-checkpoint")
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "exp226-light-diagonal-mixture.json")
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
        for index in range(exp213.DECISION_BOARDS):
            seed = 700000 + ci * 1000 + index
            world = simulate(seed, ARCHETYPE_ORDER[(ci + index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            prepared = prepare_image(drawn.image, max_side=read.max_side)
            with torch.no_grad():
                out = run_model(model, prepared, None)
            cells = cell_read(out, prepared)
            frame = exp213.lattice_dict(drawn.state.board.lattice)
            truth_geo = exp213.truth_geometry(prepared, frame)
            pitch_px = float(np.linalg.norm(np.array(frame["u"])))
            frozen_error = exp213.frame_error_cells(
                out["lattice"][0].detach().cpu(), truth_geo, exp213.factors_of(prepared), pitch_px)[0]
            decision.append({"client": client.name, "client_ref": client, "client_index": ci,
                             "index": index, "seed": seed, "truth": truth,
                             "visible": cells["visible"].numpy(),
                             "base_logits": cells["logits"].numpy(),
                             "input": exp213.frame_input(prepared), "truth_geo": truth_geo,
                             "pitch_px": pitch_px, "frozen_error_cells": frozen_error})
        print(f"  decision {client.name} done", flush=True)
    base_score = prev.score_detail(decision, [row["base_logits"] for row in decision])
    frozen_errors = [row["frozen_error_cells"] for row in decision]
    frozen_frame = {
        "median_cells": exp213.median(frozen_errors), "quantiles": prev.quantiles(frozen_errors),
        "per_client_median_cells": {name: exp213.median(
            [row["frozen_error_cells"] for row in decision if row["client"] == name])
            for name in CLIENTS},
        "per_client_quantiles": {name: prev.quantiles(
            [row["frozen_error_cells"] for row in decision if row["client"] == name])
            for name in CLIENTS},
    }
    decision_seconds = time.perf_counter() - started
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
            for index in range(exp213.FIT_BOARDS):
                seed = 600000 + exp213.SEED_OFFSET * block + ci * 1000 + index
                world = simulate(seed, ARCHETYPE_ORDER[(ci + index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(drawn.image, max_side=read.max_side)
                inputs.append(exp213.frame_input(prepared))
                factors_list.append(exp213.factors_of(prepared))
                frame = exp213.lattice_dict(drawn.state.board.lattice)
                targets.append(exp213.truth_geometry(prepared, frame))
                pitches.append(float(np.linalg.norm(np.array(frame["u"]))))
                fit_labels.append(truth_grid(drawn.state))
            print(f"  seed {block} fit frame corpus {client.name} "
                  f"({time.perf_counter() - seed_started:.1f} s)", flush=True)
        inputs_t = torch.stack(inputs)
        targets_t = torch.stack(targets)
        factors_t = torch.stack(factors_list)
        pitches_t = torch.tensor(pitches)
        del inputs, targets, factors_list, pitches
        frame_net = exp213.train_frame(inputs_t, targets_t, factors_t, pitches_t, "learned")
        control_frame = exp213.train_frame(inputs_t, targets_t, factors_t, pitches_t, "control")
        fit_predicted = exp213.predict_frames(frame_net, inputs_t)
        fit_control = exp213.predict_frames(control_frame, inputs_t)
        print(f"  seed {block} frame heads trained ({time.perf_counter() - seed_started:.1f} s)",
              flush=True)
        del inputs_t, targets_t, factors_t, pitches_t

        learned_crops, control_crops = [], []
        for ci, client in enumerate(training):
            for index in range(exp213.FIT_BOARDS):
                k = ci * exp213.FIT_BOARDS + index
                seed = 600000 + exp213.SEED_OFFSET * block + ci * 1000 + index
                world = simulate(seed, ARCHETYPE_ORDER[(ci + index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(drawn.image, max_side=read.max_side)
                learned_crops.append(exp213.resize_rectify(prepared, fit_predicted[k]))
                control_crops.append(exp213.resize_rectify(prepared, fit_control[k]))
            print(f"  seed {block} fit crop corpus {client.name} "
                  f"({time.perf_counter() - seed_started:.1f} s)", flush=True)
        del fit_predicted, fit_control
        baseline_reader = train_reader_mix(learned_crops, fit_labels, "reader", wide=False,
                                           diagonal=False)
        candidate_reader = train_reader_mix(learned_crops, fit_labels, "reader", wide=True,
                                            diagonal=True)
        control_reader = train_reader_mix(control_crops, fit_labels, "control", wide=True,
                                          diagonal=True)
        fit_count = len(fit_labels)
        baseline_parameters = int(sum(p.numel() for p in baseline_reader.parameters()))
        candidate_parameters = int(sum(p.numel() for p in candidate_reader.parameters()))
        control_parameters = int(sum(p.numel() for p in control_reader.parameters()))
        del learned_crops, control_crops, fit_labels
        print(f"  seed {block} read heads trained ({time.perf_counter() - seed_started:.1f} s) "
              f"params baseline {baseline_parameters} candidate {candidate_parameters} "
              f"control {control_parameters}", flush=True)

        # Re-render the 120 decision boards once per seed; compact pixels are released after stress.
        prepared_rows = []
        decision_rows = []
        for row in decision:
            client = row["client_ref"]
            ci = row["client_index"]
            index = row["index"]
            seed = row["seed"]
            world = simulate(seed, ARCHETYPE_ORDER[(ci + index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            prepared = prepare_image(drawn.image, max_side=read.max_side)
            prepared_rows.append(prev.Compact(prepared))
            decision_rows.append({"client": row["client"], "truth": row["truth"],
                                  "visible": row["visible"], "truth_geo": row["truth_geo"],
                                  "prepared": prepared_rows[-1]})
        learned_frames = exp213.predict_frames(frame_net, decision_inputs)
        control_frames = exp213.predict_frames(control_frame, decision_inputs)
        learned_crops, control_crops, oracle_crops = [], [], []
        learned_errors, control_errors = [], []
        for k, row in enumerate(decision):
            prepared = prepared_rows[k]
            learned_crops.append(exp213.resize_rectify(prepared, learned_frames[k]))
            control_crops.append(exp213.resize_rectify(prepared, control_frames[k]))
            oracle_crops.append(exp213.resize_rectify(prepared, row["truth_geo"]))
            factors = exp213.factors_of(prepared)
            learned_errors.append(exp213.frame_error_cells(
                learned_frames[k], row["truth_geo"], factors, row["pitch_px"])[0])
            control_errors.append(exp213.frame_error_cells(
                control_frames[k], row["truth_geo"], factors, row["pitch_px"])[0])
        baseline_learned_logits = exp213.predict_reader(baseline_reader, learned_crops)
        baseline_oracle_logits = exp213.predict_reader(baseline_reader, oracle_crops)
        candidate_learned_logits = exp213.predict_reader(candidate_reader, learned_crops)
        candidate_oracle_logits = exp213.predict_reader(candidate_reader, oracle_crops)
        control_logits = exp213.predict_reader(control_reader, control_crops)
        baseline_repeat = exp213.predict_reader(baseline_reader, learned_crops)
        candidate_repeat = exp213.predict_reader(candidate_reader, learned_crops)
        control_repeat = exp213.predict_reader(control_reader, control_crops)
        frame_repeat = exp213.predict_frames(frame_net, decision_inputs)
        del learned_crops, control_crops, oracle_crops

        baseline_score = prev.score_detail(decision, baseline_learned_logits)
        baseline_oracle_score = prev.score_detail(decision, baseline_oracle_logits)
        candidate_score = prev.score_detail(decision, candidate_learned_logits)
        candidate_oracle_score = prev.score_detail(decision, candidate_oracle_logits)
        control_score = prev.score_detail(decision, control_logits)
        decomposition = {"baseline": prev.truth_decomposition(decision, baseline_oracle_logits),
                         "candidate": prev.truth_decomposition(decision, candidate_oracle_logits)}
        learned_median = exp213.median(learned_errors)
        control_median = exp213.median(control_errors)
        localisation = {
            "learned_median_cells": learned_median,
            "control_median_cells": control_median,
            "frozen_median_cells": frozen_frame["median_cells"],
            "reduction_cells": float(frozen_frame["median_cells"] - learned_median),
            "learned_quantiles": prev.quantiles(learned_errors),
            "control_quantiles": prev.quantiles(control_errors),
            "per_client_median_cells": {name: exp213.median(
                [learned_errors[k] for k, row in enumerate(decision) if row["client"] == name])
                for name in CLIENTS},
            "per_client_quantiles_cells": {name: prev.quantiles(
                [learned_errors[k] for k, row in enumerate(decision) if row["client"] == name])
                for name in CLIENTS},
            "bar_cells": FRAME_BAR_CELLS,
        }
        localisation["fourwide_clears"] = bool(
            localisation["per_client_median_cells"]["realmatch_fourwide"] <= FRAME_BAR_CELLS)
        localisation["clears"] = bool(
            localisation["reduction_cells"] >= FRAME_BAR_CELLS
            and localisation["fourwide_clears"])

        gates = {
            "base_pooled_reproduced": bool(abs(base_score["pooled"] - prev.e.BASE_POOLED) <= 1e-12),
            "base_board_median_reproduced": bool(
                abs(base_score["board_median"] - prev.e.BASE_BOARD_MEDIAN) <= 1e-9),
            "base_client_median_reproduced": bool(all(
                abs(base_score["client_median"][name] - prev.e.BASE_CLIENT_MEDIAN[name]) <= 1e-9
                for name in CLIENTS)),
            "decision_population_is_120_boards": bool(len(decision) == 120),
            "fit_population_is_840_boards": bool(fit_count == 840),
            "frame_is_deterministic": bool(torch.equal(learned_frames, frame_repeat)),
            "reader_is_deterministic": bool(
                np.array_equal(baseline_learned_logits, baseline_repeat)
                and np.array_equal(candidate_learned_logits, candidate_repeat)
                and np.array_equal(control_logits, control_repeat)),
            "baseline_reader_reproduces_exp214": bool(
                abs(baseline_score["pooled"] - EXP214_CANDIDATE_POOLED[block]) <= 1e-12
                and abs(baseline_oracle_score["pooled"] - EXP214_CANDIDATE_ORACLE[block]) <= 1e-9),
            "control_is_matched_wider_reader": bool(
                control_parameters == candidate_parameters
                and baseline_parameters == 60577 and candidate_parameters == 171426),
        }

        candidate_claim = {
            "pooled": candidate_score["pooled"],
            "baseline_pooled": baseline_score["pooled"],
            "difference": float(candidate_score["pooled"] - baseline_score["pooled"]),
            "bar": CLEAN_BAR,
            "clears_bar": bool(candidate_score["pooled"] >= CLEAN_BAR),
            "at_or_above_baseline": bool(
                candidate_score["pooled"] >= baseline_score["pooled"] - 1e-12),
        }
        candidate_claim["clears"] = bool(
            candidate_claim["clears_bar"] and candidate_claim["at_or_above_baseline"])

        # Controlled frame-stress sweep on the truth geometry; all three arms read the same crops.
        stress_scores = {"baseline": {}, "candidate": {}, "control": {}}
        stress_results = {"baseline": {}, "candidate": {}, "control": {}}
        for name, dx, dy, sc, rt in STRESS:
            crops = [exp213.resize_rectify(prepared_rows[k],
                                           prev.perturb(row["truth_geo"], dx, dy, sc, rt))
                     for k, row in enumerate(decision_rows)]
            for arm, reader in (("baseline", baseline_reader), ("candidate", candidate_reader),
                                ("control", control_reader)):
                logits = exp213.predict_reader(reader, crops)
                scored = prev.score_detail(decision_rows, logits)
                stress_scores[arm][name] = scored
                stress_results[arm][name] = {
                    "pooled": scored["pooled"], "client_pooled": scored["client_pooled"],
                    "client_median": scored["client_median"],
                    "client_p95": {n: scored["client_f1_quantiles"][n]["p95"] for n in CLIENTS},
                    "client_p99": {n: scored["client_f1_quantiles"][n]["p99"] for n in CLIENTS},
                }
            del crops
            print(f"  seed {block} stress {name} ({time.perf_counter() - seed_started:.1f} s)",
                  flush=True)
        del prepared_rows, decision_rows
        frame_sweep = {
            "margin": NO_HARM,
            "mild_gates": MILD_GATES,
            "conditions": {name: {
                "baseline_pooled": stress_results["baseline"][name]["pooled"],
                "candidate_pooled": stress_results["candidate"][name]["pooled"],
                "difference": float(stress_results["candidate"][name]["pooled"]
                                    - stress_results["baseline"][name]["pooled"]),
                "no_regression": bool(stress_results["candidate"][name]["pooled"]
                                      >= stress_results["baseline"][name]["pooled"] - NO_HARM),
                "mild_gate": MILD_GATES.get(name),
                "mild_clears": (None if name not in MILD_GATES else bool(
                    stress_results["candidate"][name]["pooled"] >= MILD_GATES[name])),
                "client_median": stress_results["candidate"][name]["client_median"],
                "client_p95": stress_results["candidate"][name]["client_p95"],
                "client_p99": stress_results["candidate"][name]["client_p99"],
            } for name, *_ in STRESS},
        }
        baseline_mean = float(np.mean([stress_results["baseline"][name]["pooled"]
                                       for name, *_ in STRESS]))
        candidate_mean = float(np.mean([stress_results["candidate"][name]["pooled"]
                                        for name, *_ in STRESS]))
        frame_sweep["mean_baseline_pooled"] = baseline_mean
        frame_sweep["mean_candidate_pooled"] = candidate_mean
        frame_sweep["mean_difference"] = float(candidate_mean - baseline_mean)
        frame_sweep["all_no_regression"] = bool(all(
            value["no_regression"] for value in frame_sweep["conditions"].values()))
        frame_sweep["mild_clears"] = bool(all(
            value["mild_clears"] for value in frame_sweep["conditions"].values()
            if value["mild_gate"] is not None))
        frame_sweep["clears"] = bool(
            frame_sweep["all_no_regression"] and frame_sweep["mild_clears"])

        # s4 client-geometry variants, rendered on the same 120 boards; both frames scored.
        variant_results = {}
        for vname, kw in CLIENT_VARIANTS:
            vinputs, vrows, vprepared, vgeo, vfactors, vpitch = [], [], [], [], [], []
            for ci, client in enumerate(REAL_MATCH_CLIENTS_V4):
                if not client.held_out:
                    continue
                cc = dataclasses.replace(client, **kw)
                for index in range(exp213.DECISION_BOARDS):
                    seed = 700000 + ci * 1000 + index
                    world = simulate(seed, ARCHETYPE_ORDER[(ci + index) % len(ARCHETYPE_ORDER)],
                                     queue_length=client.queue_count)
                    drawn = render_case_v4(world, cc, seed ^ 0x5EED)
                    truth = truth_grid(drawn.state)
                    prepared = prepare_image(drawn.image, max_side=read.max_side)
                    with torch.no_grad():
                        out = run_model(model, prepared, None)
                    cells = cell_read(out, prepared)
                    frame = exp213.lattice_dict(drawn.state.board.lattice)
                    tgeo = exp213.truth_geometry(prepared, frame)
                    vinputs.append(exp213.frame_input(prepared))
                    vprepared.append(prev.Compact(prepared))
                    vgeo.append(tgeo)
                    vfactors.append(exp213.factors_of(prepared))
                    vpitch.append(float(np.linalg.norm(np.array(frame["u"]))))
                    vrows.append({"client": client.name, "truth": truth,
                                  "visible": cells["visible"].numpy()})
            vpred = exp213.predict_frames(frame_net, torch.stack(vinputs))
            verrors = [exp213.frame_error_cells(vpred[k], vgeo[k], vfactors[k], vpitch[k])[0]
                       for k in range(len(vpred))]
            vres = {"frame": {"median_cells": exp213.median(verrors),
                              "quantiles": prev.quantiles(verrors)},
                    "learned": {}, "truth": {}}
            for mode, geos in (("learned", vpred), ("truth", vgeo)):
                crops = [exp213.resize_rectify(vprepared[k], geos[k])
                         for k in range(len(vprepared))]
                for arm, reader in (("baseline", baseline_reader), ("candidate", candidate_reader),
                                    ("control", control_reader)):
                    scored = prev.score_detail(vrows, exp213.predict_reader(reader, crops))
                    vres[mode][arm] = {
                        "pooled": scored["pooled"], "client_pooled": scored["client_pooled"],
                        "client_median": scored["client_median"],
                        "client_f1_quantiles": scored["client_f1_quantiles"],
                        "client_accuracy_quantiles": scored["client_accuracy_quantiles"],
                    }
                del crops
            variant_results[vname] = vres
            del vinputs, vrows, vprepared, vgeo, vfactors, vpitch, vpred, verrors
            print(f"  seed {block} variant {vname} ({time.perf_counter() - seed_started:.1f} s)",
                  flush=True)

        geometry_claim = {"absolute_bar": GEOMETRY_ABSOLUTE_BAR,
                          "harm_margin": GEOMETRY_HARM_MARGIN, "variants": {}}
        for vname in GEOMETRY_GATE_VARIANTS:
            cand = variant_results[vname]["learned"]["candidate"]["pooled"]
            base = variant_results[vname]["learned"]["baseline"]["pooled"]
            geometry_claim["variants"][vname] = {
                "candidate_pooled": cand, "baseline_pooled": base,
                "difference": float(cand - base),
                "above_absolute": bool(cand >= GEOMETRY_ABSOLUTE_BAR),
                "no_harm": bool(cand >= base - GEOMETRY_HARM_MARGIN),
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

        client_claim = {
            "baseline_client_median": baseline_score["client_median"],
            "candidate_client_median": candidate_score["client_median"],
            "banked_client_median": {name: prev.e.BANKED_CLIENT_MEDIAN[name][block]
                                     for name in CLIENTS},
            "no_client_harm": {name: bool(
                candidate_score["client_median"][name]
                >= baseline_score["client_median"][name] - NO_HARM) for name in CLIENTS},
            "banked_kept": {name: bool(
                candidate_score["client_median"][name]
                >= prev.e.BANKED_CLIENT_MEDIAN[name][block] - 1e-12) for name in CLIENTS},
        }
        client_claim["clears"] = bool(
            all(client_claim["no_client_harm"].values())
            and all(client_claim["banked_kept"].values()))

        sweep_claim = {
            "mean_baseline_pooled": baseline_mean,
            "mean_candidate_pooled": candidate_mean,
            "mean_difference": float(candidate_mean - baseline_mean),
            "conditions": {name: {"baseline_pooled": stress_results["baseline"][name]["pooled"],
                                  "candidate_pooled": stress_results["candidate"][name]["pooled"],
                                  "difference": float(stress_results["candidate"][name]["pooled"]
                                                      - stress_results["baseline"][name]["pooled"]),
                                  "no_regression": bool(
                                      stress_results["candidate"][name]["pooled"]
                                      >= stress_results["baseline"][name]["pooled"] - NO_HARM),
                                  "mild_gate": MILD_GATES.get(name),
                                  "mild_clears": (None if name not in MILD_GATES else bool(
                                      stress_results["candidate"][name]["pooled"]
                                      >= MILD_GATES[name]))}
                            for name, *_ in STRESS},
            "all_no_regression": frame_sweep["all_no_regression"],
            "mild_clears": frame_sweep["mild_clears"],
            "geometry": geometry_claim,
        }
        sweep_claim["clears"] = bool(
            frame_sweep["all_no_regression"] and frame_sweep["mild_clears"]
            and geometry_claim["clears"])
        populations_claim = {"client_medians": client_claim, "sweep": sweep_claim}
        populations_claim["clears"] = bool(client_claim["clears"] and sweep_claim["clears"])

        truth_claim = {
            "bar": TRUTH_DIAGNOSTIC_BAR,
            "baseline_truth_pooled": baseline_oracle_score["pooled"],
            "candidate_truth_pooled": candidate_oracle_score["pooled"],
            "truth_difference": float(candidate_oracle_score["pooled"]
                                      - baseline_oracle_score["pooled"]),
            "baseline_truth_clears": bool(
                baseline_oracle_score["pooled"] >= TRUTH_DIAGNOSTIC_BAR),
            "candidate_truth_clears": bool(
                candidate_oracle_score["pooled"] >= TRUTH_DIAGNOSTIC_BAR),
            "baseline_identity_ok": prev.decompose_identity(decomposition["baseline"]),
            "candidate_identity_ok": prev.decompose_identity(decomposition["candidate"]),
            "baseline_dominant_component": decomposition["baseline"]["dominant_component"],
            "candidate_dominant_component": decomposition["candidate"]["dominant_component"],
        }
        truth_claim["clears"] = bool(
            truth_claim["baseline_truth_clears"] and truth_claim["candidate_truth_clears"]
            and truth_claim["baseline_identity_ok"] and truth_claim["candidate_identity_ok"])

        control_claim = {
            "pooled": control_score["pooled"],
            "candidate_minus_control": float(candidate_score["pooled"] - control_score["pooled"]),
            "margin": CONTROL_MARGIN,
        }
        control_claim["clears"] = bool(
            control_claim["candidate_minus_control"] >= CONTROL_MARGIN)

        per_seed[str(block)] = {
            "gates": gates,
            "seconds": round(time.perf_counter() - seed_started, 3),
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
                "the_light_diagonal_mixture_reader_clears_the_higher_clean_bar": candidate_claim,
                "the_light_diagonal_mixture_reader_holds_the_client_and_sweep_populations": populations_claim,
                "the_light_diagonal_mixture_reader_beats_its_control": control_claim,
                "the_truth_frame_residual_is_attributed": truth_claim,
            },
        }
        print(f"  seed {block}: base {base_score['pooled']:.6f} "
              f"baseline {baseline_score['pooled']:.6f} candidate {candidate_score['pooled']:.6f} "
              f"control {control_score['pooled']:.6f} baseline oracle "
              f"{baseline_oracle_score['pooled']:.6f} candidate oracle "
              f"{candidate_oracle_score['pooled']:.6f} | frame {learned_median:.3f} cells | "
              f"claims {[name for name in CLAIMS if per_seed[str(block)]['claims'][name]['clears']]}",
              flush=True)

    aggregation, void, verdicts, attribution, kill_fires, kill_per_seed, spread = summarise(
        per_seed, seeds)
    diagnosis = {
        "verdict": attribution,
        "what_was_measured": (
            f"Nine gates per seed; void is {void}. Candidate learned-frame pooled F1 is "
            + "/".join(f"{per_seed[str(block)]['totals']['candidate']:.6f}" for block in seeds)
            + " against baseline "
            + "/".join(f"{per_seed[str(block)]['totals']['baseline']:.6f}" for block in seeds)
            + f" (bar `{CLEAN_BAR:.6f}`), truth-frame candidate "
            + "/".join(f"{per_seed[str(block)]['totals']['candidate_oracle']:.6f}" for block in seeds)
            + " against baseline "
            + "/".join(f"{per_seed[str(block)]['totals']['oracle']:.6f}" for block in seeds)
            + f" (bar `{TRUTH_HIGH_BAR:.6f}`), control "
            + "/".join(f"{per_seed[str(block)]['totals']['control']:.6f}" for block in seeds)
            + "; kill_fires is " + str(kill_fires) + ".")
        ,
        "why_mechanism": (
            "The candidate keeps the EXP-224 `171426`-parameter wider-context reader (the EXP-210/214 "
            "trunk plus a parallel `dilations 2/4/8` residual branch) and lightens the diagonal-offset "
            "component of the EXP-225 trainer's jitter mixture: half the batches keep the EXP-214 "
            "`0.5` cell/`0.03` scale component, `0.375` keep the `0.75` cell/`0.05` scale component, "
            "and one eighth (`0.125`) draw a diagonal offset of uniform magnitude in `[0.75, 1.0]` "
            "cells on both axes with independent random signs and `0.05` scale, capping the magnitude "
            "at the measured `(1.0, 1.0)` stress offset. The baseline arm is the unchanged EXP-214 "
            "calibrated mixture and its learned and truth pooled F1 reproduce the EXP-214 report "
            "within `1e-12` and `1e-9`."),
        "why_control_is_matched": (
            "The control has the same `171426`-parameter WiderReader architecture, initialisation, "
            "840-board corpus, batch order, light diagonal-offset mixture jitter, optimiser, 24 epochs "
            "and loss as the candidate, changing only the crops to the permuted-frame control head "
            "and flipping the label rows vertically; the candidate minus control pooled F1 margin "
            "is `0.020000`."),
        "kill": KILL,
        "next": (
            "If claim `1` clears in every seed together with the diagonal sweep, the light diagonal "
            "mixture becomes the leading clean pipeline and the next card may move to the truth-frame "
            "residual at the level of decoding or widen the frame/sweep population. If the diagonal "
            "stress shortfall returns while the clean bar holds, the next card should bracket the "
            "diagonal weight and magnitude between EXP-225 and EXP-226; if the kill fires, the light "
            "diagonal wider-context ground is closed and the next direction must change another "
            "component (frame/rectification, data mixture, or loss/decoding)."),
    }
    report = {
        "experiment": "EXP-226", "git": exp213.git_state(),
        "question": (
            "does the EXP-224 wider-context whole-board reader trained under the lighter diagonal "
            "mixture (one eighth of batches, magnitude `[0.75, 1.0]` cells) keep the diagonal "
            "`(1.0, 1.0)`-cell stress gain of EXP-225 while recovering the `0.975000` learned-frame "
            "bar, the `0.980000` truth-frame bar, every client median, the frame-stress sweep and "
            "the s4 client-geometry variants, and beating its matched permuted-frame flipped-label "
            "control on the `120` held-out real-match boards?"),
        "bar": {
            "seeds": list(SEEDS), "clean_bar": CLEAN_BAR, "truth_high_bar": TRUTH_HIGH_BAR,
            "improvement_floor": IMPROVEMENT_FLOOR, "control_margin": CONTROL_MARGIN,
            "no_harm_margin": NO_HARM, "truth_diagnostic_bar": TRUTH_DIAGNOSTIC_BAR,
            "mild_stress_gates": MILD_GATES, "geometry_absolute_bar": GEOMETRY_ABSOLUTE_BAR,
            "geometry_harm_margin": GEOMETRY_HARM_MARGIN,
            "baseline": ("the unchanged EXP-214 calibrated-mixture reader: original `3 -> 16 -> 32 "
                         "-> 64 -> 64` stride-2 `3 x 3` trunk + `1 x 1` output over `160 x 320` "
                         "rectified crops, per-crop per-channel standardised, mixture jitter half "
                         "`0.5` cell/`0.03` pitch scale and half `0.75` cell/`0.05` pitch scale, "
                         "`24` epochs, seed `20261215`, read shuffle `210000`, jitter seed `216000`"),
            "candidate": ("the same trunk and `1 x 1` base logits plus a parallel context branch "
                          "`64 -> 64` `3 x 3` convolutions with dilations `2`, `4`, `8` (padding "
                          "equal to dilation) and ReLU, followed by a `1 x 1` convolution whose "
                          "weight and bias are zero-initialised, added to the base logits; `171426` "
                          "parameters; trained under the light diagonal-offset mixture: half batches "
                          "the EXP-214 `0.5` cell/`0.03` pitch-scale component, `0.375` the `0.75` "
                          "cell/`0.05` pitch-scale component, and one eighth (`0.125`) a diagonal "
                          "offset of uniform magnitude in `[0.75, 1.0]` cells on both axes with "
                          "independent random signs and `0.05` pitch scale; same crops, optimiser, "
                          "loss, `24` epochs and seed as the baseline"),
            "control": ("the same `171426`-parameter WiderReader and light diagonal-offset trainer on "
                        "crops rectified at the permuted-frame control head (frame targets permuted, "
                        "seed `211999`) with the truth label rows flipped vertically"),
            "frames": ("EXP-213/214 frame heads unchanged: learned `3 -> 16` `5 x 5` stride 2, "
                       "`16 -> 32 -> 64 -> 64 -> 64` `3 x 3`, ReLU, `64*12*14 -> 128 -> 6` GELU, "
                       "`192 x 216` per-image per-channel standardised input, Adam `lr=1e-3`, "
                       "`weight_decay=1e-4`, batch `16`, `60` epochs cosine, trained on 840 boards; "
                       "permuted control frame head seed `211999`"),
            "threshold": "shipped `logit > 0` at the predicted or truth frame; no inference jitter",
            "resolution": (
                "`tools/power_check.py --sd 0.20 --bar 0.020` plans `787` cases at `0.8` power, so "
                "120 boards resolve `0.051200` on a per-board clustered test; the primary clean "
                "`0.975000` and truth `0.980000` bars are absolute level bars above every EXP-214 "
                "baseline seed, not paired-effect claims, and no paired effect below `0.051200` is "
                "claimed on the 120-board deciding population"),
            "seed_definition": (
                "fit data draw: one v4 training-roster board at `600000 + 20000*s + "
                "client_index*1000 + index`, `index < 60`, for `s in {0,1,2}`; the 120 held-out "
                "real-match decision boards at `700000 + client_index*1000 + index`, `index < 40`, "
                "for the three held-out real-match clients; the fit draw uses only the 14 "
                "`TRAIN_CLIENTS_V4` clients and its seeds are disjoint from the decision seeds"),
        },
        "population": {"fit_clients": [client.name for client in training],
                       "fit_boards_per_client": exp213.FIT_BOARDS,
                       "fit_boards": len(training) * exp213.FIT_BOARDS,
                       "decision_clients": list(CLIENTS),
                       "decision_boards": len(decision), "seeds": list(seeds)},
        "stress_conditions": [{"name": name, "dx_cell": dx, "dy_cell": dy, "scale": sc,
                               "rotate_deg": rt} for name, dx, dy, sc, rt in STRESS],
        "frozen_frame": frozen_frame,
        "void": bool(void), "verdicts": verdicts, "attribution": attribution,
        "kill_fires": bool(kill_fires), "kill_per_seed": kill_per_seed,
        "kill": KILL, "aggregation": aggregation, "spread": spread, "seeds": per_seed,
        "seconds": round(time.perf_counter() - started, 3),
        "decision_seconds": round(decision_seconds, 3),
        "diagnosis": diagnosis,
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
    path.write_text(json.dumps(json_ready(report), indent=1) + "\n", encoding="utf-8",
                    newline="\n")
    print(json.dumps({"void": bool(void), "kill_fires": bool(kill_fires),
                      "kill_per_seed": kill_per_seed, "attribution": attribution,
                      "verdicts": verdicts, "aggregation": aggregation}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
