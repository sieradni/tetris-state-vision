"""EXP-206: the read's own stability under a small fixed input perturbation (`input-stability`).

Every statistic the read already exposes is refused as an abstention confidence: margin (EXP-155), three-view agreement
(EXP-202), density (EXP-203), and the fitted combination under both targets (EXP-204 balanced, pooled EXP-205). This card
tests a **new information source the read does not expose**: the stability of the read's own predicted occupancy probability
under a small, fixed, deterministic perturbation of its input pixels - a `1.02` gain on the board image. The read still
predicts from the unperturbed image; the perturbed pass is only the confidence feature, computed deterministically and
label-free.

Confidence per board = the mean absolute change in predicted occupancy probability over visible cells between the base pass
and the `1.02`-gain pass; lower change is more stable and is settled first. No client or family label enters the feature,
the score or the settlement; nothing is fitted. The control ranks the identical boards by the `|logit|` margin alone, so
only the confidence source changes. The kill is priced on the per-board error rate at its median (V-419).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, truth_grid
from exp138_refusal_rule import json_ready
from exp193_input_contrast import auroc, folded, git_state, median, pooled_f1

BOARDS = 40
SEEDS = (0, 1, 2)
BOOT_SEED = 206000
COVERAGES = (0.50, 0.75)
RATIO = 0.80
MARGIN = 0.020
GAIN = 1.02
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "ratio": RATIO,
    "coverages": list(COVERAGES),
    "gain": GAIN,
    "feature": ("input-stability: the mean absolute change in the read's predicted occupancy probability over visible cells "
                "between the shipped pass on the board image and the shipped pass on the same image with a `1.02` gain "
                "applied to its pixels; lower change is more stable and is settled first"),
    "mechanism": ("`input-stability`: the confidence of a board is the mean absolute change in the shipped read's predicted "
                  "occupancy probability over visible cells under a `1.02` gain on the input pixels. The read's own "
                  "prediction is unchanged (it is still the shipped unperturbed pass); the perturbed pass is the new "
                  "label-free information source, computed deterministically"),
    "control": ("`margin_control` uses the identical read, forward pass, boards and settled count and ranks them by the "
                "`margin` feature alone - the mean `|logit|` over visible cells, EXP-155's refused rule - so only the "
                "confidence source changes"),
    "account": ("the account is that the read's output is unstable where its occupancy probability is uncertain, so boards it "
                "settles steadily are the ones it is right about. The record shows no statistic the read exposes ranks both "
                "currencies below the bar (EXP-155/202/203/204/205), so the new source is the read's own sensitivity to its "
                "input. The account is checked as both claims and as the per-client clause"),
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement is a diagnostic "
                 "no deployment can compute and is not used by this card"),
    "seed_definition": ("the candidate and the control are deterministic given the boards, so a seed draws its own `200` "
                        "bootstrap resamples (`206000 + block`) of the 120 decision boards for the spread of the settled risk "
                        "and its ratio; the claims are identical across seeds by construction and that is gated through "
                        "`coverage_matched` and the identical per-seed curve"),
    "aggregation": ("a claim is met only if all three seeds clear every component it names; no statistic is averaged across "
                    "seeds or frames"),
    "own": {"base_pooled": 0.4556379977009091, "base_board_median": 0.39801980198019804},
    "prior": {"exp203_margin_075": 0.182833, "exp205_margin_075": 0.182833, "exp203_density_075": 0.195111,
              "exp203_population": 0.217042, "exp155_margin_ratio": 0.881,
              "exp202_candidate_075": 0.221056,
              "exp204_ratio_075": (1.165603, 1.041629, 1.178669),
              "exp205_ratio_075": (0.987846, 0.990884, 1.000000)},
    "auc": {"chance": 0.5, "oriented_above": 0.520,
            "label": "this board's error rate is below the population median (the split always carries both classes)"},
    "shape": {"feature_width": 64, "parameters_added": 0, "checkpoint": "unchanged", "training": "none", "fits": 0,
              "extra_forwards": 1, "inference_image": "unchanged"},
    "resolution": {"tool": "tools/power_check.py --sd 0.20 --bar 0.020", "cases": 787,
                   "per_board": 0.051200, "deciding": "the pooled cell-level error over the settled cells"},
    "supervision": ("none: the confidence is computed from the read's own output and the pixels, with no correctness label, no "
                    "client name, no family name and no fit"),
    "note": ("both claims are ratio claims on the settled cells in two currencies, so the read is held fixed across the "
             "candidate, the control and the population line"),
    "diagnostics": {
        "what": ("the read this card ranks, the two reference arms it must reproduce, and the bar the record already refused"),
        "rows": {"shipped_pooled": 0.455638, "shipped_board_median": 0.398020,
                 "exp155_margin_ratio": 0.881, "exp155_bar": 0.80,
                 "exp202_candidate_075": 0.221056,
                 "exp203_density_075": 0.195111, "exp203_margin_075": 0.182833, "exp203_population": 0.217042,
                 "exp204_ratio_075": 1.128634, "exp205_ratio_075": 0.987846},
        "reproduce": ("docs/exp155-abstention.json, docs/exp202-view-consensus.json, docs/exp203-density-confidence.json, "
                      "docs/exp204-fitted-board-risk.json, docs/exp205-pooled-board-risk.json"),
    },
}


def gain_image(image):
    """The declared perturbation: a fixed `1.02` gain on the board image's RGB pixels. Deterministic and label-free."""
    source = np.asarray(image.convert("RGB"), dtype=np.float64)
    return Image.fromarray(np.clip(source*GAIN, 0.0, 255.0).round().astype(np.uint8), "RGB")


def stability(probability, perturbed, visible):
    """The confidence of one board: the mean absolute probability change over visible cells, from the read's own output."""
    share = float(np.sum(visible))
    if not share:
        return 0.0
    return float(np.mean(np.abs(probability[visible]-perturbed[visible])))


def settle(scores, coverage):
    """The declared coverage rule: order by score, settle the top share. Ties break by board index."""
    count = int(round(coverage*len(scores)))
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    return order[:count]


def pooled(selected, errors, cells):
    total = sum(cells[index] for index in selected)
    return float(sum(errors[index] for index in selected)/total) if total else None


def balanced(selected, rates):
    return float(np.mean([rates[index] for index in selected])) if selected else None


def summarise(per_seed, seeds):
    names = ("input_stability_ranks_the_reads_errors", "input_stability_beats_chance_at_its_own_coverage")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"]) for block in seeds}}
                   for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused")) for name in names}
    if void:
        attribution = "void"
    elif aggregation["input_stability_ranks_the_reads_errors"]["met"] and \
            aggregation["input_stability_beats_chance_at_its_own_coverage"]["met"]:
        attribution = "input-stability-settles"
    elif aggregation["input_stability_beats_chance_at_its_own_coverage"]["met"]:
        attribution = "input-stability-beats-chance-and-not-the-control"
    else:
        attribution = "input-stability-fails"
    return aggregation, bool(void), verdicts, attribution


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp206-input-stability.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())

    import torch
    from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
    from tetris_vision.play import simulate
    from tetris_vision.render_v4 import render_case_v4
    from tetris_vision.runtime import ImageParser

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    if not isinstance(read.model.occupancy, torch.nn.Linear):
        raise SystemExit(f"the occupancy head is {type(read.model.occupancy).__name__}, not the published Linear(dimension, 1)")
    captured = []
    handle = read.model.occupancy.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    capture = type("Capture", (), {"live": captured})()

    def pass_once(image):
        out = folded(read, capture, image, None, "native")
        return out["logit"], out["visible"]

    started = time.perf_counter()
    decision = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            decision.append({"client": client.name, "truth": truth_grid(drawn.state), "image": drawn.image})
        print(f"  decision {client.name} done", flush=True)

    def board_stats(entry):
        logit, visible = pass_once(entry["image"])
        base_probability = 1.0/(1.0+np.exp(-logit))
        perturbed_image = gain_image(entry["image"])
        perturbed_logit, _ = pass_once(perturbed_image)
        perturbed_probability = 1.0/(1.0+np.exp(-perturbed_logit))
        truth = entry["truth"]
        occupancy = (logit > 0) & visible
        errors = int(np.sum((truth != occupancy) & visible))
        cells = int(visible.sum())
        positive, negative = truth & visible, (~truth) & visible
        false_positive = int(np.sum(occupancy & negative))
        false_negative = int(np.sum((~occupancy) & positive))
        fpr = false_positive/float(negative.sum()) if negative.any() else 0.0
        fnr = false_negative/float(positive.sum()) if positive.any() else 0.0
        return {"errors": errors, "cells": cells, "rate": 0.5*(fpr+fnr),
                "confidence": stability(base_probability, perturbed_probability, visible),
                "margin": float(np.mean(np.abs(logit[visible]))) if visible.any() else 0.0,
                "density": 1.0-float(np.mean(base_probability[visible])) if visible.any() else 0.0,
                "flip": float(np.mean(((logit > 0) != (perturbed_logit > 0))[visible])) if visible.any() else 0.0,
                "truth": truth, "occupancy": occupancy, "visible": visible}

    decision_stats = [board_stats(entry) for entry in decision]
    handle.remove()

    errors = [row["errors"] for row in decision_stats]
    cells = [row["cells"] for row in decision_stats]
    rates = [row["rate"] for row in decision_stats]
    population = pooled(list(range(len(decision))), errors, cells)
    population_balanced = balanced(list(range(len(decision))), rates)
    base_pairs = [(decision_stats[index]["truth"][decision_stats[index]["visible"]],
                   decision_stats[index]["occupancy"][decision_stats[index]["visible"]])
                  for index in range(len(decision))]
    base_pooled = pooled_f1(base_pairs)
    base_median = median([float(f1(decision_stats[index]["truth"], decision_stats[index]["occupancy"]))
                          for index in range(len(decision))])
    names = [entry["client"] for entry in decision]
    client_population = {name: pooled([index for index in range(len(decision)) if names[index] == name], errors, cells)
                         for name in sorted(set(names))}
    cut = float(np.median(rates))
    better = [bool(rates[index] < cut) for index in range(len(decision))]
    split = {"median": cut, "below": int(sum(better)), "at_or_above": int(len(better)-sum(better))}
    confidence = [1.0-row["confidence"] for row in decision_stats]
    margin_arm = [row["margin"] for row in decision_stats]
    density_arm = [row["density"] for row in decision_stats]
    flip_arm = [1.0-row["flip"] for row in decision_stats]
    first = decision[0]["image"]
    again = gain_image(first)
    deterministic = bool(np.array_equal(np.asarray(gain_image(first)), np.asarray(again)))

    per_seed = {}
    curves_cache = None
    for block in seeds:
        curves = {"candidate": {}, "control": {}, "density": {}, "flip": {}}
        curves_balanced = {"candidate": {}, "control": {}, "density": {}, "flip": {}}
        settled = {}
        for coverage in COVERAGES:
            chosen = settle(confidence, coverage)
            matched = settle(margin_arm, coverage)
            settled[str(coverage)] = {"candidate": chosen, "control": matched}
            for arm, values in (("candidate", confidence), ("control", margin_arm),
                                ("density", density_arm), ("flip", flip_arm)):
                picked = settle(values, coverage)
                curves[arm][str(coverage)] = pooled(picked, errors, cells)
                curves_balanced[arm][str(coverage)] = balanced(picked, rates)

        per_client = {}
        for name in sorted(set(names)):
            chosen = [index for index in settled[str(max(COVERAGES))]["candidate"] if names[index] == name]
            value = pooled(chosen, errors, cells)
            per_client[name] = {"settled": value, "population": client_population[name],
                                "change": None if value is None else value-client_population[name]}

        generator = np.random.default_rng(BOOT_SEED+block)
        draws = []
        for _ in range(200):
            sample = generator.integers(0, len(decision), len(decision))
            chosen = settle([confidence[index] for index in sample], max(COVERAGES))
            matched = settle([margin_arm[index] for index in sample], max(COVERAGES))
            top = pooled([int(sample[index]) for index in chosen], errors, cells)
            other = pooled([int(sample[index]) for index in matched], errors, cells)
            draws.append((top, other, None if not other else top/other))
        bootstrap = {"draws": len(draws),
                     "candidate": {"mean": float(np.mean([d[0] for d in draws])),
                                   "spread": float(np.std([d[0] for d in draws]))},
                     "control": {"mean": float(np.mean([d[1] for d in draws])),
                                 "spread": float(np.std([d[1] for d in draws]))},
                     "ratio": {"mean": float(np.mean([d[2] for d in draws])),
                               "spread": float(np.std([d[2] for d in draws]))}}

        gates = {
            "base_reproduced": bool(abs(base_pooled-BAR["own"]["base_pooled"]) <= 1e-12),
            "shipped_board_median_reproduced": bool(abs(base_median-BAR["own"]["base_board_median"]) <= 1e-9),
            "margin_control_reproduces_exp203": bool(abs(curves["control"]["0.75"]-BAR["prior"]["exp203_margin_075"]) <= 1e-6),
            "margin_control_reproduces_exp205": bool(abs(curves["control"]["0.75"]-BAR["prior"]["exp205_margin_075"]) <= 1e-6),
            "density_arm_reproduces_exp203": bool(abs(curves["density"]["0.75"]-BAR["prior"]["exp203_density_075"]) <= 1e-6),
            "perturbation_is_deterministic": bool(deterministic),
            "coverage_matched": bool(all(len(settled[key]["candidate"]) == len(settled[key]["control"]) for key in settled)),
            "median_split_has_two_classes": bool(split["below"] > 0 and split["at_or_above"] > 0),
            "confidence_is_label_free": bool(stability.__code__.co_varnames[:3] == ("probability", "perturbed", "visible")),
        }

        top, low = str(max(COVERAGES)), str(min(COVERAGES))
        claim_one = {"candidate": curves["candidate"][top], "control": curves["control"][top],
                     "ratio_to_control": (None if not curves["control"][top] else
                                          curves["candidate"][top]/curves["control"][top]),
                     "candidate_balanced": curves_balanced["candidate"][top],
                     "control_balanced": curves_balanced["control"][top],
                     "balanced_ratio_to_control": (None if not curves_balanced["control"][top] else
                                                   curves_balanced["candidate"][top]/curves_balanced["control"][top]),
                     "ratio_bar": RATIO, "per_client_change": {name: per_client[name]["change"] for name in per_client},
                     "margin": MARGIN}
        claim_one["ratio_met"] = bool(claim_one["ratio_to_control"] is not None
                                      and claim_one["ratio_to_control"] <= RATIO)
        claim_one["balanced_met"] = bool(claim_one["balanced_ratio_to_control"] is not None
                                         and claim_one["balanced_ratio_to_control"] <= RATIO)
        claim_one["clients_held"] = bool(all(value is None or value <= MARGIN
                                             for value in claim_one["per_client_change"].values()))
        claim_one["clears"] = bool(claim_one["ratio_met"] and claim_one["balanced_met"] and claim_one["clients_held"])

        claim_two = {"candidate": curves["candidate"][low], "population": population,
                     "ratio_to_population": (None if not population else curves["candidate"][low]/population),
                     "candidate_balanced": curves_balanced["candidate"][low], "population_balanced": population_balanced,
                     "balanced_ratio_to_population": (None if not population_balanced else
                                                      curves_balanced["candidate"][low]/population_balanced),
                     "ratio_bar": RATIO}
        claim_two["ratio_met"] = bool(claim_two["ratio_to_population"] is not None
                                      and claim_two["ratio_to_population"] <= RATIO)
        claim_two["balanced_met"] = bool(claim_two["balanced_ratio_to_population"] is not None
                                         and claim_two["balanced_ratio_to_population"] <= RATIO)
        claim_two["clears"] = bool(claim_two["ratio_met"] and claim_two["balanced_met"])

        measured = {"candidate": auroc(np.array(confidence), np.array(better)),
                    "control": auroc(np.array(margin_arm), np.array(better)),
                    "bar": BAR["auc"]["oriented_above"], "split": split}

        per_seed[str(block)] = {
            "gates": gates, "risk": {"population": population, "population_balanced": population_balanced,
                                     "curves": curves, "curves_balanced": curves_balanced},
            "per_client": per_client, "signal": measured, "settled": settled, "bootstrap": bootstrap,
            "claims": {"input_stability_ranks_the_reads_errors": claim_one,
                       "input_stability_beats_chance_at_its_own_coverage": claim_two},
        }
        curves_cache = (curves, curves_balanced, settled)
        word = lambda value: "none" if value is None else f"{value:.6f}"
        print(f"  seed {block}: population {word(population)} cand75 {word(curves['candidate'][top])} "
              f"ctrl75 {word(curves['control'][top])} ratio75 {word(claim_one['ratio_to_control'])} "
              f"bal75 {word(claim_one['balanced_ratio_to_control'])} cand50 {word(curves['candidate'][low])} "
              f"ratio50 {word(claim_two['ratio_to_population'])} | aur {word(measured['candidate'])}", flush=True)

    aggregation, void, verdicts, attribution = summarise(per_seed, seeds)
    report = {"experiment": "EXP-206", "git": git_state(),
              "question": ("does the shipped read's own stability under a small fixed input perturbation - the mean absolute "
                           "probability change a `1.02` gain on the pixels causes over visible cells - rank the boards it "
                           "settles well enough to beat the margin rule in both currencies?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "seeds": per_seed,
              "totals": {"population_risk": population, "population_balanced": population_balanced,
                         "base_pooled": base_pooled, "base_board_median": base_median,
                         "client_population": client_population, "boards": len(decision), "split": split,
                         "confidence_range": [float(min(row["confidence"] for row in decision_stats)),
                                              float(max(row["confidence"] for row in decision_stats))],
                         "flip_mean": float(np.mean([row["flip"] for row in decision_stats]))},
              "seconds": round(time.perf_counter()-started, 3),
              "population": {"held_out_boards": len(decision), "fits": 0, "views": 2, "perturbation": "1.02 gain",
                             "seeds": list(seeds), "clients": sorted(set(names))}}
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
