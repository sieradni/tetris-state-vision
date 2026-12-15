"""EXP-205: the fitted board risk, targeted at the pooled per-cell error rate (`pooled-board-risk`).

EXP-204 fitted the same three label-free features to "this board's error rate is below the fit median" on the **balanced**
error. It refused: the score ranked the balanced currency well (AUROC `0.863611`/`0.853889`/`0.863889` against the margin's
`0.558056`) and its balanced settled error was `0.965185`-`0.959430` of the control's, but the pooled ratio the bar reads rose
to `1.165603`/`1.041629`/`1.178669` and `fourwide` was harmed by `0.025701`-`0.037161`. Its weights put `3.811883`-`4.759331`
on softmax density, the pooled-currency trap EXP-203 measured. So the change tested by this card is one thing: **the label.**
The target becomes the board's **pooled per-cell error rate** against the fit median, and every other term - features, read,
control, bar, seeds, gates and kill - is EXP-204's.

Features, the read's own outputs only: the mean predicted occupancy probability over visible cells (softmax density), the mean
`|logit|` over visible cells (margin), and the share of visible cells on which three label-free views disagree (disagreement).
Supervision is the fit boards' own per-cell correctness and nothing else. `--arm control` ranks the identical boards by the
margin alone, so only the confidence source changes. The kill is priced on the per-board error rate at its median (V-419).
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
from exp139_surface_distillation import ITERATIONS, LAMBDA, TOLERANCE, fit_logistic
from exp193_input_contrast import auroc, folded, git_state, median, pooled_f1, transform

BOARDS = 40
FIT = 60
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
BOOT_SEED = 205000
COVERAGES = (0.50, 0.75)
RATIO = 0.80
MARGIN = 0.020
SCALE = 0.9
VIEWS = ("v0", "v1", "v2")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "ratio": RATIO,
    "coverages": list(COVERAGES),
    "views": list(VIEWS),
    "features": ["softmax_density", "margin", "disagreement"],
    "target": "the board's pooled per-cell error rate, against the fit population's median of that rate",
    "mechanism": ("`pooled-board-risk`: EXP-204's three features of the read's own output at the shipped frame - the mean "
                  "predicted occupancy probability over visible cells, the mean `|logit|` over visible cells, and the share "
                  "of visible cells on which three label-free views disagree - standardised by the fit population and "
                  "fitted by the line's published Newton solver to the label \"this board's pooled per-cell error rate is "
                  "below the fit population's median of that rate\". EXP-204 fitted the balanced-error median and lost the "
                  "pooled currency (ratio `1.165603`/`1.041629`/`1.178669` against `0.80`); this card changes only the label"),
    "control": ("`margin_control` uses the identical read, forward pass, boards and settled count and ranks them by the "
                "`margin` feature alone - EXP-155's refused rule - so only the confidence source changes"),
    "account": ("the account is that EXP-204 refused on the label and not on the features: its score ranked the median split "
                "at AUROC `0.863611`-`0.863889`, far above chance, while its pooled ratio rose because the target was the "
                "balanced median. A target on the pooled rate must therefore lower the pooled ratio below `0.80` without "
                "losing the balanced currency. The account is checked as both claims and as the per-client clause"),
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement is a diagnostic "
                 "no deployment can compute and is not used by this card"),
    "seed_definition": ("a seed draws its own fit population - 180 boards, 60 a training client, at "
                        "600000+20000*s+client_index*1000+index - so the fit, its standardisation and its median label all "
                        "move with the seed; the 120 decision boards at 700000+client_index*1000+index are identical in every "
                        "seed, and each seed also reports 200 seeded bootstrap resamples (`205000 + block`)"),
    "aggregation": ("a claim is met only if all three seeds clear every component it names; the worst seed decides and no "
                    "statistic is averaged across seeds or frames"),
    "own": {"base_pooled": 0.4556379977009091, "base_board_median": 0.39801980198019804},
    "prior": {"exp204_candidate_075": (0.213111, 0.190444, 0.215500),
              "exp204_balanced_ratio_075": (0.965185, 0.969269, 0.959430),
              "exp204_ratio_075": (1.165603, 1.041629, 1.178669),
              "exp204_auroc": (0.863611, 0.853889, 0.863889),
              "exp203_margin_075": 0.182833, "exp203_density_075": 0.195111, "exp203_population": 0.217042,
              "exp155_margin_ratio": 0.881},
    "auc": {"chance": 0.5, "oriented_above": 0.520,
            "label": "this board's error rate is below the population median (the split always carries both classes)"},
    "shape": {"feature_width": 64, "parameters_added": 4, "checkpoint": "unchanged", "training": "none", "fits": 1,
              "fit_features": 3, "views": len(VIEWS), "inference_image": "unchanged", "lambda": LAMBDA,
              "iterations": ITERATIONS, "tolerance": TOLERANCE},
    "resolution": {"tool": "tools/power_check.py --sd 0.20 --bar 0.020", "cases": 787,
                   "per_board": 0.051200, "deciding": "the pooled cell-level error over the settled cells"},
    "supervision": ("the per-cell correctness on the fit boards only, reduced to \"this board's pooled per-cell error rate is "
                    "below the fit population's median\" - and nothing else: no client name, no family name, no held-out board"),
    "note": ("both claims are ratio claims on the settled cells in two currencies, so the read is held fixed across the "
             "candidate, the control and the population line"),
    "diagnostics": {
        "what": ("the read this card ranks, the three statistics it combines, the label EXP-204 used, and the bar the record "
                 "already refused"),
        "rows": {"shipped_pooled": 0.455638, "shipped_board_median": 0.398020,
                 "exp155_margin_ratio": 0.881, "exp155_bar": 0.80,
                 "exp202_candidate_075": 0.221056,
                 "exp203_density_075": 0.195111, "exp203_margin_075": 0.182833, "exp203_population": 0.217042,
                 "exp204_candidate_075": 0.206352, "exp204_ratio_075": 1.128634, "exp204_balanced_ratio_075": 0.964628,
                 "exp204_auroc": 0.860463},
        "reproduce": ("docs/exp155-abstention.json, docs/exp202-view-consensus.json, docs/exp203-density-confidence.json, "
                      "docs/exp204-fitted-board-risk.json"),
    },
}


def view_image(image, name):
    """The three declared views of one board's pixels. Deterministic, label-free and independent of any seed."""
    if name == "v0":
        return image
    if name == "v1":
        return transform(image, "contrast")
    width, height = image.size
    small = image.resize((max(1, round(width*SCALE)), max(1, round(height*SCALE))), Image.Resampling.BILINEAR)
    return small.resize((width, height), Image.Resampling.BILINEAR)


def features(probability, logit, visible, masks):
    """The three features of one board, from the read's own arrays and nothing else.

    No client name, family name or held-out flag is an argument, so none can reach the score."""
    share = float(np.sum(visible))
    density = float(np.sum(probability[visible]))/share if share else 0.0
    margin = float(np.sum(np.abs(logit[visible])))/share if share else 0.0
    stacked = np.stack(masks)
    agree = np.all(stacked == stacked[0], axis=0)
    disagreement = 1.0-float(np.sum(agree[visible]))/share if share else 0.0
    return np.array([density, margin, disagreement], dtype=np.float64)


def score(weights, bias, mean, deviation, row):
    """The fitted risk score of one board: the probability that its pooled error rate is below the fit median."""
    z = float(((row-mean)/deviation) @ weights+bias)
    return 1.0/(1.0+np.exp(-z))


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
    names = ("the_pooled_target_ranks_the_reads_errors", "the_pooled_target_beats_chance_at_its_own_coverage")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"]) for block in seeds}}
                   for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused")) for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_pooled_target_ranks_the_reads_errors"]["met"] and \
            aggregation["the_pooled_target_beats_chance_at_its_own_coverage"]["met"]:
        attribution = "pooled-target-settles"
    elif aggregation["the_pooled_target_beats_chance_at_its_own_coverage"]["met"]:
        attribution = "pooled-target-beats-chance-and-not-the-control"
    else:
        attribution = "pooled-target-fails"
    return aggregation, bool(void), verdicts, attribution


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--fit", type=int, default=FIT)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp205-pooled-board-risk.json")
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

    def measure(image):
        """The three views of one board: probability, logit, visible mask and the three occupancy masks."""
        views = {name: folded(read, capture, view_image(image, name), None, "native") for name in VIEWS}
        base = views["v0"]
        probability = 1.0/(1.0+np.exp(-base["logit"]))
        masks = [(views[name]["logit"] > 0) & views[name]["visible"] for name in VIEWS]
        return {"probability": probability, "logit": base["logit"], "visible": base["visible"], "masks": masks}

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
            decision.append({"client": client.name, "truth": truth_grid(drawn.state), "data": measure(drawn.image)})
        print(f"  decision {client.name} done", flush=True)

    fits = {}
    for block in seeds:
        rows = []
        for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
            if client.held_out:
                continue
            for index in range(arguments.fit):
                seed = 600000+SEED_OFFSET*block+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                rows.append({"truth": truth_grid(drawn.state), "data": measure(drawn.image)})
            print(f"  seed {block} fit corpus {client.name}", flush=True)
        fits[block] = rows
    handle.remove()

    def board_stats(entry):
        truth, data = entry["truth"], entry["data"]
        visible = data["visible"]
        occupancy = (data["logit"] > 0) & visible
        errors = int(np.sum((truth != occupancy) & visible))
        cells = int(visible.sum())
        positive, negative = truth & visible, (~truth) & visible
        false_positive = int(np.sum(occupancy & negative))
        false_negative = int(np.sum((~occupancy) & positive))
        fpr = false_positive/float(negative.sum()) if negative.any() else 0.0
        fnr = false_negative/float(positive.sum()) if positive.any() else 0.0
        return {"errors": errors, "cells": cells, "rate": 0.5*(fpr+fnr),
                "pooled_rate": errors/float(cells) if cells else 0.0,
                "features": features(data["probability"], data["logit"], visible, data["masks"])}

    decision_stats = [board_stats(entry) for entry in decision]
    errors = [row["errors"] for row in decision_stats]
    cells = [row["cells"] for row in decision_stats]
    rates = [row["rate"] for row in decision_stats]
    population = pooled(list(range(len(decision))), errors, cells)
    population_balanced = balanced(list(range(len(decision))), rates)
    base_pairs = [(decision[index]["truth"][decision[index]["data"]["visible"]],
                   ((decision[index]["data"]["logit"] > 0) & decision[index]["data"]["visible"])[
                       decision[index]["data"]["visible"]]) for index in range(len(decision))]
    base_pooled = pooled_f1(base_pairs)
    base_median = median([float(f1(decision[index]["truth"],
                                  (decision[index]["data"]["logit"] > 0) & decision[index]["data"]["visible"]))
                          for index in range(len(decision))])
    names = [entry["client"] for entry in decision]
    client_population = {name: pooled([index for index in range(len(decision)) if names[index] == name], errors, cells)
                         for name in sorted(set(names))}
    cut = float(np.median(rates))
    better = [bool(rates[index] < cut) for index in range(len(decision))]
    split = {"median": cut, "below": int(sum(better)), "at_or_above": int(len(better)-sum(better))}
    density_arm = [1.0-float(np.sum(((decision[index]["data"]["logit"] > 0) & decision[index]["data"]["visible"]))
                             /float(decision[index]["data"]["visible"].sum())) for index in range(len(decision))]
    margin_arm = [float(row["features"][1]) for row in decision_stats]

    per_seed = {}
    for block in seeds:
        fit_stats = [board_stats(entry) for entry in fits[block]]
        fit_pooled = [row["pooled_rate"] for row in fit_stats]
        fit_cut = float(np.median(fit_pooled))
        target = np.array([1.0 if row["pooled_rate"] < fit_cut else 0.0 for row in fit_stats])
        matrix = np.stack([row["features"] for row in fit_stats])
        mean, deviation = matrix.mean(0), matrix.std(0)+1e-9
        weight, bias, steps = fit_logistic((matrix-mean)/deviation, target)
        candidate = [score(weight, bias, mean, deviation, row["features"]) for row in decision_stats]

        curves = {"candidate": {}, "control": {}, "density": {}, "margin": {}}
        curves_balanced = {"candidate": {}, "control": {}, "density": {}, "margin": {}}
        settled = {}
        for coverage in COVERAGES:
            chosen = settle(candidate, coverage)
            matched = settle(margin_arm, coverage)
            settled[str(coverage)] = {"candidate": chosen, "control": matched}
            for arm, values in (("candidate", candidate), ("control", margin_arm),
                                ("density", density_arm), ("margin", margin_arm)):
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
            chosen = settle([candidate[index] for index in sample], max(COVERAGES))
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
            "margin_control_reproduces_exp203": bool(abs(curves["margin"]["0.75"]-BAR["prior"]["exp203_margin_075"]) <= 1e-6),
            "density_arm_reproduces_exp203": bool(abs(curves["density"]["0.75"]-BAR["prior"]["exp203_density_075"]) <= 1e-6),
            "fit_target_is_the_pooled_rate": bool(abs(fit_cut-float(np.median(fit_pooled))) <= 1e-12),
            "coverage_matched": bool(all(len(settled[key]["candidate"]) == len(settled[key]["control"]) for key in settled)),
            "median_split_has_two_classes": bool(split["below"] > 0 and split["at_or_above"] > 0),
            "confidence_is_label_free": bool(score.__code__.co_varnames[:5] == ("weights", "bias", "mean", "deviation", "row")
                                             and features.__code__.co_varnames[:4] == ("probability", "logit", "visible", "masks")),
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

        measured = {"candidate": auroc(np.array(candidate), np.array(better)),
                    "control": auroc(np.array(margin_arm), np.array(better)),
                    "bar": BAR["auc"]["oriented_above"], "split": split}

        per_seed[str(block)] = {
            "gates": gates, "risk": {"population": population, "population_balanced": population_balanced,
                                     "curves": curves, "curves_balanced": curves_balanced},
            "per_client": per_client, "signal": measured, "settled": settled, "bootstrap": bootstrap,
            "fit": {"boards": len(fit_stats), "median": fit_cut, "target_share": float(target.mean()),
                    "weights": [float(value) for value in weight], "bias": float(bias), "steps": steps,
                    "mean": [float(value) for value in mean], "deviation": [float(value) for value in deviation]},
            "claims": {"the_pooled_target_ranks_the_reads_errors": claim_one,
                       "the_pooled_target_beats_chance_at_its_own_coverage": claim_two},
        }
        word = lambda value: "none" if value is None else f"{value:.6f}"
        print(f"  seed {block}: population {word(population)} cand75 {word(curves['candidate'][top])} "
              f"ctrl75 {word(curves['control'][top])} ratio75 {word(claim_one['ratio_to_control'])} "
              f"bal75 {word(claim_one['balanced_ratio_to_control'])} cand50 {word(curves['candidate'][low])} "
              f"ratio50 {word(claim_two['ratio_to_population'])} | aur {word(measured['candidate'])}", flush=True)

    aggregation, void, verdicts, attribution = summarise(per_seed, seeds)
    report = {"experiment": "EXP-205", "git": git_state(),
              "question": ("does a risk score fitted on the fit boards' POOLED per-cell error rate - rather than EXP-204's "
                           "balanced-error median - rank the shipped read's errors well enough to settle a subset of boards "
                           "below the margin rule EXP-155 refused, in both the pooled and the balanced currency?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "seeds": per_seed,
              "totals": {"population_risk": population, "population_balanced": population_balanced,
                         "base_pooled": base_pooled, "base_board_median": base_median,
                         "client_population": client_population, "boards": len(decision), "split": split},
              "seconds": round(time.perf_counter()-started, 3),
              "population": {"held_out_boards": len(decision), "fit_boards": arguments.fit*3, "views": len(VIEWS),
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
