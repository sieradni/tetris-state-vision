"""EXP-203: the read is more reliable where the board is emptier (`density-confidence`).

EXP-202 closed the view-consensus confidence and named its cause: three views agree most on **dense** boards, which is where
the read's errors concentrate, so agreement ranked the settled boards wrongly. The residual evidence points at density itself,
read the other way round. This card takes that and not a fitted risk head, because the read's own predicted occupancy share
is the one label-free per-board statistic the measurement says carries the error signal, and it needs no fit, no second view
and no label of any kind.

* **candidate** `density`: confidence `1 - occupied visible cells / visible cells` from the shipped read's own output;
* **control** `margin`: the mean `|logit|` over visible cells - EXP-155's refusal rule, the one the record already measured at
  `0.881x` the random control against a `0.80x` bar.

Both arms are the same read, the same forward pass and the same boards; only the ranking statistic differs, and the settled
count is identical by construction. The settled risk is reported in two currencies - the pooled per-cell error, and the
balanced error `(FPR + FNR)/2` averaged over settled boards - so a confidence that only picks sparse boards cannot pass by
class balance. The kill is priced on the per-board error rate at its median (V-419), which always carries both classes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, truth_grid
from exp138_refusal_rule import json_ready
from exp193_input_contrast import auroc, folded, git_state, median, pooled_f1

BOARDS = 40
SEEDS = (0, 1, 2)
BOOT_SEED = 203000
COVERAGES = (0.50, 0.75)
RATIO = 0.80
MARGIN = 0.020
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "ratio": RATIO,
    "coverages": list(COVERAGES),
    "mechanism": ("`density-confidence`: the shipped read decides the board at the shipped frame and the board's confidence "
                  "is `1 - occupied visible cells / visible cells`, so the emptier the board the more the read is trusted. "
                  "The score is a function of the read's own occupancy and visible masks and nothing else: no logit, no "
                  "margin, no colour statistic, no lattice, no client name and no corpus label, and nothing is fitted"),
    "control": ("`margin_control` uses the identical read, the identical forward pass and the identical boards and ranks them "
                "by the mean `|logit|` over visible cells - EXP-155's refusal rule, measured at `0.881x` the random control "
                "against a `0.80x` bar - so only the confidence source changes and the settled count is identical by "
                "construction"),
    "account": ("the account is that EXP-202 measured the read's errors concentrating on dense boards, so ranking by the "
                "read's own occupancy share must lower the settled risk in both currencies below what the refused margin "
                "rule delivers at the same coverage. The account is checked as both claims and as the per-client clause"),
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement is a diagnostic "
                 "no deployment can compute and is not used by this card"),
    "seed_definition": ("the decision boards at 700000+client_index*1000+index are identical in every seed and both arms are "
                        "deterministic, so the three seeds are three seeded bootstrap resamples of the `120` boards "
                        "(`203000 + block`) that report the settled risk and its ratio with a spread; the claims are decided "
                        "on the full population and are identical across seeds by construction"),
    "aggregation": ("a claim is met only if all three seeds clear every component it names; the worst seed decides and no "
                    "statistic is averaged across seeds or frames"),
    "own": {"base_pooled": 0.4556379977009091, "base_board_median": 0.39801980198019804},
    "auc": {"chance": 0.5, "oriented_above": 0.520,
            "label": "this board's error rate is below the population median (the split always carries both classes)"},
    "shape": {"feature_width": 64, "parameters_added": 0, "checkpoint": "unchanged", "training": "none", "fits": 0,
              "views": 1, "inference_image": "unchanged"},
    "resolution": {"tool": "tools/power_check.py --sd 0.20 --bar 0.020", "cases": 787,
                   "per_board": 0.051200, "deciding": "the pooled cell-level error over the settled cells"},
    "note": ("both claims are ratio claims on the settled cells in two currencies, so the read is held fixed across the "
             "candidate, the control and the population line"),
    "diagnostics": {
        "what": ("the read this card ranks, the rule it must beat, and the measurement that pointed at density"),
        "rows": {"shipped_pooled": 0.455638, "shipped_board_median": 0.398020, "banked_pooled": 0.540030,
                 "exp202_population_risk": 0.217042, "exp202_candidate_075": 0.221056,
                 "exp202_control_075": {0: 0.231222, 1: 0.224222, 2: 0.219611},
                 "exp155_margin_ratio": 0.881, "exp155_bar": 0.80},
        "reproduce": "docs/exp202-view-consensus.json, docs/exp155-abstention.json",
    },
}


def confidence(occupancy, visible):
    """A board's confidence: `1 - occupied share` over its visible cells. The only inputs are the read's own masks.

    No logit, no margin, no colour statistic, no lattice, no client name and no corpus label can reach this function - that is
    the card's label-free contract, and the guard test pins it."""
    share = float(np.sum(occupancy & visible))/float(np.sum(visible)) if visible.any() else 0.0
    return 1.0-share


def settle(scores, coverage):
    """The declared coverage rule: order by score, settle the top share. Ties break by board index, which is recorded."""
    count = int(round(coverage*len(scores)))
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    return order[:count]


def pooled(selected, errors, cells):
    total = sum(cells[index] for index in selected)
    return float(sum(errors[index] for index in selected)/total) if total else None


def balanced(selected, rates):
    return float(np.mean([rates[index] for index in selected])) if selected else None


def summarise(per_seed, seeds):
    names = ("the_density_ranks_the_reads_errors", "the_density_beats_chance_at_its_own_coverage")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"]) for block in seeds}}
                   for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused")) for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_density_ranks_the_reads_errors"]["met"] and \
            aggregation["the_density_beats_chance_at_its_own_coverage"]["met"]:
        attribution = "density-settles"
    elif aggregation["the_density_beats_chance_at_its_own_coverage"]["met"]:
        attribution = "density-beats-chance-and-not-the-control"
    else:
        attribution = "density-fails"
    return aggregation, bool(void), verdicts, attribution


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp203-density-confidence.json")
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

    started = time.perf_counter()
    boards = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            data = folded(read, capture, drawn.image, None, "native")
            boards.append({"client": client.name, "truth": truth_grid(drawn.state), "data": data})
        print(f"  decision {client.name} done", flush=True)
    handle.remove()

    truth = [board["truth"] for board in boards]
    visible = [board["data"]["visible"] for board in boards]
    logit = [board["data"]["logit"] for board in boards]
    occupancy = [(logit[index] > 0) & visible[index] for index in range(len(boards))]
    errors = [int(np.sum((truth[index] != occupancy[index]) & visible[index])) for index in range(len(boards))]
    cells = [int(visible[index].sum()) for index in range(len(boards))]
    rates = []
    for index in range(len(boards)):
        positive = truth[index] & visible[index]
        negative = (~truth[index]) & visible[index]
        false_positive = int(np.sum(occupancy[index] & negative))
        false_negative = int(np.sum((~occupancy[index]) & positive))
        fpr = false_positive/float(negative.sum()) if negative.any() else 0.0
        fnr = false_negative/float(positive.sum()) if positive.any() else 0.0
        rates.append(0.5*(fpr+fnr))
    population = pooled(list(range(len(boards))), errors, cells)
    population_balanced = balanced(list(range(len(boards))), rates)
    base_pairs = [(truth[index][visible[index]], occupancy[index][visible[index]]) for index in range(len(boards))]
    base_pooled = pooled_f1(base_pairs)
    base_median = median([float(f1(truth[index], occupancy[index] & visible[index])) for index in range(len(boards))])
    names = [board["client"] for board in boards]
    client_population = {name: pooled([index for index in range(len(boards)) if names[index] == name], errors, cells)
                         for name in sorted(set(names))}

    candidate = [confidence(occupancy[index], visible[index]) for index in range(len(boards))]
    control = [float(np.mean(np.abs(logit[index][visible[index]]))) if visible[index].any() else 0.0
               for index in range(len(boards))]
    recomputed = [1.0-float(np.sum(occupancy[index] & visible[index]))/float(np.sum(visible[index]))
                  for index in range(len(boards))]
    cut = float(np.median(rates))
    better = [bool(rates[index] < cut) for index in range(len(boards))]
    split = {"median": cut, "below": int(sum(better)), "at_or_above": int(len(better)-sum(better))}

    per_seed = {}
    for block in seeds:
        curves = {"candidate": {}, "control": {}}
        curves_balanced = {"candidate": {}, "control": {}}
        settled = {}
        for coverage in COVERAGES:
            chosen = settle(candidate, coverage)
            matched = settle(control, coverage)
            settled[str(coverage)] = {"candidate": chosen, "control": matched}
            curves["candidate"][str(coverage)] = pooled(chosen, errors, cells)
            curves["control"][str(coverage)] = pooled(matched, errors, cells)
            curves_balanced["candidate"][str(coverage)] = balanced(chosen, rates)
            curves_balanced["control"][str(coverage)] = balanced(matched, rates)

        per_client = {}
        for name in sorted(set(names)):
            chosen = [index for index in settled[str(max(COVERAGES))]["candidate"] if names[index] == name]
            value = pooled(chosen, errors, cells)
            per_client[name] = {"settled": value, "population": client_population[name],
                                "change": None if value is None else value-client_population[name]}

        generator = np.random.default_rng(BOOT_SEED+block)
        draws = []
        for _ in range(200):
            sample = generator.integers(0, len(boards), len(boards))
            chosen = settle([candidate[index] for index in sample], max(COVERAGES))
            matched = settle([control[index] for index in sample], max(COVERAGES))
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
            "density_is_the_reads_own_output": bool(np.allclose(np.array(candidate), np.array(recomputed), atol=0.0)),
            "coverage_matched": bool(all(len(settled[key]["candidate"]) == len(settled[key]["control"]) for key in settled)),
            "median_split_has_two_classes": bool(split["below"] > 0 and split["at_or_above"] > 0),
            "confidence_is_label_free": bool(confidence.__code__.co_varnames[:2] == ("occupancy", "visible")),
        }

        top = str(max(COVERAGES))
        low = str(min(COVERAGES))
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
                    "control": auroc(np.array(control), np.array(better)),
                    "bar": BAR["auc"]["oriented_above"], "split": split}

        per_seed[str(block)] = {
            "gates": gates, "risk": {"population": population, "population_balanced": population_balanced,
                                     "curves": curves, "curves_balanced": curves_balanced},
            "per_client": per_client, "signal": measured, "settled": settled, "bootstrap": bootstrap,
            "claims": {"the_density_ranks_the_reads_errors": claim_one,
                       "the_density_beats_chance_at_its_own_coverage": claim_two},
        }
        word = lambda value: "none" if value is None else f"{value:.6f}"
        print(f"  seed {block}: population {word(population)} cand75 {word(curves['candidate'][top])} "
              f"ctrl75 {word(curves['control'][top])} ratio75 {word(claim_one['ratio_to_control'])} "
              f"bal75 {word(claim_one['balanced_ratio_to_control'])} cand50 {word(curves['candidate'][low])} "
              f"ratio50 {word(claim_two['ratio_to_population'])} | aur {word(measured['candidate'])}", flush=True)

    aggregation, void, verdicts, attribution = summarise(per_seed, seeds)
    report = {"experiment": "EXP-203", "git": git_state(),
              "question": ("does the read's own predicted occupancy share rank its errors well enough to settle a subset of "
                           "boards at a lower risk than the refused margin rule at the same coverage, in both the pooled and "
                           "the balanced currency?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "seeds": per_seed,
              "totals": {"population_risk": population, "population_balanced": population_balanced,
                         "base_pooled": base_pooled, "base_board_median": base_median,
                         "client_population": client_population, "boards": len(boards), "split": split},
              "seconds": round(time.perf_counter()-started, 3),
              "population": {"held_out_boards": len(boards), "views": 1, "seeds": list(seeds),
                             "clients": sorted(set(names))}}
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
