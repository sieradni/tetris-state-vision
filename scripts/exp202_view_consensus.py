"""EXP-202: three label-free views agree where the read is right (`view-consensus-confidence`).

EXP-201's kill closed the read's capacity ground, so no further accuracy card is admitted on this read family. This card takes
the abstention ground with the second of its two named objects - test-time consensus - and not the per-board risk head,
because consensus fits **nothing**, so no client or family label can enter the confidence anywhere, while a fitted risk head
re-opens the object EXP-155 refused when the read's own margin scored `0.881x` the random control against a `0.80x` bar.

Three views of one board, all at the shipped frame, all label-free:

* `v0` the read on the board's own pixels - the shipped read;
* `v1` the read on EXP-193's contrast-preserving featurisation of those pixels;
* `v2` the read on the same pixels resampled to `0.9` of their size and back.

A visible cell is settled only if all three views call it the same way; a board's confidence is the share of its visible cells
on which all three agree. Boards are ordered by confidence and the top share is settled at coverage `0.50` and `0.75`. The
risk at a coverage is the shipped read's pooled per-cell error over the settled boards, so the read is held fixed and only the
ranking varies.

`--arm control` keeps the identical reads of the identical boards and pairs each board's `v0` with the `v1`/`v2` of another
board (`202000 + block`), so only the meaning of the agreement changes, and the settled **count** is identical by construction.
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
from PIL import Image

from exp135_head_at_frame import ARCHETYPE_ORDER, f1, truth_grid
from exp138_refusal_rule import json_ready
from exp193_input_contrast import auroc, folded, git_state, median, pooled_f1, transform

BOARDS = 40
SEEDS = (0, 1, 2)
PAIR_SEED = 202000
COVERAGES = (0.50, 0.75)
RATIO = 0.80
MARGIN = 0.020
SCALE = 0.9
VIEWS = ("v0", "v1", "v2")
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "ratio": RATIO,
    "coverages": list(COVERAGES),
    "views": list(VIEWS),
    "mechanism": ("`view-consensus-confidence`: three label-free views of one board at the shipped frame - the read on the "
                  "board's own pixels, on EXP-193's contrast-preserving featurisation of those pixels, and on the same pixels "
                  "resampled to `0.9` of their size and back - and a visible cell is settled only if all three agree. A "
                  "board's confidence is the share of its visible cells on which all three agree; boards are ordered by it "
                  "and the top share is settled. The score is a function of the three view masks and nothing else: no logit, "
                  "no margin, no colour statistic, no lattice, no client name and no corpus label"),
    "control": ("`consensus_control` keeps the identical three reads of the identical `120` boards and pairs board `i`'s `v0` "
                "with the `v1` and `v2` of board `perm[i]` from one seeded permutation (`202000 + block`), so the forward "
                "count, the read, the pixels and the settled count are all fixed and only the meaning of the agreement "
                "changes"),
    "account": ("the account is that a board on which three views of the same pixels disagree is a board the read is least "
                "reliable on, so ordering by agreement must lower the settled risk below what an agreement that means "
                "nothing delivers at the same coverage. The account is checked as both claims and as the per-client clause"),
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement is a diagnostic "
                 "no deployment can compute and is not used by this card"),
    "seed_definition": ("the decision boards at 700000+client_index*1000+index are identical in every seed; nothing is fitted, "
                        "so the three seeds draw three independent control pairings (`202000 + block`) and the candidate can "
                        "differ between seeds only through threshold ties at a coverage boundary"),
    "aggregation": ("a claim is met only if all three seeds clear every component it names; the worst seed decides and no "
                    "statistic is averaged across seeds or frames"),
    "own": {"base_pooled": 0.4556379977009091, "base_board_median": 0.39801980198019804},
    "auc": {"chance": 0.5, "oriented_above": 0.520},
    "shape": {"feature_width": 64, "parameters_added": 0, "checkpoint": "unchanged", "training": "none", "fits": 0,
              "views": len(VIEWS), "inference_image": "unchanged", "scale": SCALE},
    "resolution": {"tool": "tools/power_check.py --sd 0.20 --bar 0.020", "cases": 787,
                   "per_board": 0.051200, "deciding": "the pooled cell-level risk over the settled cells"},
    "note": ("both claims are ratio claims on the pooled cell-level risk of the shipped read over the settled cells, so the "
             "read is held fixed across the candidate, the control and the population line"),
    "diagnostics": {
        "what": ("the read this card ranks, the refusal rule it does not repeat, and the bill the abstention ground carries"),
        "rows": {"shipped_pooled": 0.455638, "shipped_board_median": 0.398020, "banked_pooled": 0.540030,
                 "exp155_margin_ratio": 0.881, "exp155_bar": 0.80, "exp201_routed": {0: 0.509645, 1: 0.539523, 2: 0.514599}},
        "reproduce": "docs/exp155-abstention.json, docs/exp201-style-routed-experts.json",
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


def confidence(masks, visible):
    """A board's confidence: the share of its visible cells on which all three views agree.

    The only inputs are the three view masks and the board's visible-cell mask. No logit, no margin, no colour statistic, no
    lattice, no client name and no corpus label can reach this function - that is the card's label-free contract."""
    stacked = np.stack(masks)
    agree = np.all(stacked == stacked[0], axis=0)
    return float(agree[visible].mean()) if visible.any() else 0.0


def settle(scores, coverage):
    """The declared coverage rule: order by score, settle the top share. Ties break by board index, which is recorded."""
    count = int(round(coverage*len(scores)))
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    return order[:count]


def risk(selected, errors, cells):
    total = sum(cells[index] for index in selected)
    return float(sum(errors[index] for index in selected)/total) if total else None


def summarise(per_seed, seeds):
    names = ("the_consensus_lowers_the_settled_risk", "the_consensus_beats_chance_at_its_own_coverage")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"]) for block in seeds}}
                   for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused")) for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_consensus_lowers_the_settled_risk"]["met"] and \
            aggregation["the_consensus_beats_chance_at_its_own_coverage"]["met"]:
        attribution = "consensus-settles"
    elif aggregation["the_consensus_beats_chance_at_its_own_coverage"]["met"]:
        attribution = "consensus-beats-chance-and-not-the-control"
    else:
        attribution = "consensus-fails"
    return aggregation, bool(void), verdicts, attribution


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp202-view-consensus.json")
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
            entry = {"client": client.name, "truth": truth_grid(drawn.state), "views": {}}
            for name in VIEWS:
                entry["views"][name] = folded(read, capture, view_image(drawn.image, name), None, "native")
            repeated = folded(read, capture, drawn.image, None, "native")
            entry["repeat"] = repeated
            boards.append(entry)
        print(f"  decision {client.name} done", flush=True)
    handle.remove()

    truth = [board["truth"] for board in boards]
    visible = [board["views"]["v0"]["visible"] for board in boards]
    occupancy = [{name: (board["views"][name]["logit"] > 0) & board["views"][name]["visible"] for name in VIEWS}
                 for board in boards]
    errors = [int(np.sum((board["truth"] != occupancy[index]["v0"]) & boards[index]["views"]["v0"]["visible"]))
              for index, board in enumerate(boards)]
    cells = [int(board["views"]["v0"]["visible"].sum()) for board in boards]
    population = risk(list(range(len(boards))), errors, cells)
    base_pairs = [(board["truth"][board["views"]["v0"]["visible"]],
                   occupancy[index]["v0"][board["views"]["v0"]["visible"]]) for index, board in enumerate(boards)]
    base_pooled = pooled_f1(base_pairs)
    base_median = median([float(f1(boards[index]["truth"],
                                   occupancy[index]["v0"] & boards[index]["views"]["v0"]["visible"]))
                          for index in range(len(boards))])
    names = [board["client"] for board in boards]
    client_population = {name: risk([index for index in range(len(boards)) if names[index] == name], errors, cells)
                         for name in sorted(set(names))}
    wrong = [bool(errors[index] > 0) for index in range(len(boards))]

    per_seed = {}
    for block in seeds:
        candidate = [confidence([occupancy[index][name] for name in VIEWS], visible[index])
                     for index in range(len(boards))]
        generator = np.random.default_rng(PAIR_SEED+block)
        pairing = generator.permutation(len(boards))
        control = []
        for index in range(len(boards)):
            other = int(pairing[index])
            control.append(confidence([occupancy[index]["v0"], occupancy[other]["v1"], occupancy[other]["v2"]],
                                      visible[index]))

        curves = {"candidate": {}, "control": {}}
        settled = {}
        for coverage in COVERAGES:
            chosen = settle(candidate, coverage)
            matched = settle(control, coverage)
            settled[str(coverage)] = {"candidate": chosen, "control": matched}
            curves["candidate"][str(coverage)] = risk(chosen, errors, cells)
            curves["control"][str(coverage)] = risk(matched, errors, cells)

        per_client = {}
        for name in sorted(set(names)):
            chosen = [index for index in settled[str(max(COVERAGES))]["candidate"] if names[index] == name]
            value = risk(chosen, errors, cells)
            per_client[name] = {"settled": value, "population": client_population[name],
                                "change": None if value is None else value-client_population[name]}

        gates = {
            "base_reproduced": bool(abs(base_pooled-BAR["own"]["base_pooled"]) <= 1e-12),
            "shipped_board_median_reproduced": bool(abs(base_median-BAR["own"]["base_board_median"]) <= 1e-9),
            "view_zero_is_the_shipped_read": bool(
                all(np.array_equal(boards[index]["repeat"]["logit"], boards[index]["views"]["v0"]["logit"])
                    and np.array_equal(boards[index]["repeat"]["visible"], boards[index]["views"]["v0"]["visible"])
                    for index in range(len(boards)))),
            "coverage_matched": bool(all(len(settled[key]["candidate"]) == len(settled[key]["control"])
                                         for key in settled)),
            "confidence_is_label_free": bool(confidence.__code__.co_varnames[:2] == ("masks", "visible")),
        }

        top = str(max(COVERAGES))
        lower = {name: per_client[name]["change"] for name in per_client}
        claim_one = {"candidate": curves["candidate"][top], "control": curves["control"][top],
                     "ratio_to_control": (None if not curves["control"][top] else
                                          curves["candidate"][top]/curves["control"][top]),
                     "ratio_bar": RATIO, "per_client_change": lower, "margin": MARGIN}
        claim_one["ratio_met"] = bool(claim_one["ratio_to_control"] is not None
                                      and claim_one["ratio_to_control"] <= RATIO)
        claim_one["clients_held"] = bool(all(value is None or value <= MARGIN for value in lower.values()))
        claim_one["clears"] = bool(claim_one["ratio_met"] and claim_one["clients_held"])

        low = str(min(COVERAGES))
        claim_two = {"candidate": curves["candidate"][low], "population": population,
                     "ratio_to_population": (None if not population else curves["candidate"][low]/population),
                     "ratio_bar": RATIO}
        claim_two["clears"] = bool(claim_two["ratio_to_population"] is not None
                                   and claim_two["ratio_to_population"] <= RATIO)

        measured = {"candidate": auroc(np.array(candidate), np.array(wrong)),
                    "control": auroc(np.array(control), np.array(wrong)),
                    "bar": BAR["auc"]["oriented_above"],
                    "class_split": {"wrong": int(sum(wrong)), "clean": int(len(wrong)-sum(wrong))}}

        per_seed[str(block)] = {
            "gates": gates, "risk": {"population": population, "curves": curves},
            "per_client": per_client, "signal": measured, "settled": settled,
            "claims": {"the_consensus_lowers_the_settled_risk": claim_one,
                       "the_consensus_beats_chance_at_its_own_coverage": claim_two},
        }
        word = lambda value: "none" if value is None else f"{value:.6f}"
        print(f"  seed {block}: population {word(population)} cand75 {word(curves['candidate'][top])} "
              f"ctrl75 {word(curves['control'][top])} cand50 {word(curves['candidate'][low])} | "
              f"ratio75 {word(claim_one['ratio_to_control'])} ratio50 {word(claim_two['ratio_to_population'])} | "
              f"aur {word(measured['candidate'])}", flush=True)

    aggregation, void, verdicts, attribution = summarise(per_seed, seeds)
    report = {"experiment": "EXP-202", "git": git_state(),
              "question": ("does three-view agreement rank the shipped read's own errors well enough to settle a subset of "
                           "boards at a lower per-cell risk than a meaningless agreement at the same coverage?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "seeds": per_seed,
              "totals": {"population_risk": population, "base_pooled": base_pooled, "base_board_median": base_median,
                         "client_population": client_population, "boards": len(boards)},
              "seconds": round(time.perf_counter()-started, 3),
              "population": {"held_out_boards": len(boards), "views": list(VIEWS), "seeds": list(seeds),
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
