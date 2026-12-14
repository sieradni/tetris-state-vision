"""EXP-196: does the fit population's board population carry the client the read loses?

The read is a linear map on frozen `64`-wide features fitted on `180` boards a training client. This card changes **which
boards** those are and nothing else: from `360` candidates a client, the boards are selected so the three hole-count terciles
each contribute `60`, where a board's holes are the empty cells below a column's top filled cell.

`--arm control` permutes each client's hole counts among its own candidates before the same selection, so the board count,
the candidate pool, the cost and the tercile sizes are identical and the relation between a board's holes and its selection
is destroyed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser
from tetris_vision.state import Lattice
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import json_ready
from exp139_surface_distillation import ITERATIONS, LAMBDA, TOLERANCE, fit_logistic
from exp193_input_contrast import auroc, client_medians, folded, git_state, median, pooled_f1

RULED = ("own", "truth")
ROWS, COLUMNS = 20, 10
BOARDS = 40
CANDIDATES = 360
BUDGET = 180
PER_TERCILE = 60
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
MARGIN = 0.020
BANKED = 0.5400303927057506
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
ARMS = ("base", "truth", "mixed", "holes", "holes_control")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "mechanism": ("the truth-refit read is fitted on `180` boards a training client selected from `360` candidates so the "
                  "three hole-count terciles of that client's pool each contribute `60`: the candidates are sorted by their "
                  "own hole count (empty cells below a column's top filled cell), split at the `1/3` and `2/3` quantiles, "
                  "and `60` are taken evenly from each tercile; the boards, clients, appearance, cells, solver and the "
                  "inference image are unchanged"),
    "control": ("`holes_control` permutes each client's hole counts among its own candidates with a fixed permutation seeded "
                "by the block, then selects `60` per scrambled tercile, so the board count, candidate pool, cost and tercile "
                "sizes are identical and the relation between a board's holes and its selection is destroyed"),
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement is a "
                 "diagnostic no deployment can compute and is where a client's direction is measured"),
    "seed_definition": ("candidate boards at 600000+20000*s+client_index*1000+index, index < 360, for s in {0,1,2}; the "
                        "natural fit is the first 180 of them, the population every prior card used; the 120 held-out "
                        "boards at 700000+client_index*1000+index are identical in every seed"),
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
    "shape": {"feature_width": 64, "parameters_added": 0, "checkpoint": "unchanged", "training": "none",
              "fit_boards_per_client": BUDGET, "candidates_per_client": CANDIDATES, "per_tercile": PER_TERCILE,
              "lambda": LAMBDA, "iterations": ITERATIONS, "tolerance": TOLERANCE, "inference_image": "unchanged"},
    "note": ("the bar is the banked read plus the programme's `0.020` floor; every other figure is a committed prior the "
             "admission gates reproduce per seed at the tolerance the card that published it used"),
    "diagnostics": {
        "what": ("the hole profile of each client's boards (empty cells below a column's top filled cell), `24` boards a "
                 "client at the card's own seeds, so the card names the board population the fit is starved of before the "
                 "block"),
        "boards": 24,
        "rows": {"realmatch_tetrio_singleplayer": {"mean": 137.0, "median": 160, "q90": 179},
                 "realmatch_tetrio_tetra_league": {"mean": 126.4, "median": 143, "q90": 172},
                 "realmatch_tetrio_quickplay": {"mean": 126.9, "median": 147, "q90": 172},
                 "realmatch_fourtris": {"mean": 126.7, "median": 136, "q90": 176},
                 "realmatch_fourwide": {"mean": 141.6, "median": 154, "q90": 178},
                 "realmatch_blueprint": {"mean": 125.7, "median": 136, "q90": 167}},
        "reproduce": "scripts/exp196_board_population.py --hole-probe",
    },
}


def hole_count(grid):
    """Empty cells below a column's top filled cell, summed over the board."""
    total = 0
    for column in range(grid.shape[1]):
        filled = grid[:, column] > 0.5
        if not filled.any():
            continue
        top = int(np.nonzero(filled)[0].min())
        total += int((~filled[top:]).sum())
    return total


def terciles(values):
    """The card's three tercile boundaries."""
    return float(np.quantile(values, 1.0/3.0)), float(np.quantile(values, 2.0/3.0))


def select(values, count=PER_TERCILE):
    """`count` indices from each tercile, evenly spaced inside it, in ascending order."""
    order = np.argsort(values, kind="stable")
    low, high = terciles(values)
    groups = [order[values[order] <= low], order[(values[order] > low) & (values[order] <= high)],
              order[values[order] > high]]
    chosen = []
    for group in groups:
        if not len(group):
            continue
        take = min(count, len(group))
        positions = np.linspace(0, len(group)-1, take).round().astype(int)
        chosen.extend(int(group[position]) for position in positions)
    return sorted(set(chosen))


def hole_probe(read, boards=24):
    """The hole profile of each client's boards, no refit."""
    rows = {}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        base = 700000 if client.held_out else 600000
        counts = []
        for index in range(boards):
            seed = base+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            counts.append(hole_count(truth_grid(drawn.state)))
        values = np.array(counts, dtype=np.float64)
        rows[client.name] = {"mean": round(float(values.mean()), 1), "median": int(np.median(values)),
                             "q90": int(np.quantile(values, 0.9))}
        print(client.name, rows[client.name], flush=True)
    return rows


def summarise(per_seed, seeds):
    names = ("the_hole_stratified_fit_beats_the_banked_read", "the_control_does_not_lift")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused")) for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_hole_stratified_fit_beats_the_banked_read"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "board-population-adopts"
    elif aggregation["the_control_does_not_lift"]["met"] and all(
            per_seed[str(block)]["claims"]["the_hole_stratified_fit_beats_the_banked_read"]["pooled_beats_banked"]
            for block in seeds):
        attribution = "board-population-lifts-but-harms-a-client"
    else:
        attribution = "board-population-fails"
    spread = {}
    for frame in RULED:
        for arm in ARMS:
            values = [per_seed[str(block)]["totals"][frame][arm] for block in seeds]
            spread[f"{frame}_{arm}_pooled"] = {"values": values, "spread": float(max(values)-min(values))}
    return aggregation, bool(void), verdicts, attribution, spread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--candidates", type=int, default=CANDIDATES)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--parts", type=str, default=None)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp196-board-population.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    parser.add_argument("--hole-probe", action="store_true")
    arguments = parser.parse_args(argv)
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())

    if arguments.parts:
        parts = [json.loads(Path(name).read_text(encoding="utf-8"))
                 for name in arguments.parts.split(",") if name.strip()]
        per_seed, population, elapsed = {}, None, 0.0
        for part in parts:
            per_seed.update(part["seeds"])
            population = population or part["population"]
            elapsed += float(part.get("seconds", 0.0))
        merged = tuple(sorted(int(block) for block in per_seed))
        if population is not None:
            population = dict(population, seeds=list(merged))
        aggregation, void, verdicts, attribution, spread = summarise(per_seed, merged)
        report = {"experiment": "EXP-196", "git": git_state(), "question": parts[0]["question"],
                  "shipping_frame": BAR["ships_at"], "bar": BAR, "void": void, "verdicts": verdicts,
                  "attribution": attribution, "aggregation": aggregation, "spread": spread,
                  "seeds": per_seed, "seconds": round(elapsed, 3),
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

    if arguments.hole_probe:
        print(json.dumps(hole_probe(read), indent=1))
        handle.remove()
        return 0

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
                placement = None if frame == "own" else granted
                entry["frames"][frame] = {"native": folded(read, capture, drawn.image, placement, "native"), "truth": truth}
            decision_rows.append(entry)
        print(f"  decision {client.name} done", flush=True)

    per_seed = {}
    for block in seeds:
        rows = []
        for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
            if client.held_out:
                continue
            for index in range(arguments.candidates):
                seed = 600000+SEED_OFFSET*block+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                entry = {"label": truth_grid(drawn.state), "own": {}, "truth": {}}
                entry["own"]["native"] = folded(read, capture, drawn.image, None, "native")
                entry["truth"]["native"] = folded(read, capture, drawn.image, granted_lattice(drawn.state), "native")
                rows.append(entry)
            print(f"  seed {block} candidates {client.name}", flush=True)

        def stack(entries, frame, mode):
            return np.concatenate([row[frame][mode]["features"][row[frame][mode]["visible"].ravel()] for row in entries])

        def labels(entries, frame, mode):
            return np.concatenate([row["label"].ravel()[row[frame][mode]["visible"].ravel()]
                                   for row in entries]).astype(np.float64)

        per_client = len(rows)//len(training)
        holes = np.array([hole_count(row["label"]) for row in rows], dtype=np.float64)
        natural = [index for index in range(len(rows)) if index % per_client < BUDGET]
        chosen = []
        scrambled = []
        for client_index in range(len(training)):
            block_rows = list(range(client_index*per_client, (client_index+1)*per_client))
            values = holes[block_rows]
            chosen.extend(block_rows[position] for position in select(values))
            generator = np.random.default_rng(196000+block*100+client_index)
            shuffled = values.copy()
            generator.shuffle(shuffled)
            scrambled.extend(block_rows[position] for position in select(shuffled))
        chosen, scrambled = sorted(chosen), sorted(scrambled)

        spaces = {}
        for arm, entries in (("truth", [rows[index] for index in natural]),
                             ("holes", [rows[index] for index in chosen]),
                             ("holes_control", [rows[index] for index in scrambled])):
            own = stack(entries, "own", "native")
            mean, deviation = own.mean(0), own.std(0)+1e-9
            weight, bias, steps = fit_logistic((own-mean)/deviation, labels(entries, "own", "native"))
            spaces[arm] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation, "steps": steps}
        entries = [rows[index] for index in natural]
        union = np.concatenate([stack(entries, "own", "native"), stack(entries, "truth", "native")])
        union_mean, union_deviation = union.mean(0), union.std(0)+1e-9
        weight, bias, steps = fit_logistic((union-union_mean)/union_deviation,
                                           np.concatenate([labels(entries, "own", "native"),
                                                           labels(entries, "truth", "native")]))
        spaces["mixed"] = {"weight": weight, "bias": bias, "mean": union_mean,
                           "deviation": union_deviation, "steps": steps}

        boards = []
        pooled = {frame: {arm: [] for arm in ARMS} for frame in RULED}
        scores = {frame: {arm: {name: [] for name in CLIENTS}
                          for arm in ("base", "mixed", "holes", "holes_control")} for frame in RULED}
        for row in decision_rows:
            name = row["client"]
            record = {"client": name, "held_out": True, "arms": {}}
            for frame in RULED:
                data = row["frames"][frame]
                truth, visible = data["truth"], data["native"]["visible"]
                predicted = (data["native"]["logit"] > 0) & visible
                record["arms"][frame] = {"f1_base": float(f1(truth, predicted))}
                pooled[frame]["base"].append((truth[visible], predicted[visible]))
                scores[frame]["base"][name].append((data["native"]["logit"][visible].ravel(), truth[visible].ravel()))
                for arm in ("truth", "mixed", "holes", "holes_control"):
                    space = spaces[arm]
                    matrix = (data["native"]["features"]-space["mean"])/space["deviation"]
                    logits = (matrix @ space["weight"]+space["bias"]).reshape(truth.shape)
                    chosen_cells = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, chosen_cells))
                    pooled[frame][arm].append((truth[visible], chosen_cells[visible]))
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

        candidate = {"pooled": totals["own"]["holes"], "banked": BANKED, "bar": BANKED+MARGIN,
                     "pooled_beats_banked": bool(totals["own"]["holes"] >= BANKED+MARGIN),
                     "client_median_change_vs_banked": {
                         name: float(totals["own"]["holes_client_median"][name]
                                     - BAR["banked"]["client_median"][name][block]) for name in CLIENTS},
                     "fourwide_auroc": measured["truth"]["holes"]["realmatch_fourwide"],
                     "fourwide_bar": BAR["auc"]["oriented_above"]}
        candidate["no_client_harmed"] = bool(
            all(value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_above_chance"] = bool(candidate["fourwide_auroc"] is not None
                                                  and candidate["fourwide_auroc"] >= BAR["auc"]["oriented_above"])
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_above_chance"])

        control = {"holes_minus_control": float(totals["own"]["holes"]-totals["own"]["holes_control"]),
                   "margin": MARGIN}
        control["clears"] = bool(control["holes_minus_control"] >= MARGIN)

        per_seed[str(block)] = {
            "gates": gates, "totals": totals, "signal": measured,
            "claims": {"the_hole_stratified_fit_beats_the_banked_read": candidate,
                       "the_control_does_not_lift": control},
            "fit": {arm: {"steps": spaces[arm]["steps"]} for arm in spaces},
            "selection": {"chosen": chosen, "scrambled": scrambled,
                          "holes_chosen_mean": float(holes[chosen].mean()),
                          "holes_natural_mean": float(holes[natural].mean()),
                          "holes_scrambled_mean": float(holes[scrambled].mean())},
        }
        print(f"  seed {block}: base own {totals['own']['base']:.6f} truth {totals['own']['truth']:.6f} "
              f"holes {totals['own']['holes']:.6f} control {totals['own']['holes_control']:.6f} | "
              f"fourwide aur {candidate['fourwide_auroc']}", flush=True)

    handle.remove()
    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {"experiment": "EXP-196", "git": git_state(),
              "question": ("does selecting the fit's boards so every hole-count tercile contributes equally carry the client "
                           "whose boards are the sparsest, and beat the banked read?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "spread": spread,
              "seeds": per_seed, "seconds": round(time.perf_counter()-started, 3),
              "population": {"fit_clients": [client.name for client in training],
                             "candidates_per_client": arguments.candidates,
                             "fit_boards_per_client": BUDGET,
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
