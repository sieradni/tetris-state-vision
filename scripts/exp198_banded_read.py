"""EXP-198: capacity allocated by the cell's own neighbourhood structure, not added globally.

The read is a linear map on `64` frozen features. EXP-197 added `120` global interaction terms and charged `fourtris` and
`blueprint` for them. This card spends capacity *conditionally*: the read's own predicted map (label-free, the shipped head at
the shipped frame) gives every cell a neighbour count `s` in `0..8`, and four declared bands - `s = 0`, `s in {1,2}`,
`s in {3,5}`, `s in {6,8}` - each get their own `Linear(64,1)` fitted on the same rows with the same solver. A cell in a
well-separated region is read by a map that only ever saw that region.

`--arm control` keeps the four band sizes and the same rows but assigns cells to bands by a seeded random permutation, so the
model has the same size on the same rows and the structure is destroyed.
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
BOARDS = 40
BUDGET = 180
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
WIDTH = 64
EDGES = (1, 3, 6)
BANDS = 4
MARGIN = 0.020
BANKED = 0.5400303927057506
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
ARMS = ("base", "truth", "mixed", "banded", "banded_control")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "mechanism": ("the read's own predicted map at the shipped frame gives every cell a neighbour count `s` in `0..8`; four "
                  "declared bands (`s = 0`, `s in {1,2}`, `s in {3,5}`, `s in {6,8}`) each get their own `Linear(64,1)` fitted "
                  "on the fit rows that fall in that band with the line's published solver, so capacity is allocated "
                  "conditionally and a well-separated region is read by a map that only saw that region"),
    "control": ("`banded_control` keeps the four band sizes and the same fit rows but assigns cells to bands by a seeded "
                "random permutation, so the model has the same size on the same rows and the neighbourhood structure is "
                "destroyed"),
    "account": ("the card's stated account is that a single global map spends shared capacity on cells that are already well "
                "separated, which is why EXP-197's global interaction terms charged `fourtris` and `blueprint`; the account "
                "predicts the base read's residual is concentrated in the high-structure bands and that the banded read gains "
                "there without losing more than the bound on any client, and the report records per-band F1 for `base` and "
                "`banded` so the account is checked rather than asserted"),
    "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the granted placement is a "
                 "diagnostic no deployment can compute and is where a client's direction is measured"),
    "seed_definition": ("fit-data draw: training boards at 600000+20000*s+client_index*1000+index, index < 180, for "
                        "s in {0,1,2}; the 120 held-out boards at 700000+client_index*1000+index are identical in every "
                        "seed, and the read is fitted by deterministic Newton from zero"),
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
    "shape": {"feature_width": WIDTH, "parameters_added": 0, "checkpoint": "unchanged", "training": "none",
              "maps": BANDS, "band_edges": list(EDGES), "lambda": LAMBDA, "iterations": ITERATIONS,
              "tolerance": TOLERANCE, "inference_image": "unchanged"},
    "note": ("the bar is the banked read plus the programme's `0.020` floor; every other figure is a committed prior the "
             "admission gates reproduce per seed at the tolerance the card that published it used"),
    "diagnostics": {
        "what": ("the board median and the shipped read the capacity gap is measured against, quoted from the committed "
                 "reports rather than recomputed here"),
        "rows": {"exp193_board_median": 0.633031, "shipped_board_median": 0.398020, "banked_pooled": 0.540030},
        "reproduce": "docs/exp193-input-contrast.json, docs/exp194-appearance-fit.json",
    },
}


def neighbour_counts(mask):
    """The number of occupied cells among each cell's eight neighbours, on a `20 x 10` map."""
    total = np.zeros(mask.shape, dtype=int)
    rows, columns = mask.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.zeros(mask.shape, dtype=int)
            source_y = slice(max(0, dy), rows+min(0, dy))
            target_y = slice(max(0, -dy), rows+min(0, -dy))
            source_x = slice(max(0, dx), columns+min(0, dx))
            target_x = slice(max(0, -dx), columns+min(0, -dx))
            shifted[target_y, target_x] = mask[source_y, source_x]
            total += shifted
    return total


def band_of(counts):
    """The card's four declared bands, fixed before the run."""
    return np.digitize(counts, EDGES)


def summarise(per_seed, seeds):
    names = ("the_banded_read_beats_the_banked_read", "the_control_does_not_lift")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused")) for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_banded_read_beats_the_banked_read"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "capacity-adopts"
    elif aggregation["the_control_does_not_lift"]["met"] and all(
            per_seed[str(block)]["claims"]["the_banded_read_beats_the_banked_read"]["pooled_beats_banked"]
            for block in seeds):
        attribution = "capacity-lifts-but-harms-a-client"
    else:
        attribution = "capacity-fails"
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
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--parts", type=str, default=None)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp198-banded-read.json")
    parser.add_argument("--overwrite-existing", action="store_true")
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
        report = {"experiment": "EXP-198", "git": git_state(), "question": parts[0]["question"],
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
            for index in range(arguments.budget):
                seed = 600000+SEED_OFFSET*block+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                entry = {"label": truth_grid(drawn.state), "own": {}, "truth": {}}
                entry["own"]["native"] = folded(read, capture, drawn.image, None, "native")
                entry["truth"]["native"] = folded(read, capture, drawn.image, granted_lattice(drawn.state), "native")
                rows.append(entry)
            print(f"  seed {block} fit corpus {client.name}", flush=True)

        def stack(entries, frame, mode):
            return np.concatenate([row[frame][mode]["features"][row[frame][mode]["visible"].ravel()] for row in entries])

        def labels(entries, frame, mode):
            return np.concatenate([row["label"].ravel()[row[frame][mode]["visible"].ravel()]
                                   for row in entries]).astype(np.float64)

        def bands(entries, frame, mode):
            values = []
            for row in entries:
                data = row[frame][mode]
                predicted = ((data["logit"] > 0) & data["visible"]).astype(int)
                values.append(band_of(neighbour_counts(predicted)).ravel()[data["visible"].ravel()])
            return np.concatenate(values)

        own = stack(rows, "own", "native")
        exact = stack(rows, "truth", "native")
        truth_own = labels(rows, "own", "native")
        truth_exact = labels(rows, "truth", "native")
        own_band = bands(rows, "own", "native")
        mean, deviation = own.mean(0), own.std(0)+1e-9
        standard = (own-mean)/deviation
        counts = [int((own_band == band).sum()) for band in range(BANDS)]
        generator = np.random.default_rng(198000+block)
        shuffled = generator.permutation(len(own_band))
        control_band = np.empty_like(own_band)
        start = 0
        for band, count in enumerate(counts):
            control_band[shuffled[start:start+count]] = band
            start += count

        spaces = {}
        weight, bias, steps = fit_logistic(standard, truth_own)
        spaces["truth"] = {"maps": [(weight, bias)], "mean": mean, "deviation": deviation, "steps": steps,
                           "design": "banded"}
        union = np.concatenate([own, exact])
        union_mean, union_deviation = union.mean(0), union.std(0)+1e-9
        weight, bias, steps = fit_logistic((union-union_mean)/union_deviation,
                                           np.concatenate([truth_own, truth_exact]))
        spaces["mixed"] = {"maps": [(weight, bias)], "mean": union_mean, "deviation": union_deviation,
                           "steps": steps, "design": "banded"}
        for arm, assignment in (("banded", own_band), ("banded_control", control_band)):
            maps, steps = [], []
            for band in range(BANDS):
                chosen = assignment == band
                weight, bias, used = fit_logistic(standard[chosen], truth_own[chosen])
                maps.append((weight, bias))
                steps.append(used)
            spaces[arm] = {"maps": maps, "mean": mean, "deviation": deviation, "steps": steps, "design": "banded"}

        boards = []
        pooled = {frame: {arm: [] for arm in ARMS} for frame in RULED}
        scores = {frame: {arm: {name: [] for name in CLIENTS}
                          for arm in ("base", "mixed", "banded", "banded_control")} for frame in RULED}
        banded_cells = {frame: {arm: {band: [] for band in range(BANDS)}
                                for arm in ("base", "banded")} for frame in RULED}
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
                assignment = band_of(neighbour_counts(((data["native"]["logit"] > 0) & visible).astype(int)))
                for band in range(BANDS):
                    chosen = visible & (assignment == band)
                    if chosen.any():
                        banded_cells[frame]["base"][band].append((truth[chosen], predicted[chosen]))
                for arm in ("truth", "mixed", "banded", "banded_control"):
                    space = spaces[arm]
                    matrix = (data["native"]["features"]-space["mean"])/space["deviation"]
                    if space["design"] == "banded" and len(space["maps"]) > 1:
                        flat = np.zeros(truth.size, dtype=np.float64)
                        cell_band = assignment.ravel()
                        for band, (weight, bias) in enumerate(space["maps"]):
                            chosen = cell_band == band
                            if chosen.any():
                                flat[chosen] = matrix[chosen] @ weight+bias
                        logits = flat.reshape(truth.shape)
                    else:
                        weight, bias = space["maps"][0]
                        logits = (matrix @ weight+bias).reshape(truth.shape)
                    chosen = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, chosen))
                    pooled[frame][arm].append((truth[visible], chosen[visible]))
                    if arm in scores[frame]:
                        scores[frame][arm][name].append((logits[visible].ravel(), truth[visible].ravel()))
                    if arm == "banded":
                        for band in range(BANDS):
                            picked = visible & (assignment == band)
                            if picked.any():
                                banded_cells[frame]["banded"][band].append((truth[picked], chosen[picked]))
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

        profile = {frame: {arm: {str(band): (None if not banded_cells[frame][arm][band] else pooled_f1(
            banded_cells[frame][arm][band])) for band in range(BANDS)} for arm in ("base", "banded")}
            for frame in RULED}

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

        candidate = {"pooled": totals["own"]["banded"], "banked": BANKED, "bar": BANKED+MARGIN,
                     "pooled_beats_banked": bool(totals["own"]["banded"] >= BANKED+MARGIN),
                     "client_median_change_vs_banked": {
                         name: float(totals["own"]["banded_client_median"][name]
                                     - BAR["banked"]["client_median"][name][block]) for name in CLIENTS},
                     "fourwide_auroc": measured["truth"]["banded"]["realmatch_fourwide"],
                     "fourwide_bar": BAR["auc"]["oriented_above"]}
        candidate["no_client_harmed"] = bool(
            all(value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_above_chance"] = bool(candidate["fourwide_auroc"] is not None
                                                  and candidate["fourwide_auroc"] >= BAR["auc"]["oriented_above"])
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_above_chance"])

        control = {"banded_minus_control": float(totals["own"]["banded"]-totals["own"]["banded_control"]),
                   "margin": MARGIN}
        control["clears"] = bool(control["banded_minus_control"] >= MARGIN)

        per_seed[str(block)] = {
            "gates": gates, "totals": totals, "signal": measured, "bands": profile,
            "band_counts": counts,
            "claims": {"the_banded_read_beats_the_banked_read": candidate,
                       "the_control_does_not_lift": control},
            "fit": {arm: {"steps": spaces[arm]["steps"], "design": spaces[arm]["design"]} for arm in spaces},
        }
        print(f"  seed {block}: base own {totals['own']['base']:.6f} truth {totals['own']['truth']:.6f} "
              f"banded {totals['own']['banded']:.6f} control {totals['own']['banded_control']:.6f} | "
              f"fourwide aur {candidate['fourwide_auroc']} | bands {counts}", flush=True)

    handle.remove()
    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {"experiment": "EXP-198", "git": git_state(),
              "question": ("does capacity allocated by the cell's own neighbourhood structure - four declared bands, a map "
                           "each - beat the banked read without charging the clients a global map charges?"),
              "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void), "verdicts": verdicts,
              "attribution": attribution, "aggregation": aggregation, "spread": spread,
              "seeds": per_seed, "seconds": round(time.perf_counter()-started, 3),
              "population": {"fit_clients": [client.name for client in training],
                             "fit_boards_per_client": arguments.budget,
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
