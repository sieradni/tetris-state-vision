"""EXP-194: does the fit population's appearance diversity carry the per-client direction?

The read is a linear map on frozen `64`-wide features, fitted on `540` boards a seed - one appearance per client. This card
adds a photometric-jittered copy of every fit board to the fit rows and nothing else:

    J(I) = clip(0.85 * I[channel permutation] + 0.10 * 255, 0, 255)

with the permutation and the gain fixed here, applied to the *fit* images only. The deployed path is untouched: the read
still sees the unmodified image at inference, so this is a corpus mechanism and not an input featurisation.

`--arm control` fits on the same extra rows with the truth grid flipped top-to-bottom, so the extra rows are real pixels at
the same cost and their labels belong to the wrong cells.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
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
from exp139_surface_distillation import fit_logistic
from exp141_column_context import design
from exp193_input_contrast import auroc, client_medians, folded, git_state, median, pooled_f1

RULED = ("own", "truth")
ROWS, COLUMNS = 20, 10
CELLS = ROWS*COLUMNS
BOARDS = 40
BUDGET = 180
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
GAIN = 0.85
OFFSET = 0.10
PERMUTATION = (2, 0, 1)
MARGIN = 0.020
BANKED = 0.5400303927057506
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
ARMS = ("base", "truth", "mixed", "jitter", "jitter_control")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "mechanism": (f"the truth-refit read is fitted on the `540` native fit rows **plus** a photometric-jittered copy of "
                   f"each fit board, `J(I) = clip({GAIN}*I[channel permutation {PERMUTATION}] + {OFFSET}*255, 0, 255)`, "
                   "so the fit population carries appearance diversity the deployed path never sees; the encoder, head, "
                   "checkpoint, training length and the inference image are unchanged"),
    "control": ("`jitter_control` fits on the identical extra rows at the identical cost with the truth grid flipped "
                "top-to-bottom, so the extra rows are real pixels whose labels belong to the wrong cells"),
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
              "exp144_mixed_exact_blueprint": {0: 0.873993, 1: 0.875370, 2: 0.870006},
              "exp193_featurisation_own": {0: 0.565487, 1: 0.561734, 2: 0.570539}},
    "banked": {"pooled": BANKED,
               "client_median": {"realmatch_fourtris": {0: 0.708277, 1: 0.702022, 2: 0.701795},
                                 "realmatch_fourwide": {0: 0.401248, 1: 0.40483, 2: 0.390751},
                                 "realmatch_blueprint": {0: 0.687293, 1: 0.692121, 2: 0.691608}}},
    "auc": {"chance": 0.5, "oriented_above": 0.520},
    "shape": {"feature_width": 64, "parameters_added": 0, "checkpoint": "unchanged", "training": "none",
              "fit_rows_per_client": 360, "native_rows_per_client": 180, "jitter_rows_per_client": 180,
              "gain": GAIN, "offset": OFFSET, "permutation": list(PERMUTATION),
              "inference_image": "unchanged"},
    "note": ("the bar is the banked read plus the programme's `0.020` floor; every other figure is a committed prior the "
             "admission gates reproduce per seed at the tolerance the card that published it used"),
    "diagnostics": {
        "what": ("the shipped head's own read (`logit > 0`, no refit) on the held-out boards at the shipped frame, native "
                 "and jittered, so the card states before the block whether the jitter is a legible image at all"),
        "boards": 60,
        "rows": {"native": 0.4758, "jittered": 0.4436},
        "reproduce": "scripts/exp194_appearance_fit.py --legibility",
    },
}


def jitter(image):
    """The card's photometric jitter, applied to fit images only."""
    values = np.asarray(image.convert("RGB"), dtype=np.float64)
    shifted = values[:, :, list(PERMUTATION)]*GAIN + OFFSET*255.0
    return Image.fromarray(np.clip(shifted, 0.0, 255.0).round().astype(np.uint8), "RGB")


def legibility(read, boards=60):
    """The shipped head's own read on the native and the jittered image, no refit."""
    rows = {}
    for name, function in (("native", lambda image: image.convert("RGB")), ("jittered", jitter)):
        tp = wrong_positive = missed = 0.0
        for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
            if not client.held_out:
                continue
            for index in range(boards//len([c for c in REAL_MATCH_CLIENTS_V4 if c.held_out])):
                seed = 700000+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = __import__("tetris_vision.runtime", fromlist=["prepare_image"]).prepare_image(
                    function(drawn.image), max_side=read.max_side)
                from tetris_vision.runtime import cell_read, run_model
                cells = cell_read(run_model(read.model, prepared), prepared)
                visible = cells["visible"].numpy()
                predicted = (cells["logits"].numpy() > 0) & visible
                truth = truth_grid(drawn.state)
                tp += float((predicted & (truth > 0.5) & visible).sum())
                wrong_positive += float((predicted & (truth < 0.5) & visible).sum())
                missed += float((~predicted & (truth > 0.5) & visible).sum())
        rows[name] = round(2*tp/max(2*tp+wrong_positive+missed, 1.0), 4)
        print(name, rows[name], flush=True)
    return rows


def summarise(per_seed, seeds):
    names = ("the_jittered_fit_beats_the_banked_read", "the_control_does_not_lift")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused")) for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_jittered_fit_beats_the_banked_read"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "appearance-fit-adopts"
    elif aggregation["the_control_does_not_lift"]["met"] and all(
            per_seed[str(block)]["claims"]["the_jittered_fit_beats_the_banked_read"]["pooled_beats_banked"]
            for block in seeds):
        attribution = "appearance-fit-lifts-but-harms-a-client"
    else:
        attribution = "appearance-fit-fails"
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
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp194-appearance-fit.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    parser.add_argument("--legibility", action="store_true")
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
        report = {"experiment": "EXP-194", "git": git_state(), "question": parts[0]["question"],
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

    if arguments.legibility:
        print(json.dumps(legibility(read), indent=1))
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
                entry["frames"][frame] = {"native": folded(read, capture, drawn.image, placement, "native")}
                entry["frames"][frame]["truth"] = truth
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
                entry["own"]["jitter"] = folded(read, capture, jitter(drawn.image), None, "native")
                entry["truth"]["native"] = folded(read, capture, drawn.image, granted_lattice(drawn.state), "native")
                rows.append(entry)
            print(f"  seed {block} fit corpus {client.name} (native and jittered)", flush=True)

        def stack(rows, frame, mode):
            return np.concatenate([row[frame][mode]["features"][row[frame][mode]["visible"].ravel()] for row in rows])

        def labels(rows, frame, mode, flip=False):
            values = [row["label"].ravel()[row[frame][mode]["visible"].ravel()] for row in rows]
            if not flip:
                return np.concatenate(values).astype(np.float64)
            flipped = []
            for row in rows:
                visible = row[frame][mode]["visible"].ravel()
                grid = row["label"].reshape(ROWS, COLUMNS)
                flipped.append(np.flipud(grid).ravel()[visible])
            return np.concatenate(flipped).astype(np.float64)

        own = stack(rows, "own", "native")
        exact = stack(rows, "truth", "native")
        jittered = stack(rows, "own", "jitter")
        truth_own = labels(rows, "own", "native")
        truth_exact = labels(rows, "truth", "native")
        truth_jitter = labels(rows, "own", "jitter")
        truth_flipped = labels(rows, "own", "jitter", flip=True)

        spaces = {}
        weight, bias, steps = fit_logistic((own-own.mean(0))/(own.std(0)+1e-9), truth_own)
        spaces["truth"] = {"weight": weight, "bias": bias, "mean": own.mean(0),
                           "deviation": own.std(0)+1e-9, "steps": steps}
        union = np.concatenate([own, exact])
        union_mean, union_deviation = union.mean(0), union.std(0)+1e-9
        weight, bias, steps = fit_logistic((union-union_mean)/union_deviation,
                                           np.concatenate([truth_own, truth_exact]))
        spaces["mixed"] = {"weight": weight, "bias": bias, "mean": union_mean,
                           "deviation": union_deviation, "steps": steps}
        augmented = np.concatenate([own, jittered])
        augmented_mean, augmented_deviation = augmented.mean(0), augmented.std(0)+1e-9
        for arm, targets in (("jitter", np.concatenate([truth_own, truth_jitter])),
                             ("jitter_control", np.concatenate([truth_own, truth_flipped]))):
            weight, bias, steps = fit_logistic((augmented-augmented_mean)/augmented_deviation, targets)
            spaces[arm] = {"weight": weight, "bias": bias, "mean": augmented_mean,
                           "deviation": augmented_deviation, "steps": steps}

        boards = []
        pooled = {frame: {arm: [] for arm in ARMS} for frame in RULED}
        scores = {frame: {arm: {name: [] for name in CLIENTS}
                          for arm in ("base", "mixed", "jitter", "jitter_control")} for frame in RULED}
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
                for arm in ("truth", "mixed", "jitter", "jitter_control"):
                    space = spaces[arm]
                    matrix = (data["native"]["features"]-space["mean"])/space["deviation"]
                    logits = (matrix @ space["weight"]+space["bias"]).reshape(truth.shape)
                    chosen = (logits > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, chosen))
                    pooled[frame][arm].append((truth[visible], chosen[visible]))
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

        candidate = {"pooled": totals["own"]["jitter"], "banked": BANKED, "bar": BANKED+MARGIN,
                     "pooled_beats_banked": bool(totals["own"]["jitter"] >= BANKED+MARGIN),
                     "client_median_change_vs_banked": {
                         name: float(totals["own"]["jitter_client_median"][name]
                                     - BAR["banked"]["client_median"][name][block]) for name in CLIENTS},
                     "fourwide_auroc": measured["truth"]["jitter"]["realmatch_fourwide"],
                     "fourwide_bar": BAR["auc"]["oriented_above"]}
        candidate["no_client_harmed"] = bool(
            all(value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_above_chance"] = bool(candidate["fourwide_auroc"] is not None
                                                  and candidate["fourwide_auroc"] >= BAR["auc"]["oriented_above"])
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_above_chance"])

        control = {"jitter_minus_control": float(totals["own"]["jitter"]-totals["own"]["jitter_control"]),
                   "margin": MARGIN}
        control["clears"] = bool(control["jitter_minus_control"] >= MARGIN)

        per_seed[str(block)] = {
            "gates": gates, "totals": totals, "signal": measured,
            "claims": {"the_jittered_fit_beats_the_banked_read": candidate,
                       "the_control_does_not_lift": control},
            "fit": {arm: {"steps": spaces[arm]["steps"]} for arm in spaces},
        }
        print(f"  seed {block}: base own {totals['own']['base']:.6f} truth {totals['own']['truth']:.6f} "
              f"jitter {totals['own']['jitter']:.6f} control {totals['own']['jitter_control']:.6f} | "
              f"fourwide aur {candidate['fourwide_auroc']}", flush=True)

    handle.remove()
    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {"experiment": "EXP-194", "git": git_state(),
              "question": ("does giving the read's fit population appearance diversity - a photometric-jittered copy of "
                           "every fit board - carry the per-client direction that the single-appearance fit cannot, and "
                           "beat the banked read?"),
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
