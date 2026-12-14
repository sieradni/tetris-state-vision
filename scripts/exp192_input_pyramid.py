"""EXP-192: does the input the frozen trunk receives carry enough of the board?

EXP-191 refused an additive neighbour-mean map on the *features*; that spoke only to post-hoc aggregation. This card
changes the pixels the encoder consumes and nothing else:

    B = 0.5*I + 0.5*upsample(downscale(I, /4))            (multi-scale pyramid)
    C = (B - mu_R(B)) / (sd_R(B) + 0.05), rescaled to B   (local contrast normalisation)

with `R = max(3, round(min(W, H)/40))` a separable box radius, clipped to `0..255`. The encoder, its weights, the head, the
checkpoint and the read behind it do not change, and nothing is trained: this is a fixed function of the input image.

`--arm control` applies the identical transform to `I.transpose(FLIP_TOP_BOTTOM)`, so the extra context is real, dense and
just as expensive and it belongs to the wrong spatial arrangement.
"""
from __future__ import annotations

import argparse
import json
import subprocess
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
from tetris_vision.runtime import ImageParser, cell_read, granted_tensor, prepare_image, run_model
from tetris_vision.state import Lattice
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import json_ready
from exp139_surface_distillation import fit_logistic
from exp141_column_context import design

RULED = ("own", "truth")
ROWS, COLUMNS = 20, 10
CELLS = ROWS*COLUMNS
BOARDS = 40
BUDGET = 180
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
BLEND = 0.5
DIVISOR = 4
CONTRAST_EPS = 0.05
RADIUS_DIVISOR = 40
MARGIN = 0.020
BANKED = 0.5400303927057506
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
ARMS = ("base", "truth", "mixed", "pyramid", "pyramid_control", "composed", "composed_control")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "mechanism": (f"`B = {BLEND}*I + {BLEND}*upsample(downscale(I, /{DIVISOR}))`, then a local contrast normalisation "
                  f"`C = (B - mu_R(B)) / (sd_R(B) + {CONTRAST_EPS})` with `R = max(3, round(min(W, H)/{RADIUS_DIVISOR}))`, "
                  "rescaled to `B`'s own per-channel mean and standard deviation and clipped to `0..255`, applied to the "
                  "rendered image before the unchanged `prepare_image`; nothing is trained and no parameter is added"),
    "control": ("`pyramid_control` applies the identical transform, in the identical order and with the identical "
                "parameters, to `I.transpose(FLIP_TOP_BOTTOM)` - the same pixels at the same cost with the board's rows in "
                "reverse, so the context is real and mis-scoped"),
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
    "shape": {"feature_width": 64, "parameters_added": 0, "checkpoint": "unchanged", "training": "none",
              "blend": BLEND, "divisor": DIVISOR, "contrast_eps": CONTRAST_EPS,
              "radius": f"max(3, round(min(W, H)/{RADIUS_DIVISOR}))"},
    "note": ("the bar is the banked read plus the programme's `0.020` floor; every other figure is a committed prior the "
             "admission gates reproduce per seed at the tolerance the card that published it used"),
    "diagnostics": {
        "what": ("the shipped head's own read (`logit > 0`, no refit) on the held-out boards at the shipped frame, over six "
                 "input variants - the legibility probe the card discloses; it is not a claim and enters no admission test"),
        "boards": 60,
        "rows": {"native": 0.4758, "declared": 0.2588, "control": 0.3461,
                 "blend0.25_no_lcn": 0.4758, "lcn_only": 0.2557, "luminance_lcn_floor": 0.279},
        "reproduce": "scripts/exp192_input_pyramid.py --legibility",
    },
}


def gentle(image):
    """The probe's fourth row: the pyramid at `0.25` and no contrast normalisation."""
    source = image.convert("RGB")
    width, height = source.size
    small = source.resize((max(1, width//DIVISOR), max(1, height//DIVISOR)), Image.Resampling.BILINEAR)
    return Image.blend(source, small.resize((width, height), Image.Resampling.BILINEAR), 0.25)


def luminance_lcn(image):
    """The probe's sixth row: a variance floor and a bounded gain, so flat regions stay flat."""
    source = image.convert("RGB")
    width, height = source.size
    padded = Image.fromarray(np.asarray(gentle(image), dtype=np.uint8), "RGB")
    values = np.asarray(padded, dtype=np.float64).transpose(2, 0, 1)
    luma = 0.299*values[0]+0.587*values[1]+0.114*values[2]
    radius = max(3, round(min(width, height)/RADIUS_DIVISOR))
    mean = box_mean(luma[None], radius)[0]
    variance = np.maximum(box_mean((luma*luma)[None], radius)[0]-mean*mean, 0.0)
    deviation = np.sqrt(variance+luma.std()**2)
    restored = (luma-mean)/deviation*luma.std()+luma.mean()
    gain = np.clip(restored/np.maximum(luma, 1.0), 0.25, 4.0)
    return Image.fromarray(np.clip(values*gain, 0.0, 255.0).transpose(1, 2, 0).round().astype(np.uint8), "RGB")


def legibility(read, boards=60):
    """The card's six-row probe, measured again through the shipped head and no refit."""
    variants = {"native": lambda image: image.convert("RGB"), "declared": lambda image: transform(image, "pyramid"),
                "control": lambda image: transform(image, "control"), "blend0.25_no_lcn": gentle,
                "lcn_only": lambda image: transform(image, "lcn"), "luminance_lcn_floor": luminance_lcn}
    rows = {}
    for name, function in variants.items():
        tp = wrong_positive = missed = 0.0
        for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
            if not client.held_out:
                continue
            for index in range(boards//len([c for c in REAL_MATCH_CLIENTS_V4 if c.held_out])):
                seed = 700000+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(function(drawn.image), max_side=read.max_side)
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


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def median(values):
    return float(np.median(values)) if values else None


def client_medians(boards, frame, key):
    return {name: median([board["arms"][frame][key] for board in boards if board["client"] == name])
            for name in CLIENTS}


def auroc(scores, labels):
    positives = labels > 0.5
    count_pos = int(positives.sum())
    count_neg = int(labels.size-count_pos)
    if count_pos == 0 or count_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size)
    ranks[order] = np.arange(1, scores.size+1)
    return float((ranks[positives].sum()-count_pos*(count_pos+1)/2)/(count_pos*count_neg))


def box_mean(values, radius):
    """A separable box mean over the last two axes, by integral images."""
    padded = np.pad(values, ((0, 0), (radius+1, radius), (radius+1, radius)), mode="edge")
    integral = np.cumsum(np.cumsum(padded, axis=1), axis=2)
    height, width = values.shape[1], values.shape[2]
    span = 2*radius+1
    total = (integral[:, span:span+height, span:span+width]
             - integral[:, :height, span:span+width]
             - integral[:, span:span+height, :width]
             + integral[:, :height, :width])
    return total/(span*span)


def transform(image, mode):
    """The card's one transform, or its wrong-structure control on a row-reversed image."""
    source = image.convert("RGB")
    if mode == "lcn":
        width, height = source.size
        values = np.asarray(source, dtype=np.float64).transpose(2, 0, 1)
        radius = max(3, round(min(width, height)/RADIUS_DIVISOR))
        mean = box_mean(values, radius)
        deviation = np.sqrt(np.maximum(box_mean(values*values, radius)-mean*mean, 0.0))
        normalised = (values-mean)/(deviation+CONTRAST_EPS)
        restored = np.clip(normalised*values.std(axis=(1, 2), keepdims=True)
                           + values.mean(axis=(1, 2), keepdims=True), 0.0, 255.0)
        return Image.fromarray(restored.transpose(1, 2, 0).round().astype(np.uint8), "RGB")
    if mode == "control":
        source = source.transpose(Image.FLIP_TOP_BOTTOM)
    elif mode != "pyramid":
        return source
    width, height = source.size
    small = source.resize((max(1, width//DIVISOR), max(1, height//DIVISOR)), Image.Resampling.BILINEAR)
    coarse = small.resize((width, height), Image.Resampling.BILINEAR)
    blended = Image.blend(source, coarse, BLEND)
    values = np.asarray(blended, dtype=np.float64).transpose(2, 0, 1)
    radius = max(3, round(min(width, height)/RADIUS_DIVISOR))
    mean = box_mean(values, radius)
    deviation = np.sqrt(np.maximum(box_mean(values*values, radius)-mean*mean, 0.0))
    normalised = (values-mean)/(deviation+CONTRAST_EPS)
    scale = values.std(axis=(1, 2), keepdims=True)
    offset = values.mean(axis=(1, 2), keepdims=True)
    restored = np.clip(normalised*scale+offset, 0.0, 255.0)
    return Image.fromarray(restored.transpose(1, 2, 0).round().astype(np.uint8), "RGB")


def folded(parser, capture, image, granted, mode):
    prepared = prepare_image(image if mode == "native" else transform(image, mode), max_side=parser.max_side)
    output = run_model(parser.model, prepared,
                       None if granted is None else granted_tensor(granted, prepared))
    cells = cell_read(output, prepared)
    features = capture.live[-1]
    capture.live.clear()
    if features.dim() == 3:
        features = features[0]
    board = features[:CELLS].reshape(ROWS, COLUMNS, -1).detach().cpu().numpy().astype(np.float64)
    return {"features": design(board), "visible": cells["visible"].numpy(), "logit": cells["logits"].numpy()}


def summarise(per_seed, seeds):
    names = ("the_pyramid_beats_the_banked_read", "the_control_does_not_lift", "composition_is_additive")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_pyramid_beats_the_banked_read"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "pyramid-adopts"
    elif aggregation["the_control_does_not_lift"]["met"] and all(
            per_seed[str(block)]["claims"]["the_pyramid_beats_the_banked_read"]["pooled_beats_banked"] for block in seeds):
        # The read gains, the wrong layout does not share the gain, and the bar is missed on a client's own trade.
        attribution = "input-pyramid-lifts-but-harms-a-client"
    elif aggregation["the_pyramid_beats_the_banked_read"]["met"]:
        attribution = "pyramid-lifts-but-not-over-its-control"
    else:
        attribution = "input-pyramid-fails"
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
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp192-input-pyramid.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    parser.add_argument("--legibility", action="store_true")
    arguments = parser.parse_args(argv)
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())

    if arguments.parts:
        parts = [json.loads(Path(name).read_text(encoding="utf-8"))
                 for name in arguments.parts.split(",") if name.strip()]
        if not parts:
            raise SystemExit("no part reports to merge")
        per_seed, population, elapsed = {}, None, 0.0
        for part in parts:
            per_seed.update(part["seeds"])
            population = population or part["population"]
            elapsed += float(part.get("seconds", 0.0))
        merged = tuple(sorted(int(block) for block in per_seed))
        if population is not None:
            population = dict(population, seeds=list(merged))
        aggregation, void, verdicts, attribution, spread = summarise(per_seed, merged)
        report = {"experiment": "EXP-192", "git": git_state(), "question": parts[0]["question"],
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
                entry["frames"][frame] = {mode: folded(read, capture, drawn.image, placement, mode)
                                          for mode in ("native", "pyramid", "control")}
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
                truth = truth_grid(drawn.state)
                granted = granted_lattice(drawn.state)
                entry = {"label": truth}
                for frame in RULED:
                    placement = None if frame == "own" else granted
                    entry[frame] = {mode: folded(read, capture, drawn.image, placement, mode)
                                    for mode in ("native", "pyramid", "control")}
                rows.append(entry)
            print(f"  seed {block} fit corpus {client.name} (both placements)", flush=True)

        own = np.concatenate([row["own"]["native"]["features"][row["own"]["native"]["visible"].ravel()]
                              for row in rows])
        exact = np.concatenate([row["truth"]["native"]["features"][row["truth"]["native"]["visible"].ravel()]
                                for row in rows])
        truth_own = np.concatenate([row["label"].ravel()[row["own"]["native"]["visible"].ravel()]
                                    for row in rows]).astype(np.float64)
        truth_exact = np.concatenate([row["label"].ravel()[row["truth"]["native"]["visible"].ravel()]
                                      for row in rows]).astype(np.float64)
        mean, deviation = own.mean(0), own.std(0)+1e-9
        union = np.concatenate([own, exact])
        union_truth = np.concatenate([truth_own, truth_exact])
        mixed_mean, mixed_deviation = union.mean(0), union.std(0)+1e-9

        def stream_rows(mode, frame):
            return np.concatenate([row[frame][mode]["features"][row[frame][mode]["visible"].ravel()]
                                   for row in rows])

        pyramid_own = stream_rows("pyramid", "own")
        control_own = stream_rows("control", "own")
        spaces = {}
        weight, bias, steps = fit_logistic((own-mean)/deviation, truth_own)
        spaces["truth"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation, "steps": steps}
        weight, bias, steps = fit_logistic((union-mixed_mean)/mixed_deviation, union_truth)
        spaces["mixed"] = {"weight": weight, "bias": bias, "mean": mixed_mean,
                           "deviation": mixed_deviation, "steps": steps}
        for arm, matrix in (("pyramid", pyramid_own), ("pyramid_control", control_own),
                            ("composed", np.concatenate([own, pyramid_own], axis=1)),
                            ("composed_control", np.concatenate([own, control_own], axis=1))):
            arm_mean, arm_deviation = matrix.mean(0), matrix.std(0)+1e-9
            weight, bias, steps = fit_logistic((matrix-arm_mean)/arm_deviation, truth_own)
            spaces[arm] = {"weight": weight, "bias": bias, "mean": arm_mean,
                           "deviation": arm_deviation, "steps": steps}

        def arm_design(row, frame, arm):
            native = row["frames"][frame]["native"]["features"]
            if arm in ("truth", "mixed"):
                return native
            pyramid = row["frames"][frame]["pyramid"]["features"]
            control = row["frames"][frame]["control"]["features"]
            if arm == "pyramid":
                return pyramid
            if arm == "pyramid_control":
                return control
            second = pyramid if arm == "composed" else control
            return np.concatenate([native, second], axis=1)

        boards = []
        pooled = {frame: {arm: [] for arm in ARMS} for frame in RULED}
        scores = {frame: {arm: {name: [] for name in CLIENTS}
                          for arm in ("base", "mixed", "pyramid", "pyramid_control", "composed")}
                  for frame in RULED}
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
                for arm in ("truth", "mixed", "pyramid", "pyramid_control", "composed", "composed_control"):
                    space = spaces[arm]
                    matrix = (arm_design(row, frame, arm)-space["mean"])/space["deviation"]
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

        candidate = {"pooled": totals["own"]["pyramid"], "banked": BANKED, "bar": BANKED+MARGIN,
                     "pooled_beats_banked": bool(totals["own"]["pyramid"] >= BANKED+MARGIN),
                     "client_median_change_vs_banked": {
                         name: float(totals["own"]["pyramid_client_median"][name]
                                     - BAR["banked"]["client_median"][name][block]) for name in CLIENTS},
                     "fourwide_auroc": measured["truth"]["pyramid"]["realmatch_fourwide"],
                     "fourwide_bar": BAR["auc"]["oriented_above"]}
        candidate["no_client_harmed"] = bool(
            all(value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_above_chance"] = bool(candidate["fourwide_auroc"] is not None
                                                  and candidate["fourwide_auroc"] >= BAR["auc"]["oriented_above"])
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_above_chance"])

        control = {"pyramid_minus_control": float(totals["own"]["pyramid"]
                                                  - totals["own"]["pyramid_control"]),
                   "composed_minus_control": float(totals["own"]["composed"]
                                                   - totals["own"]["composed_control"]),
                   "margin": MARGIN}
        control["clears"] = bool(control["pyramid_minus_control"] >= MARGIN)

        composition = {"composed_pooled": totals["own"]["composed"], "banked": BANKED,
                       "candidate": totals["own"]["pyramid"],
                       "bar": max(BANKED, totals["own"]["pyramid"])+MARGIN,
                       "composed_fourwide_auroc": measured["truth"]["composed"]["realmatch_fourwide"]}
        composition["clears"] = bool(composition["composed_pooled"] >= composition["bar"]
                                     and composition["composed_fourwide_auroc"] is not None
                                     and composition["composed_fourwide_auroc"] >= BAR["auc"]["oriented_above"])

        per_seed[str(block)] = {
            "gates": gates, "totals": totals, "signal": measured,
            "claims": {"the_pyramid_beats_the_banked_read": candidate,
                       "the_control_does_not_lift": control,
                       "composition_is_additive": composition},
            "fit": {arm: {"steps": spaces[arm]["steps"]} for arm in spaces},
        }
        print(f"  seed {block}: base own {totals['own']['base']:.6f} truth {totals['own']['truth']:.6f} "
              f"pyramid {totals['own']['pyramid']:.6f} control {totals['own']['pyramid_control']:.6f} "
              f"composed {totals['own']['composed']:.6f} | fourwide aur pyramid "
              f"{candidate['fourwide_auroc']}", flush=True)

    handle.remove()
    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {"experiment": "EXP-192", "git": git_state(),
              "question": ("does the input featurisation the frozen trunk receives - a multi-scale pyramid blended into "
                           "every pixel plus a local contrast normalisation - carry the cross-client direction that no "
                           "read of the features reached, and does it beat the banked read?"),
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
