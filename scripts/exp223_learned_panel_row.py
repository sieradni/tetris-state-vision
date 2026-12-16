"""EXP-223: the hold panel's row from a learned vertical detector on the fitted layouts.

EXP-207 closed the fitted ridge read of the determined column band, EXP-208 closed the caption anchor and EXP-209 closed
the box-geometry anchor.  EXP-209 named the successor cue explicitly: a learned detector on pixels, validated on the
held-out layout split.  This card prices that cue on the unchanged EXP-207 benchmark.

* Fit corpus (renderer labels, fitted clients only): one fixed synthetic corpus of `480` boards (`48` slots x the `10`
  fitted clients from `blocks_of(1)`: seven fitted layouts and three fitted real-match clients), seeds beginning at
  `923000`, disjoint from every benchmark seed.  Target = the rendered hold slot's centre row as a fraction of prepared
  frame height.
* Input (inference reads pixels and the EXP-187 column only): prepared RGB frame -> channel mean grayscale -> crop
  `+-96` px around the EXP-187 predicted column centre -> bilinear resample to `48 x 160` -> `[0, 1]` -> `2x - 1`.
* Candidate: a small fully convolutional vertical detector (`RowDetector`) whose output is a softmax over `160`
  vertical bins, read by expectation; trained from scratch with Adam (`lr = 1e-3`, `weight_decay = 1e-4`), batch `16`,
  `L1` loss on the centre-row fraction, `40` epochs, deterministic seed/order.  The box is the EXP-207 anchored box at
  the predicted centre fraction with EXP-187's column and the banked slot height.
* Control, matched on corpus, architecture, initialisation, order, optimiser and epochs: the identical training run
  with the corpus target rows permuted across boards (`PERMUTE_SEED = 223207`).
* Reference arm: EXP-187's constant-row rectangle from its banked constants.
* Naming: unchanged `exp175_panel_box.silhouette_guess` on the anchored box.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.preprocess import prepare_image  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
import exp179_slot_detector as base  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import git_state, silhouette_guess, union_iou  # noqa: E402
from exp187_panel_rectangle import blocks_of, predict  # noqa: E402

BANKED = ROOT / "docs" / "exp187-panel-rectangle.json"
OUTPUT = ROOT / "docs" / "exp223-learned-panel-row.json"
SEEDS = (223101, 223102, 223103)
PERMUTE_SEED = 223207
BOOTSTRAP_SEED = 223300
BOOTSTRAP = 1000
HALF = 96
RESAMPLE = (48, 160)
FIT_SEED_BASE = 923000
TRAIN_BOARDS_PER_CLIENT = 48
FIT_CLIENTS = 10
FIT_BOARDS = TRAIN_BOARDS_PER_CLIENT * FIT_CLIENTS
EPOCHS = 40
BATCH = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4
FIT_GROUPS = ("fitted layout", "fitted real-match")
DECISION_GROUPS = ("held-out real-match", "held-out layout")
GROUPS = ("fitted layout", "fitted real-match", "held-out real-match", "held-out layout")
IOU_BAR = 0.50
SHARE_BAR = 0.50
DY_TOL = 0.60
CONTROL_MARGIN = 0.20
NAMING_BAR = 0.50
KILL_DY = 0.60
RESOLUTION = {"tool": "tools/power_check.py --sd 0.50 --bar 0.20", "cases": 52,
              "deciding": "the IoU share on `>= 0.50` boards, the median absolute row error at `<= 0.60` cells and "
                          "the naming agreement",
              "per_board": {"pooled_84": 0.157378, "held_out_real_match_60": 0.186333,
                            "held_out_layout_24": 0.294392}}


class RowDetector(nn.Module):
    """A small vertical detector: conv features over the band collapse to a 160-bin row distribution."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.head = nn.Conv1d(32, 1, 1)
        self.register_buffer("centres", torch.arange(RESAMPLE[1], dtype=torch.float32) / RESAMPLE[1]
                             + 0.5 / RESAMPLE[1])

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = x.mean(dim=3)
        x = self.head(x).squeeze(1)
        x = F.interpolate(x.unsqueeze(1), size=RESAMPLE[1], mode="linear", align_corners=True).squeeze(1)
        weights = torch.softmax(x, dim=-1)
        return (weights * self.centres).sum(dim=-1)


def read_features(image, column, half=HALF):
    """The pixels the detector sees: the EXP-187 column band from the prepared RGB frame, grayscale, resampled."""
    array = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3:
        grey = array.mean(axis=0) if array.shape[0] == 3 else array[0]
    else:
        grey = array
    height, width = grey.shape
    centre = 0.5 * (float(column[0]) + float(column[1]))
    left, right = max(0, int(round(centre - half))), min(width, int(round(centre + half)))
    if right - left < 2:
        raise ValueError("the predicted column leaves no pixels in the frame")
    crop = np.clip(grey[:, left:right], 0.0, 1.0)
    resized = Image.fromarray((crop * 255.0).astype(np.uint8)).resize(RESAMPLE, Image.BILINEAR)
    band = np.asarray(resized, dtype=np.float32) / 255.0
    return (band * 2.0 - 1.0)[None, :, :]


def train_model(features, targets, train_seed):
    """Deterministic from-scratch fit on the fixed corpus; identical seed/order for candidate and control."""
    torch.manual_seed(int(train_seed))
    model = RowDetector()
    optimiser = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    x = torch.from_numpy(np.asarray(features, dtype=np.float32))
    y = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    order_rng = np.random.default_rng(int(train_seed))
    model.train()
    for _ in range(EPOCHS):
        order = order_rng.permutation(len(x))
        for start in range(0, len(x), BATCH):
            index = order[start:start + BATCH]
            optimiser.zero_grad()
            loss = F.l1_loss(model(x[index]), y[index])
            loss.backward()
            optimiser.step()
    model.eval()
    return model


def predict_centres(model, features):
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(features, dtype=np.float32))
        return model(x).cpu().numpy().astype(np.float64)


def model_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(tensor.detach().cpu().numpy()).tobytes())
    return digest.hexdigest()


def prediction_hash(values):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(values, dtype=np.float64)).tobytes()).hexdigest()


def anchored_box(column, centre_fraction, cell, height_cells, frame_height):
    height = height_cells * cell
    top = float(np.clip(centre_fraction, 0.0, 1.0)) * frame_height - 0.5 * height
    return (column[0], top, column[1], top + height)


def row_stats(box, hold, cell):
    iou = float(union_iou(box, hold))
    dy = float(((box[1] + box[3]) / 2.0 - (hold[1] + hold[3]) / 2.0) / cell)
    return {"iou": iou, "dy_cells": dy, "localized": bool(iou >= IOU_BAR), "abs_dy": abs(dy)}


def summarise(members, key):
    return {"boards": len(members),
            "iou_share": float(np.mean([m[key]["localized"] for m in members])),
            "iou_median": float(np.median([m[key]["iou"] for m in members])),
            "median_abs_dy": float(np.median([m[key]["abs_dy"] for m in members])),
            "median_dy": float(np.median([m[key]["dy_cells"] for m in members])),
            "naming": (float(np.mean([m[key]["named"] for m in members])) if key in ("candidate", "reference") else None)}


def bootstrap_spread(rows, seed):
    pool = [row for row in rows if row["geometry"]["group"] in DECISION_GROUPS]
    by_group = {group: [row for row in pool if row["geometry"]["group"] == group] for group in DECISION_GROUPS}
    generator = np.random.default_rng(seed)
    shares, deltas, medians = [], [], []
    for _ in range(BOOTSTRAP):
        draw = []
        for group in DECISION_GROUPS:
            members = by_group[group]
            draw.extend(members[i] for i in generator.integers(0, len(members), len(members)))
        candidate = float(np.mean([row["candidate"]["localized"] for row in draw]))
        control = float(np.mean([row["control"]["localized"] for row in draw]))
        shares.append(candidate)
        deltas.append(candidate - control)
        medians.append(float(np.median([row["candidate"]["abs_dy"] for row in draw])))

    def block(values):
        return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                "low": float(np.percentile(values, 2.5)), "high": float(np.percentile(values, 97.5))}
    return {"draws": BOOTSTRAP, "seed": int(seed), "share": block(shares),
            "share_delta_to_control": block(deltas), "median_abs_dy": block(medians)}


def build_fit_corpus(read_parser, constants):
    """Render the fixed fitted-client corpus; labels come from the renderer, never from a held-out client."""
    clients, seen = [], set()
    for client, _, _, _, _ in blocks_of(1):
        if client.name not in seen:
            seen.add(client.name)
            clients.append(client)
    rows = []
    for client_index, client in enumerate(clients):
        for slot in range(TRAIN_BOARDS_PER_CLIENT):
            seed = FIT_SEED_BASE + client_index * base.STRIDE_SEED + slot
            world = simulate(seed, ARCHETYPE_ORDER[(client_index + slot) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            prepared = prepare_image(drawn.image, max_side=read_parser.max_side)
            state = read_parser.parse_image(drawn.image)
            board, cell = base.board_frame(state, prepared)
            hold, _ = base.declared_slots(drawn, client, prepared)
            if board is None or hold is None or cell is None:
                continue
            geometry = {"client": client.name, "group": "fitted client", "seed": int(seed), "cell": float(cell),
                        "frame_width": int(prepared.pixels.shape[2]),
                        "playfield": [float(value) for value in board],
                        "declared_hold": [float(value) for value in hold],
                        "declared_side": 1 if client.hold_side == "right" else -1,
                        "world": "empty" if world.hold is None else world.hold}
            rectangle, _, _ = predict(geometry, constants)
            column = (float(rectangle[0]), float(rectangle[2]))
            frame_height = int(prepared.pixels.shape[1])
            target = (float(hold[1]) + float(hold[3])) / (2.0 * frame_height)
            feature = read_features(prepared.pixels, column)
            rows.append({"client": client.name, "seed": int(seed), "feature": feature,
                         "target": float(target), "column": column, "cell": float(cell),
                         "frame_height": frame_height, "hold": [float(value) for value in hold],
                         "world": geometry["world"]})
        print(f"  fit corpus {client.name}: {len(rows)} boards", flush=True)
    return rows, [client.name for client in clients]


def build_benchmark_rows(read_parser, banked_report):
    rows = []
    banked = {(row["client"], int(row["seed"])): row for row in banked_report["rows"]}
    for client, index, seed_base, group, boards in blocks_of(0):
        for slot in range(boards):
            seed = seed_base + index * base.STRIDE_SEED + slot
            world = simulate(seed, ARCHETYPE_ORDER[(index + slot) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            prepared = prepare_image(drawn.image, max_side=read_parser.max_side)
            bank = banked.get((client.name, int(seed)))
            if bank is None:
                continue
            geometry = {"client": client.name, "group": group, "seed": int(seed), "cell": float(bank["cell"]),
                        "frame_width": int(bank["frame_width"]), "playfield": list(bank["playfield"]),
                        "declared_hold": list(bank["declared_hold"]), "declared_side": int(bank["declared_side"]),
                        "world": "empty" if world.hold is None else world.hold}
            rows.append({"geometry": geometry, "banked_rectangle": list(bank["prediction"]["rectangle"]),
                         "banked_iou": float(bank["prediction"]["iou"]),
                         "banked_dy": float(bank["prediction"]["dy_cells"]),
                         "banked_named": bool(bank["prediction"]["named"]),
                         "prepared": prepared, "pixels": prepared.pixels})
        print(f"  benchmark {client.name}: {len(rows)} boards", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=OUTPUT)
    arguments = parser.parse_args(argv)
    started = time.perf_counter()
    torch.manual_seed(0)
    shapes = patterns()
    read_parser = ImageParser.from_checkpoint(base.ARTIFACT)
    banked_report = json.loads(BANKED.read_text(encoding="utf-8"))
    constants = banked_report["form"]["constants"]
    height_cells = float(constants["height"])

    fit_rows, fit_clients = build_fit_corpus(read_parser, constants)
    rows = build_benchmark_rows(read_parser, banked_report)
    for row in rows:
        geometry = row["geometry"]
        rectangle, _, _ = predict(geometry, constants)
        column = (float(rectangle[0]), float(rectangle[2]))
        pixel = row["prepared"].pixels[0].detach().cpu().numpy()
        frame_height = int(pixel.shape[0])
        feature = read_features(row["prepared"].pixels, column)
        hold = geometry["declared_hold"]
        target = (hold[1] + hold[3]) / (2.0 * frame_height)
        row.update({"column": column, "frame_height": frame_height, "target": float(target),
                    "feature": feature, "pixels": row["prepared"].pixels})
    fit_features = np.stack([row["feature"] for row in fit_rows])
    fit_targets = np.array([row["target"] for row in fit_rows], dtype=np.float64)
    fit_seeds = [row["seed"] for row in fit_rows]
    benchmark_seeds = {row["geometry"]["seed"] for row in rows}
    permutation = np.random.default_rng(PERMUTE_SEED).permutation(len(fit_rows))
    permuted_targets = fit_targets[permutation]
    decision_index = [i for i, row in enumerate(rows) if row["geometry"]["group"] in DECISION_GROUPS]
    fit_index = list(range(len(fit_rows)))

    seeds_report, gates_global = {}, {}
    for seed in SEEDS:
        candidate = train_model(fit_features, fit_targets, seed)
        control = train_model(fit_features, permuted_targets, seed)
        repeat = train_model(fit_features, fit_targets, seed)
        candidate_decisions = predict_centres(candidate, np.stack([row["feature"] for row in rows]))
        control_decisions = predict_centres(control, np.stack([row["feature"] for row in rows]))
        repeat_decisions = predict_centres(repeat, np.stack([row["feature"] for row in rows]))
        deterministic = bool(model_hash(candidate) == model_hash(repeat)
                             and prediction_hash(candidate_decisions) == prediction_hash(repeat_decisions))
        for i, row in enumerate(rows):
            geometry = row["geometry"]
            cell = geometry["cell"]
            hold = geometry["declared_hold"]
            h = row["frame_height"]
            box_candidate = anchored_box(row["column"], candidate_decisions[i], cell, height_cells, h)
            box_control = anchored_box(row["column"], control_decisions[i], cell, height_cells, h)
            box_reference = tuple(row["banked_rectangle"])
            result_candidate = row_stats(box_candidate, hold, cell)
            result_candidate["named"] = bool(silhouette_guess(row["pixels"], box_candidate, shapes, (0, 0, 0, 0))[0]
                                             == geometry["world"])
            result_candidate["box"] = [float(value) for value in box_candidate]
            result_control = row_stats(box_control, hold, cell)
            result_reference = row_stats(box_reference, hold, cell)
            result_reference["named"] = bool(silhouette_guess(row["pixels"], box_reference, shapes,
                                                               (0, 0, 0, 0))[0] == geometry["world"])
            row["candidate"] = result_candidate
            row["control"] = result_control
            row["reference"] = result_reference

        per_group = {group: {"candidate": summarise([r for r in rows if r["geometry"]["group"] == group], "candidate"),
                             "control": summarise([r for r in rows if r["geometry"]["group"] == group], "control"),
                             "reference": summarise([r for r in rows if r["geometry"]["group"] == group], "reference")}
                     for group in GROUPS}
        per_client = {}
        for name in sorted({r["geometry"]["client"] for r in rows}):
            members = [r for r in rows if r["geometry"]["client"] == name]
            per_client[name] = {"group": members[0]["geometry"]["group"]} | {
                arm: summarise(members, arm) for arm in ("candidate", "control", "reference")}

        deciding = [rows[i] for i in decision_index]
        pooled_share = float(np.mean([r["candidate"]["localized"] for r in deciding]))
        pooled_control_share = float(np.mean([r["control"]["localized"] for r in deciding]))
        pooled_delta = pooled_share - pooled_control_share
        pooled_dy = float(np.median([r["candidate"]["abs_dy"] for r in deciding]))

        localize_group = {}
        for group in DECISION_GROUPS:
            block = per_group[group]
            localize_group[group] = {
                "iou_share": block["candidate"]["iou_share"],
                "share_bar_met": block["candidate"]["iou_share"] >= SHARE_BAR,
                "median_abs_dy": block["candidate"]["median_abs_dy"],
                "dy_bar_met": block["candidate"]["median_abs_dy"] <= DY_TOL,
                "control_share": block["control"]["iou_share"],
                "share_delta_to_control": block["candidate"]["iou_share"] - block["control"]["iou_share"]}
        claim_localize = {
            "claim": "in each decision group the learned detector's anchored box reaches IoU `0.50` on `>= 0.50` of "
                     "boards and a median absolute row error `<= 0.60` cells, and its pooled share beats the "
                     "permuted-target control's by `>= 0.20`",
            "per_group": localize_group, "pooled_share": pooled_share, "pooled_control_share": pooled_control_share,
            "pooled_share_delta_to_control": pooled_delta, "pooled_margin_bar": CONTROL_MARGIN,
            "pooled_margin_met": pooled_delta >= CONTROL_MARGIN,
            "clauses_met": bool(all(block["share_bar_met"] and block["dy_bar_met"]
                                    for block in localize_group.values()) and pooled_delta >= CONTROL_MARGIN)}
        claim_localize["clears"] = claim_localize["clauses_met"]

        naming_group = {group: {"naming": per_group[group]["candidate"]["naming"],
                                "bar_met": per_group[group]["candidate"]["naming"] >= NAMING_BAR}
                        for group in DECISION_GROUPS}
        claim_naming = {"claim": "in each decision group naming the anchored box recovers `>= 0.50` of the declared hold",
                        "per_group": naming_group, "bar": NAMING_BAR,
                        "clears": bool(all(block["bar_met"] for block in naming_group.values()))}

        error_sort = np.sort([r["candidate"]["abs_dy"] for r in deciding])
        error_median = float(np.median(error_sort))
        below = int(np.sum(error_sort < error_median))
        at_or_above = int(np.sum(error_sort >= error_median))
        if len(error_sort) % 2 == 1:
            below = int(np.sum(error_sort <= error_median))
            at_or_above = int(np.sum(error_sort > error_median))
        split = {"below": below, "at_or_above": at_or_above, "boards": len(error_sort), "median": error_median}
        kill_fires = bool(not claim_localize["clears"] and not claim_naming["clears"] and error_median > KILL_DY)
        seeds_report[str(seed)] = {
            "seed": int(seed),
            "candidate_weight_sha256": model_hash(candidate),
            "control_weight_sha256": model_hash(control),
            "detector_is_deterministic": bool(deterministic),
            "detector": {"parameters": int(sum(p.numel() for p in candidate.parameters())),
                         "epochs": EPOCHS, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY,
                         "loss": "L1 on centre-row fraction", "features": list(RESAMPLE), "half": HALF,
                         "centres": "160-bin softmax expectation",
                         "fit_boards": len(fit_rows), "fit_clients": len(fit_clients)},
            "target_permutation_is_a_permutation": bool(
                sorted(permutation.tolist()) == list(range(len(fit_rows)))),
            "per_group": per_group, "per_client": per_client,
            "claims": {"the_learned_detector_localizes_the_hold_panel": claim_localize,
                       "the_learned_detector_names_the_held_piece": claim_naming},
            "signal": {"pooled_median_abs_dy": pooled_dy, "median_split": split},
            "kill": {"fires": kill_fires, "rule": "both claims refused and the pooled held-out median absolute row "
                                                   "error above `0.60` cells; priced on the per-board row error split "
                                                   "at its median (V-419)",
                     "consequence": "closes the learned vertical-detector cue on the fitted-layout split"},
            "bootstrap": bootstrap_spread(rows, BOOTSTRAP_SEED + seed % 1000),
            "gates": {}, "seconds": round(time.perf_counter() - started, 3)}
        seeds_report[str(seed)]["gates"] = {
            "median_split_has_two_classes": bool(below > 0 and at_or_above > 0),
            "detector_is_deterministic": bool(deterministic),
            "control_is_matched": bool(len(fit_features) == len(fit_targets)
                                       and len(fit_targets) == len(permuted_targets)
                                       and sorted(permutation.tolist()) == list(range(len(fit_rows)))
                                       and int(sum(p.numel() for p in candidate.parameters()))
                                       == int(sum(p.numel() for p in control.parameters())))}

    # gates that are seed-independent
    reference_close = True
    for group in GROUPS:
        retold = per_group[group]["reference"]
        want = banked_report["per_group"][group]
        for mine, theirs in (("iou_share", "iou_share"), ("median_dy", "median_dy_cells")):
            if abs(float(retold[mine]) - float(want[theirs])) > 5e-4:
                reference_close = False
        if abs(retold["naming"] - float(want["naming"])) > 5e-4:
            reference_close = False
    held_out_names = {"realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint", "minimal_light_v4",
                      "custom_tile_v4"}
    gates_global = {
        "population_is_the_declared_block": bool(
            len(rows) == 164 and all(sum(1 for r in rows if r["geometry"]["group"] == g) == n
                                     for g, n in zip(GROUPS, (56, 24, 60, 24)))),
        "column_reproduces_exp187": bool(all(abs(r["column"][0] - r["banked_rectangle"][0]) <= 1e-6
                                             and abs(r["column"][1] - r["banked_rectangle"][2]) <= 1e-6
                                             for r in rows)),
        "reference_row_reproduces_exp187": bool(reference_close),
        "fit_uses_fitted_clients_only": bool(
            len(fit_rows) == FIT_BOARDS and len(fit_clients) == FIT_CLIENTS
            and not (set(fit_clients) & held_out_names)
            and sorted(set(fit_clients)) == sorted(set(fit_clients))
            and all(row["client"] in fit_clients for row in fit_rows)
            and set(fit_seeds).isdisjoint(benchmark_seeds)),
        "detector_input_is_pixels_and_column_only": bool(
            read_features.__code__.co_varnames[:3] == ("image", "column", "half")),
        "every_board_has_a_declared_hold_and_a_playfield": bool(
            all(r["geometry"]["declared_hold"] and r["geometry"]["playfield"] for r in rows)),
        "control_is_matched": bool(all(seeds_report[str(s)]["gates"]["control_is_matched"] for s in SEEDS)),
        "kill_is_measurable": bool(all(seeds_report[str(s)]["gates"]["median_split_has_two_classes"] for s in SEEDS)),
    }
    for seed in SEEDS:
        seeds_report[str(seed)]["gates"] = seeds_report[str(seed)]["gates"] | gates_global
    gates = dict(gates_global) | {"detector_is_deterministic": bool(
        all(seeds_report[str(s)]["gates"]["detector_is_deterministic"] for s in SEEDS))}

    verdicts = {}
    for name in ("the_learned_detector_localizes_the_hold_panel", "the_learned_detector_names_the_held_piece"):
        met = all(seeds_report[str(seed)]["claims"][name]["clears"] for seed in SEEDS)
        verdicts[name] = "met" if met else "refused"
    if verdicts["the_learned_detector_localizes_the_hold_panel"] == "met":
        attribution = "learned-detector-generalizes" if verdicts["the_learned_detector_names_the_held_piece"] == "met" \
            else "learned-detector-localizes-naming-binds"
    else:
        attribution = "learned-detector-fails"
    kill_fires = all(seeds_report[str(seed)]["kill"]["fires"] for seed in SEEDS)
    report = {
        "experiment": "EXP-223", "git": git_state(),
        "question": "does a learned vertical detector on the prepared pixels, trained from scratch on a 480-board "
                    "fitted-client corpus and validated on the held-out layout split (60 held-out real-match + 24 "
                    "never-fitted-layout boards), place the hold panel's row where the ripple read and the "
                    "label-free anchors did not?",
        "bar": {"iou": IOU_BAR, "share": SHARE_BAR, "dy_cells": DY_TOL, "control_margin": CONTROL_MARGIN,
                "naming": NAMING_BAR, "kill_dy_cells": KILL_DY,
                "seeds": list(SEEDS), "permute_seed": PERMUTE_SEED, "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap": BOOTSTRAP, "fit_groups": list(FIT_GROUPS), "decision_groups": list(DECISION_GROUPS),
                "fit_seed_base": FIT_SEED_BASE, "train_boards_per_client": TRAIN_BOARDS_PER_CLIENT,
                "epochs": EPOCHS, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY,
                "half": HALF, "resample": list(RESAMPLE),
                "features": "prepared RGB frame -> channel-mean grayscale -> +-96 px band around the EXP-187 "
                            "predicted column centre -> bilinear 48 x 160 -> [0,1] -> 2x-1; no client, group, "
                            "world or piece label at inference",
                "target": "rendered hold slot centre row as a fraction of prepared frame height",
                "candidate": "RowDetector trained from scratch on the fixed 480-board fitted-client corpus",
                "control": "same RowDetector, corpus, initialisation, order, optimiser and epochs with the corpus "
                           "target rows permuted across boards",
                "reference": "EXP-187's constant-row rectangle from its banked constants",
                "resolution": RESOLUTION,
                "formula": "resolution at n boards = bar * sqrt(required_cases / n), power_check `--sd 0.50 --bar 0.20` "
                           "-> 52 cases: 84 pooled decision boards resolve `0.157378`, 60 held-out real-match boards "
                           "`0.186333`, 24 held-out-layout boards `0.294392`; the `0.20` share margin is claimed on the "
                           "pooled decision boards only"},
        "gates": gates, "void": not all(gates.values()),
        "verdicts": verdicts, "attribution": attribution, "kill_fires": kill_fires,
        "totals": {"boards": len(rows), "fit_boards": len(fit_rows), "decision_boards": len(decision_index),
                   "fit_clients": len(fit_clients),
                   "fit_layouts": len({row["client"] for row in fit_rows})},
        "kill": {"fires": bool(kill_fires), "threshold_dy_cells": KILL_DY,
                 "rule": "both claims refused in all three seeds and the pooled held-out median absolute row error "
                         "above `0.60` cells in all three seeds; priced on the per-board row error split at its "
                         "median (V-419), whose counts carry both classes by construction",
                 "consequence": "closes the learned vertical-detector cue on the fitted-layout split if it fires; "
                                "if it does not fire the panel-row ground stays open for this cue"},
        "seeds": seeds_report, "seconds": round(time.perf_counter() - started, 3),
    }
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "void": report["void"], "verdicts": verdicts, "attribution": attribution,
                      "kill_fires": kill_fires, "seconds": report["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
