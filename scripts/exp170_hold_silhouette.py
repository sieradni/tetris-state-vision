"""EXP-170: does the held piece read by its own silhouette, where the grey-level read is blind on two clients?

EXP-164 read the granted hold panel from pooled grey levels: `fourtris` `240` of `240`, `blueprint` `158` of `240`
(`0.658333`), `fourwide` `0` of `240` - the palette limit EXP-136 measured. EXP-169 then read the **queue** slots from
the icon's own silhouette and named `2,880` of `2,880` held-out slots. The hold is the same panel, the same
`_mini_icon` at the same `max(6, min(14, _icon(cell)))` size, the same `4*icon` by `2*icon` crop and the same rotation
`0`; it differs in having one slot and in carrying the renderer's `EMPTY` text when the world holds nothing.

This card reads the hold the same way and compares it, on the same boards and the same crops, with EXP-164's own read
refitted here by its own rule, so the comparison is paired and the incumbent is a control. Nothing ships: the frame is
the granted panel box, and the read is a deterministic **instrument**, labelled as such and not on the inference path.
It fits nothing: the seven templates are the declared pieces and the empty rule is a declared coverage floor.
"""
from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp164_panel_icon import (BAR as EXP164_BAR, CLASSES, HOLDOUT, RIDGE_GRID, TRAIN,  # noqa: E402
                               _World, declared_icon, decide, ridge, score, slot_box, slot_features, standardise)
from exp169_shape_pilot import mask_of, patterns, read  # noqa: E402

BOARDS = 240
FIT_SEED = 920000           # EXP-164's fit block, unchanged
DECIDE_SEED = 930000        # EXP-164's deciding block, unchanged
STRIDE = 1000
INK_FLOOR = 0.10            # four minos cover about a fifth of the slot; five glyph strokes far less
IDENTITY_BAR = 0.90         # EXP-164's own identity bar, unchanged
EMPTY_BAR = 0.90            # EXP-164's own empty bar, unchanged
POOLED_EMPTY_BAR = 0.95     # EXP-164's own pooled empty bar, unchanged
GAIN_BAR = 0.20             # this block resolves 0.031 per board, so the bar is set above it
EXP164_EXACT = {"realmatch_fourtris": 240, "realmatch_fourwide": 0, "realmatch_blueprint": 158}
EXP164_PENALTY = 0.1
BAR = {
    "frame": "granted hold panel box from the client's declared layout (an information ceiling, EXP-029's standing)",
    "boards_per_client": BOARDS,
    "fit_seed": FIT_SEED,
    "decide_seed": DECIDE_SEED,
    "stride": STRIDE,
    "replaces": (),
    "reads": {
        "incumbent": "EXP-164's one-vs-all ridge over pooled grey levels, refitted here on the training clients",
        "silhouette": ("EXP-169's seven declared `4`-by-`2` cell templates plus a declared empty rule: a slot whose"
                       " background-removed ink covers under `0.10` of the crop is empty. It fits nothing"),
    },
    "silhouette": {"grid": [4, 2], "ink_floor": INK_FLOOR},
    "claims": {
        "the_hold_piece_is_named_on_every_held_out_client": {"bar": IDENTITY_BAR, "unit": "per-board eight-class exact"},
        "the_empty_hold_is_named": {"bar": EMPTY_BAR, "pooled_bar": POOLED_EMPTY_BAR, "unit": "recall on empty boards"},
        "the_silhouette_is_not_worse_per_board": {"bar": 0.0, "unit": "paired per-board difference"},
        "the_silhouette_gain_is_real_on_the_block": {"bar": GAIN_BAR, "unit": "pooled paired per-board difference"},
    },
    "resolvable": {
        "unit": "board",
        "boards": {"per_client": BOARDS, "pooled": 3*BOARDS},
        "mde": 0.031,
        "note": ("`tools/power_check.py --sd 0.3 --bar 0.020` plans `1,768` cases, so `720` pooled boards do not"
                 " resolve the `0.020` floor and it is not claimed here; `--sd 0.3 --bar 0.200` plans `20`, so the"
                 " `+0.20` bar is resolvable on this block and the smallest resolvable effect is `0.031`"),
    },
    "note": "granted box, instrument read, nothing ships",
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def ink_share(image, box):
    """The share of the crop that its own background-removed ink covers."""
    crop = image.crop(tuple(int(round(value)) for value in box)).convert("L")
    return float((mask_of(crop) > 0.5).mean())


def collect(client, seed_base, boards, shapes):
    features, guesses, shares, pieces, declared, rects = [], [], [], [], [], []
    for index in range(boards):
        seed = seed_base+REAL_MATCH_CLIENTS_V4.index(client)*STRIDE+index
        world = simulate(seed, ARCHETYPE_ORDER[(REAL_MATCH_CLIENTS_V4.index(client)+index) % len(ARCHETYPE_ORDER)],
                         queue_length=client.queue_count)
        drawn = render_case_v4(world, client, seed ^ 0x5EED)
        box = slot_box(drawn, client)
        canvas = drawn.meta["layout"]["canvas"]
        rects.append({"box": box, "canvas": canvas,
                      "inside": bool(box is not None and box[0] >= 0 and box[1] >= 0
                                     and box[2] <= canvas[0] and box[3] <= canvas[1])})
        if box is None:
            return None
        guess, _ = read(drawn.image, box, shapes)
        share = ink_share(drawn.image, box)
        features.append(slot_features(drawn.image, box))
        guesses.append(CLASSES.index(guess if share >= INK_FLOOR else "empty"))
        shares.append(share)
        pieces.append("empty" if world.hold is None else world.hold)
        declared.append(declared_icon(client, world))
        if (index+1) % 60 == 0:
            print(f"  {client.name}: {index+1} boards", flush=True)
    return {"features": np.stack(features), "guess": np.array(guesses), "share": np.array(shares),
            "pieces": pieces, "declared": declared, "rects": rects}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT/"docs"/"exp170-hold-silhouette.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    shapes = patterns()
    clients = {client.name: client for client in REAL_MATCH_CLIENTS_V4}
    blocks, gates = {}, {}
    for name in TRAIN+tuple(HOLDOUT):
        blocks[name] = collect(clients[name], FIT_SEED if name in TRAIN else DECIDE_SEED, arguments.boards, shapes)
        if blocks[name] is None:
            raise SystemExit(f"{name}: the declared hold slot could not be read on some board")
        print(f"{name}: {arguments.boards} boards collected", flush=True)

    gates["population_is_the_declared_block"] = bool(
        sorted(blocks) == sorted(TRAIN+tuple(HOLDOUT))
        and all(block["features"].shape[0] == arguments.boards for block in blocks.values()))
    gates["the_capture_is_not_rotated"] = not any(client.rotate for client in clients.values())
    gates["every_crop_is_inside_the_canvas"] = bool(
        all(row["inside"] for block in blocks.values() for row in block["rects"]))
    gates["every_crop_carries_content"] = bool(
        all(float(np.asarray(block["features"]).std()) > 0.0 for block in blocks.values()))
    gates["both_reads_see_the_same_crops"] = bool(
        all(block["features"].shape[0] == block["guess"].shape[0] for block in blocks.values()))
    gates["the_silhouette_fits_nothing"] = bool(
        tuple(inspect.signature(read).parameters) == ("image", "box", "shapes", "offsets")
        and set(shapes) == set(PIECES))
    gates["the_corpus_label_is_the_declared_ink_rule"] = bool(all(
        row == declared_icon(clients[name], _World(piece))
        for name, block in blocks.items() for row, piece in zip(block["declared"], block["pieces"])))
    gates["class_coverage_is_the_declared_one"] = bool(
        all(set(block["pieces"]) == set(CLASSES) for block in blocks.values()))

    prepared = {}
    for name, block in blocks.items():
        scaled, _, _ = standardise(np.asarray(block["features"], dtype=np.float64))
        prepared[name] = scaled
    fit_labels = np.concatenate([[CLASSES.index(piece) for piece in blocks[name]["pieces"]] for name in TRAIN])
    selection = {}
    for penalty in RIDGE_GRID:
        scores = {}
        for left_out in TRAIN:
            others = [name for name in TRAIN if name != left_out]
            weight = ridge(np.vstack([prepared[name] for name in others]),
                           np.concatenate([[CLASSES.index(piece) for piece in blocks[name]["pieces"]] for name in others]),
                           penalty)
            truth = np.array([CLASSES.index(piece) for piece in blocks[left_out]["pieces"]])
            scores[left_out] = float((decide(weight, prepared[left_out]) == truth).mean())
        selection[str(penalty)] = {"per_client": scores, "mean": float(np.mean(list(scores.values())))}
    best = max(RIDGE_GRID, key=lambda penalty: (selection[str(penalty)]["mean"], penalty))
    weight = ridge(np.vstack([prepared[name] for name in TRAIN]), fit_labels, best)

    incumbent, silhouette, paired = {}, {}, {}
    for name in HOLDOUT:
        block = blocks[name]
        incumbent[name] = score(name, decide(weight, prepared[name]), block)
        silhouette[name] = score(name, block["guess"], block)
        paired[name] = {"incumbent": incumbent[name]["exact_accuracy"], "silhouette": silhouette[name]["exact_accuracy"],
                        "difference": silhouette[name]["exact_accuracy"]-incumbent[name]["exact_accuracy"],
                        "boards": incumbent[name]["boards"],
                        "incumbent_exact": incumbent[name]["exact"], "silhouette_exact": silhouette[name]["exact"]}
    pooled = float(np.mean([row["difference"] for row in paired.values()]))

    gates["the_incumbent_reproduces_exp164"] = bool(
        best == EXP164_PENALTY and all(incumbent[name]["exact"] == EXP164_EXACT[name] for name in HOLDOUT))

    empty_boards = sum(silhouette[name]["empty_boards"] for name in HOLDOUT)
    empty_hits = sum(silhouette[name]["empty_called_empty"] for name in HOLDOUT)
    pooled_empty = (empty_hits/empty_boards) if empty_boards else None
    claims = {
        "the_hold_piece_is_named_on_every_held_out_client": {
            "claim": "every held-out client's eight-class exact accuracy on the granted hold slot is at least `0.90`",
            "verdict": "met" if all(entry["exact_accuracy"] >= IDENTITY_BAR for entry in silhouette.values()) else "refused",
            "per_client": {name: {"value": entry["exact_accuracy"], "bar": IDENTITY_BAR, "exact": entry["exact"],
                                  "baseline": entry["majority_baseline"]} for name, entry in silhouette.items()}},
        "the_empty_hold_is_named": {
            "claim": ("every held-out client's recall on the boards whose world hold is empty is at least `0.90` and"
                      " the pooled recall is at least `0.95`"),
            "verdict": "met" if (pooled_empty is not None and pooled_empty >= POOLED_EMPTY_BAR
                                 and all(entry["empty_recall"] is not None and entry["empty_recall"] >= EMPTY_BAR
                                         for entry in silhouette.values())) else "refused",
            "per_client": {name: {"value": entry["empty_recall"], "bar": EMPTY_BAR, "boards": entry["empty_boards"]}
                           for name, entry in silhouette.items()},
            "pooled": {"value": pooled_empty, "bar": POOLED_EMPTY_BAR, "boards": empty_boards}},
        "the_silhouette_is_not_worse_per_board": {
            "claim": "the paired per-board difference against the incumbent is at least `0.0` on every held-out client",
            "verdict": "met" if all(row["difference"] >= 0.0 for row in paired.values()) else "refused",
            "per_client": {name: {"value": row["difference"], "bar": 0.0, "boards": row["boards"]}
                           for name, row in paired.items()}},
        "the_silhouette_gain_is_real_on_the_block": {
            "claim": "the pooled paired per-board difference over the three held-out clients is at least `+0.20`",
            "verdict": "met" if pooled >= GAIN_BAR else "refused",
            "pooled": pooled, "bar": GAIN_BAR, "boards": int(sum(row["boards"] for row in paired.values()))},
    }
    gate_failed = not all(gates.values())
    if gate_failed:
        determination = {"kind": "void", "detail": "an admission gate failed",
                         "failed": [name for name, held in gates.items() if not held]}
    elif all(entry["verdict"] == "met" for entry in claims.values()):
        determination = {"kind": "hold-reads",
                         "detail": ("the silhouette names the held piece and the empty hold on every held-out client,"
                                    " where the grey-level read is blind on two")}
    elif any(entry["verdict"] == "met" for entry in claims.values()):
        determination = {"kind": "hold-partial", "detail": "some claims met; at least one refused"}
    else:
        determination = {"kind": "hold-fails", "detail": "no claim met: the silhouette does not read the hold"}

    report = {"experiment": "EXP-170", "git": git_state(),
              "question": ("does the held piece read by its own silhouette on the held-out clients where the palette's"
                           " grey levels do not separate the pieces, and does an empty hold read as empty?"),
              "bar": BAR, "block": {"fit_seed": FIT_SEED, "decide_seed": DECIDE_SEED,
                                    "boards_per_client": arguments.boards},
              "incumbent": {"penalty": best, "selection": selection, "clients": incumbent},
              "silhouette": {"clients": silhouette, "ink_share": {name: {"min": float(block["share"].min()),
                                                                        "max": float(block["share"].max())}
                                                                  for name, block in blocks.items()}},
              "paired": {"per_client": paired, "pooled_difference": pooled},
              "gates": gates, "void": gate_failed, "deployable": False,
              "claims": claims, "determination": determination,
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "penalty": best, "verdict": determination["kind"],
                      "incumbent": {name: round(entry["exact_accuracy"], 6) for name, entry in incumbent.items()},
                      "silhouette": {name: round(entry["exact_accuracy"], 6) for name, entry in silhouette.items()},
                      "pooled_difference": round(pooled, 6), "seconds": report["seconds"]}, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
