"""EXP-169: does a queue slot's own silhouette carry its piece where the palette's grey levels do not?

EXP-165 read the queue panel with one-vs-all ridge over pooled grey levels and read `fourtris` `1.000000`,
`blueprint` `0.609375` and `fourwide` `0.000000`. EXP-164 and EXP-136 measured the cause twice: at `fourwide`'s
palette the pieces' grey levels are `0.64` apart, so a descriptor of absolute levels carries almost nothing there.

The record names the object behind that as a silhouette-declared icon truth. This card reads the **silhouette** and
does not touch any label: the crop is the renderer's own slot box, the icon is `rotated_shape(piece, 0)` drawn by
`_mini_icon` into a `4*icon` by `2*icon` crop at rotation `0`, and the read is a template match of the icon's own
cells on that declared grid. It fits nothing - the seven templates are the declared pieces - and it is an
**instrument**: a deterministic read-out, labelled as such, not on the inference path.

Both reads see the same crops on the same boards, so the comparison is paired and the incumbent is not re-read from
an older report. Its ridge is refitted here, on the training clients' slots only, by EXP-165's own declared rule.

Nothing ships. The frame is the granted panel box, the same ceiling EXP-164 and EXP-165 read at.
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
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4, ink_aliases_v4  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp165_queue_panel import (CLASSES, RIDGE_GRID, HOLDOUT, TRAIN, declared_slots, decide,  # noqa: E402
                                ridge, score, slot_boxes, slot_features, standardise)
from exp169_shape_pilot import INK_SHARE, SAMPLE_OFFSETS, patterns, read  # noqa: E402

BOARDS = 240
FIT_SEED = 920000        # EXP-165's fit block, unchanged, so the incumbent refits on the same boards
DECIDE_SEED = 930000     # EXP-165's deciding block, unchanged
STRIDE = 1000
BAR = {
    "frame": "granted queue panel box from the client's declared layout (an information ceiling, EXP-029's standing)",
    "boards_per_client": BOARDS,
    "fit_seed": FIT_SEED,
    "decide_seed": DECIDE_SEED,
    "stride": STRIDE,
    "replaces": (),
    "reads": {
        "incumbent": "EXP-165's one-vs-all ridge over pooled grey levels, refitted here on the training clients",
        "silhouette": ("the seven declared `4`-by-`2` cell templates matched on each crop's own background-removed "
                       "occupancy; it fits nothing"),
    },
    "silhouette": {"grid": [4, 2], "ink_share": INK_SHARE, "offset_grid_px": [min(SAMPLE_OFFSETS), max(SAMPLE_OFFSETS),
                                                                             SAMPLE_OFFSETS[1]-SAMPLE_OFFSETS[0]]},
    "claims": {
        "the_silhouette_reads_every_held_out_client": {"bar": 0.90, "unit": "per-slot identity, slots of one client pooled"},
        "the_silhouette_is_not_worse_on_any_held_out_client": {"bar": 0.0, "unit": "paired per-slot difference"},
        "the_silhouette_gain_is_real_on_the_pool": {"bar": 0.020, "unit": "pooled paired per-slot difference"},
    },
    "resolvable": {
        "unit": "slot",
        "slots": {"per_client": {"5": 1200, "3": 720, "4": 960}, "pooled": 2880},
        "mde": 0.006,
        "note": ("`tools/power_check.py --sd 0.3 --bar 0.020` plans `1,768` cases at `0.8` power, and this block"
                 " carries `2,880` pooled slots, so the `0.020` claim floor is above what this population resolves"),
    },
    "note": "granted box, instrument read, nothing ships; the panel is still not detected (EXP-168 closed that)",
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def collect(client, seed_base, boards, shapes):
    """The crops, the two reads' descriptors and the world's own pieces, on one declared block."""
    levels, silhouettes, pieces, rows, declared = [], [], [], [], []
    for index in range(boards):
        seed = seed_base+REAL_MATCH_CLIENTS_V4.index(client)*STRIDE+index
        world = simulate(seed, ARCHETYPE_ORDER[(REAL_MATCH_CLIENTS_V4.index(client)+index) % len(ARCHETYPE_ORDER)],
                         queue_length=client.queue_count)
        drawn = render_case_v4(world, client, seed ^ 0x5EED)
        boxes = slot_boxes(drawn, client)
        canvas = drawn.meta["canvas"]
        rows.append({"boxes": boxes, "count": client.queue_count, "canvas": canvas,
                     "inside": bool(boxes is not None and all(box[0] >= 0 and box[1] >= 0 and box[2] <= canvas[0]
                                                              and box[3] <= canvas[1] for box in boxes))})
        if boxes is None:
            return None
        board_levels, board_silhouettes, guesses = [], [], []
        for box in boxes:
            board_levels.append(slot_features(drawn.image, box))
            guess, _ = read(drawn.image, box, shapes)
            guesses.append(CLASSES.index(guess))
            board_silhouettes.append(guess)
        levels.append(np.stack(board_levels))
        silhouettes.append(guesses)
        pieces.append(list(world.queue[:client.queue_count]))
        declared.append(declared_slots(client, world))
        if (index+1) % 60 == 0:
            print(f"  {client.name}: {index+1} boards", flush=True)
    return {"rects": rows, "levels": np.stack(levels), "silhouette": np.stack(silhouettes),
            "pieces": pieces, "declared": declared}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT/"docs"/"exp169-silhouette-slots.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    shapes = patterns()
    clients = {client.name: client for client in REAL_MATCH_CLIENTS_V4}
    blocks, gates = {}, {}
    for name in TRAIN+tuple(HOLDOUT):
        blocks[name] = collect(clients[name], FIT_SEED if name in TRAIN else DECIDE_SEED, arguments.boards, shapes)
        if blocks[name] is None:
            raise SystemExit(f"{name}: the declared queue panel box could not be read on some board")
        print(f"{name}: {arguments.boards} boards collected", flush=True)

    gates["population_is_the_declared_block"] = bool(
        sorted(blocks) == sorted(TRAIN+tuple(HOLDOUT))
        and all(block["levels"].shape[0] == arguments.boards for block in blocks.values()))
    gates["the_capture_is_not_rotated"] = not any(client.rotate for client in clients.values())
    gates["the_slot_count_is_the_panels_own"] = bool(
        all(row["count"] == clients[name].queue_count for name, block in blocks.items() for row in block["rects"])
        and all(block["levels"].shape[1] == clients[name].queue_count for name, block in blocks.items()))
    gates["every_slot_crop_is_inside_the_canvas"] = bool(
        all(row["inside"] for block in blocks.values() for row in block["rects"]))
    gates["both_reads_see_the_same_crops"] = bool(
        all(block["levels"].shape[:2] == block["silhouette"].shape for block in blocks.values()))
    gates["the_silhouette_fits_nothing"] = bool(
        tuple(inspect.signature(read).parameters) == ("image", "box", "shapes", "offsets")
        and set(shapes) == set(CLASSES))
    gates["class_coverage_is_the_declared_one"] = bool(
        all({piece for board in block["pieces"] for piece in board} == set(CLASSES) for block in blocks.values()))
    def label_gate():
        for name, client in clients.items():
            aliases = set(ink_aliases_v4(client))
            for row, board in zip(blocks[name]["declared"], blocks[name]["pieces"]):
                expected = [("unknown", None) if piece in aliases else ("observed", piece) for piece in board]
                if row != expected:
                    return False
        return True

    gates["the_corpus_label_is_the_declared_ink_rule"] = bool(label_gate())

    prepared = {name: standardise(block["levels"].reshape(-1, block["levels"].shape[2]))
                for name, block in blocks.items()}
    fit_labels = np.concatenate([[CLASSES.index(piece) for board in blocks[name]["pieces"] for piece in board]
                                 for name in TRAIN])
    selection = {}
    for penalty in RIDGE_GRID:
        scores = {}
        for left_out in TRAIN:
            others = [name for name in TRAIN if name != left_out]
            weight = ridge(np.vstack([prepared[name] for name in others]),
                           np.concatenate([[CLASSES.index(piece) for board in blocks[name]["pieces"] for piece in board]
                                           for name in others]), penalty)
            truth = np.array([CLASSES.index(piece) for board in blocks[left_out]["pieces"] for piece in board])
            scores[left_out] = float((decide(weight, prepared[left_out]) == truth).mean())
        selection[str(penalty)] = {"per_client": scores, "mean": float(np.mean(list(scores.values())))}
    best = max(RIDGE_GRID, key=lambda penalty: (selection[str(penalty)]["mean"], penalty))
    weight = ridge(np.vstack([prepared[name] for name in TRAIN]), fit_labels, best)

    incumbent, silhouette, paired = {}, {}, {}
    for name in HOLDOUT:
        block = blocks[name]
        incumbent[name] = score(name, decide(weight, prepared[name]).reshape(block["levels"].shape[:2]), block)
        silhouette[name] = score(name, block["silhouette"], block)
        truth = np.array([[CLASSES.index(piece) for piece in board] for board in block["pieces"]])
        paired[name] = {"incumbent": float((decide(weight, prepared[name]).reshape(truth.shape) == truth).mean()),
                        "silhouette": float((block["silhouette"] == truth).mean()),
                        "difference": float(((block["silhouette"] == truth).mean()
                                             - (decide(weight, prepared[name]).reshape(truth.shape) == truth).mean())),
                        "slots": int(truth.size)}
    pooled = float(np.sum([row["difference"]*row["slots"] for row in paired.values()])
                   / np.sum([row["slots"] for row in paired.values()]))

    claims = {
        "the_silhouette_reads_every_held_out_client": {
            "claim": "every held-out client's per-slot silhouette identity is at least `0.90`",
            "verdict": "met" if all(entry["slot_accuracy"] >= 0.90 for entry in silhouette.values()) else "refused",
            "per_client": {name: {"value": entry["slot_accuracy"], "bar": 0.90, "slots": entry["slot_total"]}
                           for name, entry in silhouette.items()}},
        "the_silhouette_is_not_worse_on_any_held_out_client": {
            "claim": "the paired per-slot difference is at least `0.0` on every held-out client",
            "verdict": "met" if all(row["difference"] >= 0.0 for row in paired.values()) else "refused",
            "per_client": {name: {"value": row["difference"], "bar": 0.0, "slots": row["slots"]}
                           for name, row in paired.items()}},
        "the_silhouette_gain_is_real_on_the_pool": {
            "claim": "the pooled paired per-slot difference over the three held-out clients is at least `+0.020`",
            "verdict": "met" if pooled >= 0.020 else "refused",
            "pooled": pooled, "bar": 0.020, "slots": int(sum(row["slots"] for row in paired.values()))},
    }
    gate_failed = not all(gates.values())
    if gate_failed:
        determination = {"kind": "void", "detail": "an admission gate failed"}
    elif all(entry["verdict"] == "met" for entry in claims.values()):
        determination = {"kind": "silhouette-reads",
                         "detail": ("the declared cell template names the piece on every held-out client, where the"
                                    " grey-level read is blind on two")}
    elif any(entry["verdict"] == "met" for entry in claims.values()):
        determination = {"kind": "silhouette-partial", "detail": "some claims met; at least one refused"}
    else:
        determination = {"kind": "silhouette-fails", "detail": "no claim met: the silhouette does not read the slots"}

    report = {"experiment": "EXP-169", "git": git_state(),
              "question": ("does a queue slot's own silhouette name its piece on the held-out clients where the"
                           " palette's grey levels do not separate the pieces?"),
              "bar": BAR, "block": {"fit_seed": FIT_SEED, "decide_seed": DECIDE_SEED,
                                    "boards_per_client": arguments.boards},
              "incumbent": {"penalty": best, "selection": selection, "clients": incumbent},
              "silhouette": {"clients": silhouette},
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
                      "incumbent": {name: round(entry["slot_accuracy"], 6) for name, entry in incumbent.items()},
                      "silhouette": {name: round(entry["slot_accuracy"], 6) for name, entry in silhouette.items()},
                      "pooled_difference": round(pooled, 6), "seconds": report["seconds"]}, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
