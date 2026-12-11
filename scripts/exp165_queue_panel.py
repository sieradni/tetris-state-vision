"""EXP-165: does the queue panel carry its slots, and does an icon read fitted blind transfer?

EXP-164 scored the release gate's hold term at the granted panel box and found it decidable on one held-out client
(`fourtris`, `240` of `240` exact), partial on `blueprint` (`0.658333`), absent on `fourwide` (`0` of `240`), and hidden
by the corpus's own ink rule on `77.083%`/`63.333%` of the two aliased clients' boards. The queue is the same kind of
panel, drawn by the same `_mini_icon` at the same icon size, with `3`-`5` slots per board instead of one, and EXP-154
measured that the released read settles `0` of `480` queue slots. It is the next unread object and this card reads it.

Nothing here is a read the tool ships. The panel box is granted from the client's declared layout - the same standing
EXP-029's granted lattice and EXP-164's granted box have - so this is an information-and-transfer ceiling. It refits no
occupancy arm, moves no release number and adds nothing to the tool.

The crop is the renderer's own slot: `_panel_height` declares a `30`-pixel header for the next panel, `_draw_next`
insets by `6` pixels and stacks `queue_count` slots of `max(3*icon + 10, (height - 6 - 30)/count)` pixels, and
`_mini_icon` centres the piece in each slot. So the read crops a centred `4*icon` by `2*icon` box per slot, with
`icon = max(6, min(14, _icon(client.cell)))` and every offset scaled by the capture's `resample_scale`. Each crop is
pooled to `16 x 8` and `8 x 4` grey levels, standardised per client by that client's own slots (label-free), and read
by one-vs-all ridge regression over the seven pieces. The penalty is chosen by leave-one-training-client-out accuracy
on training labels only, from the declared grid.

The truth is the world's own queue, slot by slot. The census reports what the corpus's own label calls `unknown` under
`ink_aliases_v4`, so the term's ceiling is visible whether or not the read transfers.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4, ink_aliases_v4  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.render_v4 import _icon, render_case_v4  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402

BOARDS = 240                 # boards per client, both sides
FIT_SEED = 920000            # the block EXP-164 fit on; the queue is a different panel, so the reads are separate
DECIDE_SEED = 930000         # the block EXP-164 decided on, for the same reason
STRIDE = 1000
HEADER = 30                  # `_panel_height`'s declared header for the next panel
INSET = 6                    # `_draw_next`'s slot inset from the rect
POOLS = ((16, 8), (8, 4))    # the pooled grey levels of a slot, at two scales
RIDGE_GRID = (1e-3, 1e-2, 1e-1)
CLASSES = tuple(sorted(PIECES))   # only pieces: a queue slot has no empty state
SLOT_BAR = 0.90              # per held-out client, per-slot accuracy
JOINT_BAR = 0.90             # the per-slot bar the joint bar is derived from
HOLDOUT = tuple(client.name for client in REAL_MATCH_CLIENTS_V4 if client.held_out)
TRAIN = tuple(client.name for client in REAL_MATCH_CLIENTS_V4 if not client.held_out)
BAR = {
    "frame": "granted panel box from the client's declared layout (an information ceiling, EXP-029's standing)",
    "replaces": (),
    "boards_per_client": BOARDS,
    "fit_seed": FIT_SEED,
    "decide_seed": DECIDE_SEED,
    "stride": STRIDE,
    "crop": {"header_px": HEADER, "inset_px": INSET, "pools": [list(pool) for pool in POOLS]},
    "classes": list(CLASSES),
    "reader": "one-vs-all ridge regression on pooled grey levels, per-client label-free standardisation",
    "ridge_grid": list(RIDGE_GRID),
    "ridge_selection": ("the grid value with the highest leave-one-training-client-out accuracy on the training"
                        " clients' own slots; ties go to the larger penalty"),
    "truth": "the world's own queue, slot by slot",
    "claims": {
        "queue_slot_identity_transfers": {"bar": SLOT_BAR, "unit": "per-slot accuracy, slots of one held-out client pooled"},
        "the_queue_board_is_exact": {"bar": JOINT_BAR,
                                     "derivation": ("`0.90 ** queue_count` for that client, the joint exactness a"
                                                    " reader at the per-slot bar reaches if its slot errors are"
                                                    " independent: `0.59049` at five slots, `0.6561` at four,"
                                                    " `0.729` at three"),
                                     "unit": "per-board joint exactness over every declared slot"},
    },
    "resolvable": {
        "unit": "slot and board",
        "boards_per_client": BOARDS,
        "slot_se": ("`sqrt(.9*.1/n)` with `n = 240*queue_count` slots per client: `0.0123` at three slots,"
                    " `0.0095` at five"),
        "joint_note": ("the joint figure counts boards, so `240` boards resolve about `0.019` at `0.9`; the joint"
                       " bar is derived from the per-slot bar and is a direction check at the smaller clients"),
    },
    "note": ("the panel box is granted, so the figure is an information ceiling and not a deployable read; a"
             " deployable version needs panel detection, which is a separate card"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def declared_slots(client, world):
    """The corpus's own icon rule, slot by slot: a shared ink means the type is `unknown`."""
    aliases = set(ink_aliases_v4(client))
    return [("unknown" if piece in aliases else "observed", None if piece in aliases else piece)
            for piece in world.queue[:client.queue_count]]


def slot_boxes(drawn, client):
    """Every queue slot in the saved image's pixels, or `None` if the panel cannot be read."""
    rect = drawn.meta["layout"]["next"]
    if rect is None:
        return None
    count = client.queue_count
    if count <= 0:
        return None
    scale = float(drawn.meta.get("resample_scale") or 1.0)
    # The slot arithmetic is the renderer's, in the source layout's pixels; only the finished box is scaled.
    x0, y0, x1, y1 = (float(value) for value in rect)
    top = y0+HEADER
    slot_height = max(3*_icon(client.cell)+10, int((y1-top-6)//count))
    icon = max(6, min(14, _icon(client.cell)))
    left, right = x0+INSET, x1-INSET
    if right-left < 4*icon:
        return None
    boxes = []
    for index in range(count):
        upper = top+index*slot_height
        lower = min(y1-4, top+(index+1)*slot_height-3)
        if lower-upper < 2*icon:
            return None
        centre_x, centre_y = (left+right)/2, (upper+lower)/2
        boxes.append(tuple(value*scale for value in (centre_x-2*icon, centre_y-icon,
                                                     centre_x+2*icon, centre_y+icon)))
    return boxes


def slot_features(image, box):
    crop = image.crop(tuple(int(round(value)) for value in box)).convert("L")
    parts = [np.asarray(crop.resize(pool, Image.BILINEAR), dtype=np.float64).ravel()/255.0 for pool in POOLS]
    return np.concatenate(parts)


def standardise(matrix):
    mean = matrix.mean(0)
    deviation = matrix.std(0)
    deviation = np.where(deviation > 1e-9, deviation, 1.0)
    return (matrix-mean)/deviation


def ridge(matrix, labels, penalty):
    design = np.hstack([matrix, np.ones((matrix.shape[0], 1))])
    target = np.eye(len(CLASSES))[labels]
    weight = np.linalg.solve(design.T@design+penalty*np.eye(design.shape[1]), design.T@target)
    return weight


def decide(weight, matrix):
    design = np.hstack([matrix, np.ones((matrix.shape[0], 1))])
    return (design@weight).argmax(1)


def client_index(client):
    return REAL_MATCH_CLIENTS_V4.index(client)


def collect(client, seed_base, boards):
    """Render the declared block and return every slot crop, the world's pieces, and the corpus's own labels."""
    rects, crops, rounds, declared = [], [], [], []
    for index in range(boards):
        seed = seed_base+client_index(client)*STRIDE+index
        world = simulate(seed, ARCHETYPE_ORDER[(client_index(client)+index) % len(ARCHETYPE_ORDER)],
                         queue_length=client.queue_count)
        drawn = render_case_v4(world, client, seed ^ 0x5EED)
        boxes = slot_boxes(drawn, client)
        canvas = drawn.meta["canvas"]
        rects.append({"boxes": boxes, "count": client.queue_count, "canvas": canvas,
                      "inside": bool(boxes is not None and all(box[0] >= 0 and box[1] >= 0
                                                               and box[2] <= canvas[0] and box[3] <= canvas[1]
                                                               for box in boxes))})
        if boxes is None:
            return None
        crops.append(np.stack([slot_features(drawn.image, box) for box in boxes]))
        rounds.append(list(world.queue[:client.queue_count]))
        declared.append(declared_slots(client, world))
        if (index+1) % 60 == 0:
            print(f"  {client.name}: {index+1} boards", flush=True)
    return {"rects": rects, "slots": np.stack(crops), "pieces": rounds, "declared": declared}


def census(block, client):
    declared = block["declared"]
    slots = [entry for board in declared for entry in board]
    return {"boards": len(declared), "slots": len(slots),
            "declared_observed": sum(1 for status, _ in slots if status == "observed"),
            "declared_unknown": sum(1 for status, _ in slots if status == "unknown"),
            "known_fraction": (sum(1 for status, _ in slots if status == "observed")/len(slots) if slots else None),
            "ink_aliases": list(ink_aliases_v4(client))}


def score(name, predicted, block):
    """Per-slot, per-index and joint per-board figures for one client."""
    pieces = block["pieces"]
    truth = np.array([[CLASSES.index(piece) for piece in board] for board in pieces])
    hits = predicted == truth
    per_slot = float(hits.mean())
    slots = truth.shape[1]
    per_index = [float(hits[:, index].mean()) for index in range(slots)]
    joint = float(hits.all(axis=1).mean())
    confusion = {}
    for board_truth, board_prediction in zip(truth, predicted):
        for wanted, got in zip(board_truth, board_prediction):
            row = confusion.setdefault(CLASSES[int(wanted)], {})
            key = CLASSES[int(got)]
            row[key] = row.get(key, 0)+1
    return {"client": name, "boards": int(truth.shape[0]), "slots": int(slots),
            "slot_accuracy": per_slot, "per_index_accuracy": per_index,
            "slot_hits": int(hits.sum()), "slot_total": int(hits.size),
            "joint_exact_boards": int(hits.all(axis=1).sum()), "joint_accuracy": joint,
            "majority_baseline": float(np.bincount(truth.ravel(), minlength=len(CLASSES)).max()/hits.size),
            "confusion": confusion}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--fit-seed", type=int, default=FIT_SEED)
    parser.add_argument("--decide-seed", type=int, default=DECIDE_SEED)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp165-queue-panel.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    clients = {client.name: client for client in REAL_MATCH_CLIENTS_V4}
    fit_blocks, decide_blocks, gates, census_rows, rects = {}, {}, {}, {}, {}
    for name in TRAIN+tuple(HOLDOUT):
        client = clients[name]
        seed_base = arguments.fit_seed if name in TRAIN else arguments.decide_seed
        block = collect(client, seed_base, arguments.boards)
        if block is None:
            raise SystemExit(f"{name}: the declared queue panel box could not be read on some board")
        (fit_blocks if name in TRAIN else decide_blocks)[name] = block
        rects[name] = block["rects"]
        census_rows[name] = census(block, client)
        print(f"{name}: {arguments.boards} boards collected", flush=True)

    gates["population_is_the_declared_block"] = bool(
        all(block["slots"].shape[0] == arguments.boards for block in fit_blocks.values())
        and all(block["slots"].shape[0] == arguments.boards for block in decide_blocks.values())
        and sorted(fit_blocks) == sorted(TRAIN) and sorted(decide_blocks) == sorted(HOLDOUT))
    gates["the_capture_is_not_rotated"] = not any(client.rotate for client in clients.values())
    gates["the_slot_count_is_the_panels_own"] = bool(
        all(row["count"] == clients[name].queue_count for name, rows in rects.items() for row in rows)
        and all(block["slots"].shape[1] == clients[name].queue_count
                for name, block in list(fit_blocks.items())+list(decide_blocks.items())))
    gates["every_slot_crop_is_inside_the_canvas"] = bool(
        all(row["inside"] for rows in rects.values() for row in rows))
    gates["every_slot_crop_carries_content"] = bool(
        all(float(block["slots"].std()) > 0.0 for block in list(fit_blocks.values())+list(decide_blocks.values())))

    def truth_gate(blocks):
        for name, block in blocks.items():
            client = clients[name]
            for board_declared, board_pieces in zip(block["declared"], block["pieces"]):
                expected = [("unknown", None) if piece in set(ink_aliases_v4(client))
                            else ("observed", piece) for piece in board_pieces]
                if board_declared != expected:
                    return False
        return True

    gates["corpus_label_is_the_declared_ink_rule"] = bool(truth_gate(fit_blocks) and truth_gate(decide_blocks))
    gates["class_coverage_is_the_declared_one"] = bool(
        all({piece for board in block["pieces"] for piece in board} == set(CLASSES)
            for block in list(fit_blocks.values())+list(decide_blocks.values())))

    prepared = {}
    for name in list(TRAIN)+list(HOLDOUT):
        block = (fit_blocks if name in fit_blocks else decide_blocks)[name]
        flat = np.asarray(block["slots"], dtype=np.float64).reshape(-1, block["slots"].shape[2])
        prepared[name] = standardise(flat)
    fit_matrix = np.vstack([prepared[name] for name in TRAIN])
    fit_labels = np.concatenate([[CLASSES.index(piece) for board in fit_blocks[name]["pieces"] for piece in board]
                                 for name in TRAIN])

    selection = {}
    for penalty in RIDGE_GRID:
        scores = {}
        for left_out in TRAIN:
            training = [name for name in TRAIN if name != left_out]
            matrix = np.vstack([prepared[name] for name in training])
            labels = np.concatenate([[CLASSES.index(piece) for board in fit_blocks[name]["pieces"] for piece in board]
                                     for name in training])
            weight = ridge(matrix, labels, penalty)
            predicted = decide(weight, prepared[left_out])
            truth = np.array([CLASSES.index(piece) for board in fit_blocks[left_out]["pieces"] for piece in board])
            scores[left_out] = float((predicted == truth).mean())
        selection[str(penalty)] = {"per_client": scores, "mean": float(np.mean(list(scores.values())))}
    best = max(RIDGE_GRID, key=lambda penalty: (selection[str(penalty)]["mean"], penalty))

    # The reader is fitted on the training clients' slots only; the held-out slots are read once, in place.
    weight = ridge(fit_matrix, fit_labels, best)
    queue = {}
    for name in HOLDOUT:
        block = decide_blocks[name]
        predicted = decide(weight, prepared[name]).reshape(block["slots"].shape[0], block["slots"].shape[1])
        queue[name] = score(name, predicted, block)

    claims = {
        "queue_slot_identity_transfers": {
            "claim": ("every held-out client's per-slot accuracy over its own queue slots is at least `0.90`"),
            "verdict": "met" if all(entry["slot_accuracy"] >= SLOT_BAR for entry in queue.values()) else "refused",
            "per_client": {name: {"value": entry["slot_accuracy"], "bar": SLOT_BAR,
                                  "slots": entry["slot_total"], "baseline": entry["majority_baseline"]}
                           for name, entry in queue.items()}},
        "the_queue_board_is_exact": {
            "claim": ("every held-out client's per-board joint exactness over all its declared slots is at least"
                      " `0.90 ** queue_count`"),
            "verdict": "met" if all(entry["joint_accuracy"] >= JOINT_BAR**entry["slots"]
                                    for entry in queue.values()) else "refused",
            "per_client": {name: {"value": entry["joint_accuracy"], "bar": JOINT_BAR**entry["slots"],
                                  "slots": entry["slots"], "boards": entry["boards"]}
                           for name, entry in queue.items()}},
    }
    gate_failed = not all(gates.values())
    if gate_failed:
        determination = {"kind": "void", "detail": "an admission gate failed"}
    elif all(entry["verdict"] == "met" for entry in claims.values()):
        determination = {"kind": "queue-transfers",
                         "detail": "both claims met on the granted box, on an image whose corpus labels hide slots"}
    elif any(entry["verdict"] == "met" for entry in claims.values()):
        determination = {"kind": "queue-partial",
                         "detail": "one claim met; the other is refused on at least one held-out client"}
    else:
        determination = {"kind": "queue-fails",
                         "detail": "neither claim met: the panel's slots do not transfer to a held-out client"}

    report = {"experiment": "EXP-165", "git": git_state(),
              "question": ("does the granted queue panel carry its slots, and does a read fitted only on the three"
                           " training clients name a held-out client's queued pieces, on an image whose corpus label"
                           " calls a shared-ink slot `unknown`?"),
              "bar": BAR, "block": {"fit_seed": arguments.fit_seed, "decide_seed": arguments.decide_seed,
                                    "boards_per_client": arguments.boards},
              "reader": {"penalty": best, "selection": selection, "train_slots": int(fit_labels.size)},
              "gates": gates, "void": gate_failed, "deployable": False,
              "census": census_rows,
              "queue": {"boards_per_client": arguments.boards, "clients": queue},
              "claims": claims, "determination": determination,
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    summary = {"gates": gates, "penalty": best, "verdict": determination["kind"],
               "claims": {name: entry["verdict"] for name, entry in claims.items()},
               "slot_accuracy": {name: round(entry["slot_accuracy"], 6) for name, entry in queue.items()},
               "joint": {name: round(entry["joint_accuracy"], 6) for name, entry in queue.items()},
               "seconds": report["seconds"]}
    print(json.dumps(summary, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
