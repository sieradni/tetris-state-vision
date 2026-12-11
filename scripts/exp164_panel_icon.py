"""EXP-164: does the hold panel carry its piece, and does an icon read fitted blind transfer?

EXP-154 scored the released read's own document and found it settles no hold at all: `0` of `120` boards, `0` of
`480` queue slots and `0` `all_three`, because the tool refuses those two components by policy. The page carries
"queue, hold and `all_three` remain unmeasured". This card measures the **information** the hold panel carries and
whether a read fitted only on the three training clients names a held-out client's held piece.

Nothing here is a read the tool ships. The panel box is granted from the client's declared layout - the same standing
EXP-029's granted lattice has - so this card is an information and transfer ceiling, not a deployable read. It does
not refit, retrain or threshold any occupancy arm, and it changes no release number.

The crop is the renderer's own content slot: `_panel_height` declares a `30`-pixel header for both panels and
`_draw_hold` insets the slot by `6` pixels, so the slot is the rect's rows from `y0 + 30 + 2` to `y1 - 6` and its
columns from `x0 + 6` to `x1 - 6`. Each slot is pooled to `16 x 8` and `8 x 4` grey levels, standardised per client
by that client's own boards (label-free), and read by one-vs-all ridge regression over the eight classes
`seven pieces + empty`. The ridge penalty is chosen by leave-one-training-client-out accuracy, on training labels
only, from the declared grid.

The truth is the world's own held piece, not the corpus label. That is the card's point: the corpus marks a held piece
`unknown` whenever its ink is shared with another piece (`ink_aliases_v4`), a per-cell rule applied to a whole icon.
The census reports how many held-out boards that hides, so the term's ceiling is visible whether or not the read
transfers.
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
FIT_SEED = 920000            # no prior card reads this draw
DECIDE_SEED = 930000         # no prior card reads this draw
STRIDE = 1000
HEADER = 30                  # `_panel_height`'s declared header for the hold and next panels
INSET = 6                    # `_draw_hold`'s slot inset from the rect
POOLS = ((16, 8), (8, 4))    # the pooled grey levels of the slot, at two scales
RIDGE_GRID = (1e-3, 1e-2, 1e-1)
CLASSES = tuple(sorted(PIECES))+("empty",)   # `PIECES` is a frozenset, so the order is fixed here, not by the process
IDENTITY_BAR = 0.90          # per held-out client, eight-class exact accuracy
EMPTY_BAR = 0.90             # per held-out client, recall on the boards whose hold is empty
POOLED_EMPTY_BAR = 0.95      # the same recall pooled over the three held-out clients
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
                        " clients' own labels; ties go to the larger penalty"),
    "truth": "the world's own held piece (empty where the world holds nothing), not the corpus label",
    "claims": {
        "icon_identity_transfers": {"bar": IDENTITY_BAR, "unit": "per-board eight-class exact accuracy"},
        "empty_is_read_from_the_panel": {"bar": EMPTY_BAR, "pooled_bar": POOLED_EMPTY_BAR,
                                         "unit": "recall on boards whose world hold is empty"},
    },
    "resolvable": {
        "unit": "board",
        "boards_per_client": BOARDS,
        "identity_se": ("`sqrt(.9*.1/240) = 0.019` at the `0.90` bar, so a miss of two boards is inside one"
                        " standard error and the claim is all-or-nothing per client"),
        "empty_note": ("the empty block is the smaller one (about `1` board in `8` on `blueprint`), so its bar is"
                       " a direction check and is stated as such"),
    },
    "note": ("the panel box is granted, so the figure is an information ceiling and not a deployable read; a"
             " deployable version needs panel detection, which is a separate card"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def declared_icon(client, world):
    """The corpus's own icon rule: a shared ink means the type is `unknown` (V-number: a per-cell rule on an icon)."""
    aliases = set(ink_aliases_v4(client))
    if world.hold is None:
        return ("empty", None)
    if world.hold in aliases:
        return ("unknown", None)
    return ("observed", world.hold)


def slot_box(drawn, client):
    """The hold slot in the saved image's pixels.

    `meta["layout"]` is the source layout; the saved image is the resampled capture, so every rect and every
    declared offset is scaled by `meta["resample_scale"]` (V-number: the first draft read the source rect).
    """
    rect = drawn.meta["layout"]["hold"]
    if rect is None:
        return None
    scale = float(drawn.meta.get("resample_scale") or 1.0)
    x0, y0, x1, y1 = (float(value)*scale for value in rect)
    icon = max(6, min(14, _icon(client.cell)))*scale   # `_draw_hold`'s own icon size, in saved pixels
    left, top = x0+INSET*scale, y0+HEADER*scale+2
    right, bottom = x1-INSET*scale, y1-INSET*scale
    if bottom-top < 2*icon or right-left < 4*icon:
        # The declared slot must hold a four-wide, two-high piece; a smaller band means the crop is not the slot.
        return None
    # `_mini_icon` centres the piece's bounding box in the slot, so the piece is inside this centred box.
    centre_x, centre_y = (left+right)/2, (top+bottom)/2
    return (centre_x-2*icon, centre_y-icon, centre_x+2*icon, centre_y+icon)


def slot_features(image, box):
    crop = image.crop(tuple(int(round(value)) for value in box)).convert("L")
    parts = [np.asarray(crop.resize(pool, Image.BILINEAR), dtype=np.float64).ravel()/255.0 for pool in POOLS]
    return np.concatenate(parts)


def standardise(matrix):
    mean = matrix.mean(0)
    deviation = matrix.std(0)
    deviation = np.where(deviation > 1e-9, deviation, 1.0)
    return (matrix-mean)/deviation, mean, deviation


def ridge(matrix, labels, penalty):
    design = np.hstack([matrix, np.ones((matrix.shape[0], 1))])
    target = np.eye(len(CLASSES))[labels]
    weight = np.linalg.solve(design.T@design+penalty*np.eye(design.shape[1]), design.T@target)
    return weight


def decide(weight, matrix):
    design = np.hstack([matrix, np.ones((matrix.shape[0], 1))])
    return (design@weight).argmax(1)


def collect(client, seed_base, boards):
    """Render the declared block and return the slot crop, the world's piece, and the corpus's own label."""
    rects, crops, pieces, declared = [], [], [], []
    for index in range(boards):
        seed = seed_base+client_index(client)*STRIDE+index
        world = simulate(seed, ARCHETYPE_ORDER[(client_index(client)+index) % len(ARCHETYPE_ORDER)],
                         queue_length=client.queue_count)
        drawn = render_case_v4(world, client, seed ^ 0x5EED)
        box = slot_box(drawn, client)
        rects.append({"rect": drawn.meta["layout"]["hold"], "box": box, "canvas": drawn.meta["layout"]["canvas"],
                      "inside": bool(box is not None and box[0] >= 0 and box[1] >= 0
                                     and box[2] <= drawn.meta["layout"]["canvas"][0]
                                     and box[3] <= drawn.meta["layout"]["canvas"][1])})
        crops.append(slot_features(drawn.image, box) if box else np.zeros(16*8+8*4))
        pieces.append("empty" if world.hold is None else world.hold)
        declared.append(declared_icon(client, world))
        if (index+1) % 60 == 0:
            print(f"  {client.name}: {index+1} boards", flush=True)
    return {"rects": rects, "features": np.stack(crops), "pieces": pieces, "declared": declared}


def client_index(client):
    return REAL_MATCH_CLIENTS_V4.index(client)


def census(block, client):
    declared = block["declared"]
    observed = sum(1 for status, piece in declared if status == "observed")
    empty = sum(1 for status, piece in declared if status == "empty")
    unknown = sum(1 for status, piece in declared if status == "unknown")
    hidden = sum(1 for (status, piece), piece_truth in zip(declared, block["pieces"])
                 if status == "unknown" and piece_truth != "empty")
    return {"boards": len(declared), "declared_observed": observed, "declared_empty": empty,
            "declared_unknown": unknown, "pieces_hidden_by_the_ink_rule": hidden,
            "ink_aliases": list(ink_aliases_v4(client)),
            "known_fraction": (observed+empty)/len(declared)}


def score(labels, predicted, block):
    truth = np.array([CLASSES.index(piece) for piece in block["pieces"]])
    exact = int((predicted == truth).sum())
    empty_boards = truth == CLASSES.index("empty")
    piece_boards = ~empty_boards
    majority = max(np.bincount(truth, minlength=len(CLASSES)))
    confusion = {}
    for wanted, got in zip(truth, predicted):
        key = CLASSES[int(wanted)]
        confusion.setdefault(key, {})
        cell = CLASSES[int(got)]
        confusion[key][cell] = confusion[key].get(cell, 0)+1
    return {"boards": int(truth.size), "exact": exact, "exact_accuracy": exact/truth.size,
            "majority_baseline": float(majority/truth.size),
            "empty_boards": int(empty_boards.sum()),
            "empty_called_empty": int((predicted[empty_boards] == CLASSES.index("empty")).sum()),
            "empty_recall": (float((predicted[empty_boards] == CLASSES.index("empty")).sum()/empty_boards.sum())
                             if empty_boards.any() else None),
            "piece_boards": int(piece_boards.sum()),
            "piece_accuracy": (float((predicted[piece_boards] == truth[piece_boards]).sum()/piece_boards.sum())
                               if piece_boards.any() else None),
            "class_counts": {name: int(count) for name, count in zip(CLASSES, np.bincount(truth,
                                                                                         minlength=len(CLASSES)))},
            "confusion": confusion, "label": labels}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--fit-seed", type=int, default=FIT_SEED)
    parser.add_argument("--decide-seed", type=int, default=DECIDE_SEED)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp164-panel-icon.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    clients = {client.name: client for client in REAL_MATCH_CLIENTS_V4}
    fit_blocks, decide_blocks, gates, census_rows, rects = {}, {}, {}, {}, {}
    for name in TRAIN+tuple(HOLDOUT):
        client = clients[name]
        seed_base = arguments.fit_seed if name in TRAIN else arguments.decide_seed
        block = collect(client, seed_base, arguments.boards)
        (fit_blocks if name in TRAIN else decide_blocks)[name] = block
        rects[name] = block["rects"]
        census_rows[name] = census(block, client)
        print(f"{name}: {arguments.boards} boards collected", flush=True)

    gates["population_is_the_declared_block"] = bool(
        all(block["features"].shape[0] == arguments.boards for block in fit_blocks.values())
        and all(block["features"].shape[0] == arguments.boards for block in decide_blocks.values())
        and sorted(fit_blocks) == sorted(TRAIN) and sorted(decide_blocks) == sorted(HOLDOUT))
    gates["the_capture_is_not_rotated"] = not any(client.rotate for client in clients.values())
    gates["every_crop_is_inside_the_canvas"] = bool(
        all(row["inside"] for rows in rects.values() for row in rows))
    gates["every_crop_carries_content"] = bool(
        all(float(np.asarray(block["features"]).std()) > 0.0 for block in
            list(fit_blocks.values())+list(decide_blocks.values())))

    # The corpus's own icon label must be the rule this card says it is, on both sides.
    def truth_gate(blocks):
        for name, block in blocks.items():
            client = clients[name]
            for (status, piece), piece_truth in zip(block["declared"], block["pieces"]):
                expected = declared_icon(client, _World(piece_truth))
                if (status, piece) != expected:
                    return False
        return True

    gates["corpus_label_is_the_declared_ink_rule"] = bool(truth_gate(fit_blocks) and truth_gate(decide_blocks))
    gates["class_coverage_is_the_declared_one"] = bool(
        all(set(block["pieces"]) == set(CLASSES) for block in
            list(fit_blocks.values())+list(decide_blocks.values())))

    fit_names = list(TRAIN)
    prepared = {}
    for name in fit_names+list(HOLDOUT):
        block = (fit_blocks if name in fit_blocks else decide_blocks)[name]
        scaled, mean, deviation = standardise(np.asarray(block["features"], dtype=np.float64))
        prepared[name] = scaled
    fit_matrix = np.vstack([prepared[name] for name in fit_names])
    fit_labels = np.concatenate([[CLASSES.index(piece) for piece in
                                  (fit_blocks[name]["pieces"])] for name in fit_names])

    selection = {}
    for penalty in RIDGE_GRID:
        scores = {}
        for left_out in fit_names:
            training = [name for name in fit_names if name != left_out]
            matrix = np.vstack([prepared[name] for name in training])
            labels = np.concatenate([[CLASSES.index(piece) for piece in fit_blocks[name]["pieces"]]
                                     for name in training])
            weight = ridge(matrix, labels, penalty)
            predicted = decide(weight, prepared[left_out])
            truth = np.array([CLASSES.index(piece) for piece in fit_blocks[left_out]["pieces"]])
            scores[left_out] = float((predicted == truth).mean())
        selection[str(penalty)] = {"per_client": scores, "mean": float(np.mean(list(scores.values())))}
    best = max(RIDGE_GRID, key=lambda penalty: (selection[str(penalty)]["mean"], penalty))
    weight = ridge(fit_matrix, fit_labels, best)

    hold = {}
    for name in HOLDOUT:
        predicted = decide(weight, prepared[name])
        hold[name] = score(name, predicted, decide_blocks[name])

    empty_pooled_denominator = sum(entry["empty_boards"] for entry in hold.values())
    empty_pooled_hits = sum(entry["empty_called_empty"] for entry in hold.values())
    pooled_empty = (empty_pooled_hits/empty_pooled_denominator) if empty_pooled_denominator else None
    claims = {
        "icon_identity_transfers": {
            "claim": ("every held-out client's eight-class exact accuracy on the granted hold slot is at least"
                      " `0.90`"),
            "verdict": "met" if all(entry["exact_accuracy"] >= IDENTITY_BAR for entry in hold.values())
                       else "refused",
            "per_client": {name: {"value": entry["exact_accuracy"], "bar": IDENTITY_BAR,
                                  "baseline": entry["majority_baseline"]} for name, entry in hold.items()}},
        "empty_is_read_from_the_panel": {
            "claim": ("every held-out client's recall on the boards whose world hold is empty is at least `0.90`"
                      " and the pooled recall is at least `0.95`"),
            "verdict": "met" if (pooled_empty is not None and pooled_empty >= POOLED_EMPTY_BAR
                                 and all(entry["empty_recall"] is not None and entry["empty_recall"] >= EMPTY_BAR
                                         for entry in hold.values())) else "refused",
            "per_client": {name: {"value": entry["empty_recall"], "bar": EMPTY_BAR,
                                  "boards": entry["empty_boards"]} for name, entry in hold.items()},
            "pooled": {"value": pooled_empty, "bar": POOLED_EMPTY_BAR, "boards": empty_pooled_denominator}},
    }
    gate_failed = not all(gates.values())
    if gate_failed:
        determination = {"kind": "void", "detail": "an admission gate failed"}
    elif all(entry["verdict"] == "met" for entry in claims.values()):
        determination = {"kind": "icon-transfers",
                         "detail": "both claims met on the granted box, on an image whose corpus labels hide the piece"}
    elif any(entry["verdict"] == "met" for entry in claims.values()):
        determination = {"kind": "icon-partial",
                         "detail": "one claim met; the other is refused on at least one held-out client"}
    else:
        determination = {"kind": "icon-fails",
                         "detail": "neither claim met: the panel's piece does not transfer to a held-out client"}

    report = {"experiment": "EXP-164", "git": git_state(),
              "question": ("does the granted hold panel carry its piece, and does a read fitted only on the three"
                           " training clients name a held-out client's held piece, on an image whose corpus label"
                           " calls a shared-ink piece `unknown`?"),
              "bar": BAR, "block": {"fit_seed": arguments.fit_seed, "decide_seed": arguments.decide_seed,
                                    "boards_per_client": arguments.boards},
              "reader": {"penalty": best, "selection": selection,
                                     "train_boards": int(fit_labels.size)},
              "gates": gates, "void": gate_failed, "deployable": False,
              "census": census_rows,
              "hold": {"boards_per_client": arguments.boards, "clients": hold},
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
               "exact": {name: round(entry["exact_accuracy"], 6) for name, entry in hold.items()},
               "empty_recall": {name: entry["empty_recall"] for name, entry in hold.items()},
               "seconds": report["seconds"]}
    print(json.dumps(summary, indent=1))
    return 1 if gate_failed else 0


class _World:
    """The two fields `declared_icon` reads, so the gate can re-run the rule from a recorded piece."""

    def __init__(self, piece):
        self.hold = None if piece == "empty" else piece


if __name__ == "__main__":
    raise SystemExit(main())
