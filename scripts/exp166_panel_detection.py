"""EXP-166: does the frame carry the panel slot boxes that EXP-164 and EXP-165 were granted?

EXP-164 and EXP-165 measured the release gate's hold and queue terms at boxes the client's declared layout *granted*.
Both cards end on the same sentence: the box is an information ceiling. This card takes the step from a granted box to
a predicted one, on the object the two cards actually crop - the panel's own slot rectangles: the hold slot and
`queue_count` stacked queue slots.

The detector sees the saved frame and nothing else: no client, no layout, no palette, no canvas size. What it uses is a
structural fact the card declares before the run: a panel's slots are fills of one colour, and a queue is a column of
them at one even stride, with the hold slot of the same width at the queue's own top. It is a deterministic read-out,
declared as an instrument and not on the inference path, fitted to nothing: every threshold is fixed before the run.

The card also measures the mechanism behind a miss instead of asserting it. Inside every granted slot it measures the
slot fill's own bounding box and its inset from the slot's edges, so a reconstruction error is reported as a measured
inset and not as a story about the renderer.

The empty case is declared: half of every block renders with an empty hold slot, which the renderer draws as the word
`EMPTY` inside the same fill, so the slot must be found from its fill and not from a piece. The impossible case is
declared too: on a client whose frame offers no column at the declared stride the detector returns nothing, and that is
scored as a miss rather than dropped from the population.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.render_v4 import _icon, render_case_v4  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp165_queue_panel import HEADER, INSET  # noqa: E402

BOARDS = 60                  # boards per client: the object is geometry, and geometry needs fewer boards
FIT_SEED = 960000            # the block the control box is read from
DECIDE_SEED = 970000         # the block the held-out clients are decided on
STRIDE = 1000
SCALE = 8                    # the colour quantisation: one bucket per `8` grey levels per channel
COLOURS = 24                 # the frame's most frequent quantised colours, ranked by pixel count
MIN_WIDTH = 40               # a slot fill is at least this wide
MIN_HEIGHT = 12              # a slot fill is at least this tall
MIN_PIXELS = 300             # a slot fill covers at least this many pixels
BORDER = 1                   # the fill sits this far inside the slot's own outline
STACK = 3                    # a queue is at least this many stacked fills
MAX_STACK = 6                # a panel column is a preview column; the playfield's 20 rows are longer
STRIDE_SLACK = 3             # the stack's spacing is even to this many pixels
TOP_SLACK = 4                # the hold slot and the queue's first slot start at one top
WIDTH_SLACK = 4              # every slot of a panel is drawn at one width
FILL_SHARE = 0.40            # a granted slot's modal colour covers at least this share of its box
BLOB_PIXELS = 40             # a colour inside a box counts as content at this many pixels
TOLERANCE = 0.90             # the IoU at which a predicted slot is the granted one
BAR = 0.90                   # per held-out client, per claim
EMPTY_SHARE = 0.5            # the declared share of boards rendered with an empty hold slot
GRANTED = "the renderer's own slot rectangles, from the client's declared layout"
TRAIN = tuple(client.name for client in REAL_MATCH_CLIENTS_V4 if not client.held_out)
HOLDOUT = tuple(client.name for client in REAL_MATCH_CLIENTS_V4 if client.held_out)
CARD = {
    "frame": "the saved frame alone: no client, layout, palette or canvas is granted to the detector",
    "replaces": (),
    "boards_per_client": BOARDS,
    "fit_seed": FIT_SEED,
    "decide_seed": DECIDE_SEED,
    "stride": STRIDE,
    "granted": GRANTED,
    "detector": {
        "kind": "deterministic read-out, declared as an instrument and not on the inference path",
        "quantisation": SCALE,
        "colours_ranked": COLOURS,
        "min_width": MIN_WIDTH,
        "min_height": MIN_HEIGHT,
        "min_pixels": MIN_PIXELS,
        "border": BORDER,
        "stack": STACK,
        "max_stack": MAX_STACK,
        "stride_slack": STRIDE_SLACK,
        "top_slack": TOP_SLACK,
        "width_slack": WIDTH_SLACK,
        "rule": ("the queue is the frame's longest column of equal-width fills at one even stride; the hold slot is"
                 " the fill of that width at the queue's own top in another column"),
    },
    "diagnostic": ("inside every granted slot, the slot fill's modal colour, its bounding box and its inset from the"
                   " slot's four edges, in pixels: a measured reconstruction error, not a stated cause"),
    "content": {"blob_pixels": BLOB_PIXELS, "unit": "distinct quantised colours inside the box, at least this many pixels"},
    "tolerance": TOLERANCE,
    "empty_share": EMPTY_SHARE,
    "control": "one fixed rectangle at the training clients' median frame position, with no image read",
    "claims": {
        "the_queue_slots_are_recovered": {"bar": BAR, "unit": "queue slots, per held-out client"},
        "the_hold_slot_is_recovered": {"bar": BAR, "unit": "boards, the hold slot of each"},
        "the_empty_hold_is_recovered": {"bar": BAR, "unit": "empty-hold boards, per held-out client"},
        "the_pieces_are_carried": {"bar": BAR, "unit": "slots whose content count equals the granted box's"},
    },
    "resolvable": {
        "unit": "slot",
        "slots_per_client": "`120`-`240` queue slots and `60` hold slots, at the declared queue counts",
        "se": "`sqrt(.9*.1/n)` at `n = 240` is `0.0194`; the bar is a direction check, not a tight interval",
    },
    "note": ("the boxes this predicts are the slots a granted layout would give, so the read inside them stays"
             " EXP-164's and EXP-165's; this card moves the granted-versus-measured line and claims no read of its own"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def quantise(image):
    return np.asarray(image.convert("RGB"), dtype=np.uint8) // SCALE


def components(mask):
    """Four-connected components of a boolean mask, as `(pixels, bbox)`, by row runs and a union-find."""
    heights, widths = mask.shape
    padded = np.zeros((heights, widths+2), dtype=np.int8)
    padded[:, 1:-1] = mask
    edges = np.diff(padded, axis=1)
    starts = np.argwhere(edges == 1)
    ends = np.argwhere(edges == -1)
    if starts.size == 0:
        return []
    first, last, rows = starts[:, 1], ends[:, 1], starts[:, 0]
    parent = list(range(starts.shape[0]))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)

    row_start = np.searchsorted(rows, np.arange(heights+1))
    for row in range(heights-1):
        above = np.arange(row_start[row], row_start[row+1])
        below = np.arange(row_start[row+1], row_start[row+2])
        if above.size == 0 or below.size == 0:
            continue
        left_index = 0
        for below_index in below:
            while left_index < above.size and last[above[left_index]] <= first[below_index]:
                left_index += 1
            probe = left_index
            while probe < above.size and first[above[probe]] < last[below_index]:
                union(int(above[probe]), int(below_index))
                probe += 1

    roots = np.array([find(index) for index in range(starts.shape[0])])
    found = []
    for root in np.unique(roots):
        members = np.flatnonzero(roots == root)
        found.append({"pixels": int((last[members]-first[members]).sum()),
                      "box": (int(first[members].min()), int(rows[members].min()),
                              int(last[members].max()), int(rows[members].max())+1)})
    return found


def inflate(box, canvas):
    left, top, right, bottom = box
    return (max(0, left-BORDER), max(0, top-BORDER), min(canvas[0], right+BORDER), min(canvas[1], bottom+BORDER))


def stack_of(boxes):
    """The longest column of near-equal-width boxes whose tops follow one even stride."""
    best = []
    for anchor in boxes:
        width = anchor[2]-anchor[0]
        column = sorted([box for box in boxes
                         if abs((box[2]-box[0])-width) <= WIDTH_SLACK
                         and box[1] > anchor[1] and box[0] < anchor[2] and anchor[0] < box[2]],
                        key=lambda box: box[1])
        run, stride = [anchor], None
        for box in column:
            step = box[1]-run[-1][1]
            if step <= 0:
                continue
            if stride is None or abs(step-stride) <= STRIDE_SLACK:
                run.append(box)
                stride = step if stride is None else stride
        if len(run) > len(best):
            best = run
    return best


def detect(image):
    """The panel slots from the frame alone: the longest even-stride column of one fill and the fill at its top."""
    quantised = quantise(image)
    canvas = (quantised.shape[1], quantised.shape[0])
    keys, counts = np.unique(quantised.reshape(-1, 3), axis=0, return_counts=True)
    order = np.argsort(counts)[::-1][:COLOURS]
    best = None
    for index in order:
        boxes = []
        for entry in components(np.all(quantised == keys[index], axis=2)):
            left, top, right, bottom = entry["box"]
            if right-left < MIN_WIDTH or bottom-top < MIN_HEIGHT or entry["pixels"] < MIN_PIXELS:
                continue
            boxes.append(entry["box"])
        if len(boxes) < STACK:
            continue
        column = stack_of(boxes)
        if not STACK <= len(column) <= MAX_STACK:
            continue
        width = column[0][2]-column[0][0]
        holds = [box for box in boxes
                 if abs((box[2]-box[0])-width) <= WIDTH_SLACK and abs(box[1]-column[0][1]) <= TOP_SLACK
                 and not (box[0] < column[0][2] and column[0][0] < box[2])]
        if not holds:
            continue
        score = (len(column), sum(box[3]-box[1] for box in column))
        if best is None or score > best[0]:
            best = (score, tuple(int(value) for value in keys[index].tolist()), holds[:1], column)
    if best is None:
        return None
    return {"colour": best[1], "hold": inflate(best[2][0], canvas),
            "queue": [inflate(box, canvas) for box in best[3]]}


def fill_inset(quantised, box):
    """The slot fill's own box inside a granted slot, and its inset from the slot's four edges, in pixels."""
    left, top, right, bottom = [int(round(value)) for value in box]
    patch = quantised[top:bottom, left:right]
    if patch.size == 0:
        return None
    keys, counts = np.unique(patch.reshape(-1, 3), axis=0, return_counts=True)
    colour = keys[int(np.argmax(counts))]
    mask = np.all(patch == colour, axis=2)
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if rows.size == 0 or columns.size == 0:
        return None
    return {"share": float(counts.max()/(right-left)*(1.0/(bottom-top))),
            "inset": [int(columns[0]), int(rows[0]), int(patch.shape[1]-1-columns[-1]),
                      int(patch.shape[0]-1-rows[-1])]}


def content_count(quantised, box):
    """The distinct quantised colours inside a box that cover at least `BLOB_PIXELS` pixels."""
    left, top, right, bottom = [int(round(value)) for value in box]
    patch = quantised[max(0, top):bottom, max(0, left):right].reshape(-1, 3)
    if patch.size == 0:
        return 0
    keys, counts = np.unique(patch, axis=0, return_counts=True)
    return int((counts >= BLOB_PIXELS).sum())


def iou(first, second):
    ax0, ay0, ax1, ay1 = first
    bx0, by0, bx1, by1 = second
    inter = max(0, min(ax1, bx1)-max(ax0, bx0))*max(0, min(ay1, by1)-max(ay0, by0))
    union = (ax1-ax0)*(ay1-ay0)+(bx1-bx0)*(by1-by0)-inter
    return inter/union if union else 0.0


def slot_boxes(drawn, client):
    """The renderer's own slots, hold and queue, in the saved image's pixels (the box EXP-164/165 crop from)."""
    scale = float(drawn.meta.get("resample_scale") or 1.0)
    layout = drawn.meta["layout"]
    hold, next_rect = layout["hold"], layout["next"]
    if hold is None or next_rect is None:
        return None
    count = client.queue_count
    hx0, hy0, hx1, hy1 = (float(value) for value in hold)
    x0, y0, x1, y1 = (float(value) for value in next_rect)
    top = y0+HEADER
    height = max(3*_icon(client.cell)+10, int((y1-top-6)//count))
    queue = [tuple(value*scale for value in (x0+INSET, top+index*height, x1-INSET,
                                             min(y1-4, top+(index+1)*height-3))) for index in range(count)]
    return {"hold": tuple(value*scale for value in (hx0+INSET, hy0+HEADER+2, hx1-INSET, hy1-6)), "queue": queue}


def declared_block(client, name, seed_base, boards):
    """Render the declared block and keep only the numbers the card scores: no frame is retained (V-391)."""
    rows = []
    for index in range(boards):
        seed = seed_base+REAL_MATCH_CLIENTS_V4.index(client)*STRIDE+index
        world = simulate(seed, ARCHETYPE_ORDER[(REAL_MATCH_CLIENTS_V4.index(client)+index) % len(ARCHETYPE_ORDER)],
                         queue_length=client.queue_count)
        empty = index % 2 == 0 and EMPTY_SHARE > 0
        if empty:
            world = replace(world, hold=None)
        drawn = render_case_v4(world, client, seed ^ 0x5EED)
        granted = slot_boxes(drawn, client)
        if granted is None:
            return None
        canvas = drawn.image.size
        quantised = quantise(drawn.image)
        detection = detect(drawn.image)
        invalids = all(0 <= box[0] < box[2] <= canvas[0] and 0 <= box[1] < box[3] <= canvas[1]
                       for box in [granted["hold"]]+list(granted["queue"]))
        drawn = None
        hold_guess = detection["hold"] if detection else None
        queue_predicted = detection["queue"] if detection else []
        slots = [granted["hold"]]+list(granted["queue"])
        insets = [fill_inset(quantised, box) for box in slots]
        content = []
        for position, slot in enumerate(slots):
            guess = hold_guess if position == 0 else (
                max(queue_predicted, key=lambda box: iou(slot, box)) if queue_predicted else None)
            agrees = guess is not None and content_count(quantised, slot) == content_count(quantised, guess)
            content.append(bool(agrees))
        rows.append({"canvas": canvas, "empty": bool(empty), "inside": bool(invalids),
                     "granted": granted, "found": detection is not None,
                     "hold_iou": iou(granted["hold"], hold_guess) if hold_guess else 0.0,
                     "queue_ious": [max((iou(slot, box) for box in queue_predicted), default=0.0)
                                    for slot in granted["queue"]],
                     "content_agree": content,
                     "insets": [item for item in insets if item is not None],
                     "drawn": all(item is not None and item["share"] >= FILL_SHARE for item in insets)})
        if (index+1) % 20 == 0:
            print(f"  {name}: {index+1} boards", flush=True)
    return rows


def score_client(name, rows, control_box):
    """Queue-slot, hold-slot, empty-case, content and reconstruction figures for one client's block."""
    queue_hits = queue_total = 0
    hold_hits = empty_hits = empty_boards = 0
    content_agree = content_total = 0
    control_hits = 0
    io_us, control_io_us, insets = [], [], []
    misses = 0
    for row in rows:
        predicted = row["queue_ious"]
        if not row["found"]:
            misses += 1
        insets.extend(row["insets"])
        for value in predicted:
            queue_total += 1
            io_us.append(value)
            if value >= TOLERANCE:
                queue_hits += 1
        io_us.append(row["hold_iou"])
        if row["hold_iou"] >= TOLERANCE:
            hold_hits += 1
        if row["empty"]:
            empty_boards += 1
            if row["hold_iou"] >= TOLERANCE:
                empty_hits += 1
        content_total += len(row["content_agree"])
        content_agree += sum(1 for value in row["content_agree"] if value)
        if control_box is not None:
            for slot in [row["granted"]["hold"]]+list(row["granted"]["queue"]):
                value = iou(slot, control_box)
                control_io_us.append(value)
                control_hits += 1 if value >= TOLERANCE else 0
    slots = queue_total+len(rows)
    return {
        "client": name, "boards": len(rows), "boards_without_a_prediction": misses,
        "queue_slots": queue_total, "queue_hits": queue_hits,
        "queue_accuracy": (queue_hits/queue_total if queue_total else None),
        "hold_slots": len(rows), "hold_hits": hold_hits, "hold_accuracy": hold_hits/len(rows),
        "empty_boards": empty_boards, "empty_hits": empty_hits,
        "empty_accuracy": (empty_hits/empty_boards if empty_boards else None),
        "content_slots": content_total, "content_agree": content_agree,
        "content_accuracy": (content_agree/content_total if content_total else None),
        "mean_iou": float(np.mean(io_us)) if io_us else None,
        "median_iou": float(np.median(io_us)) if io_us else None,
        "min_iou": float(np.min(io_us)) if io_us else None,
        "max_iou": float(np.max(io_us)) if io_us else None,
        "control_accuracy": (control_hits/slots if control_box is not None else None),
        "control_mean_iou": float(np.mean(control_io_us)) if control_io_us else None,
        "fill_share_mean": float(np.mean([item["share"] for item in insets])) if insets else None,
        "inset_median": ([float(np.median([item["inset"][index] for item in insets])) for index in range(4)]
                         if insets else None),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--fit-seed", type=int, default=FIT_SEED)
    parser.add_argument("--decide-seed", type=int, default=DECIDE_SEED)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp166-panel-detection.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    clients = {client.name: client for client in REAL_MATCH_CLIENTS_V4}
    blocks, gates = {}, {}

    for name in TRAIN+HOLDOUT:
        client = clients[name]
        seed_base = arguments.fit_seed if name in TRAIN else arguments.decide_seed
        rows = declared_block(client, name, seed_base, arguments.boards)
        if rows is None:
            raise SystemExit(f"{name}: a declared slot box is missing, so the card cannot be scored there")
        blocks[name] = rows
        print(f"{name}: {arguments.boards} boards detected", flush=True)

    gates["population_is_the_declared_block"] = bool(
        all(len(blocks[name]) == arguments.boards for name in TRAIN+HOLDOUT))
    gates["the_capture_is_not_rotated"] = not any(client.rotate for client in clients.values())
    gates["the_granted_box_is_the_renderers_own"] = bool(
        all(row["inside"] for rows in blocks.values() for row in rows))
    gates["the_slot_count_is_the_panels_own"] = bool(
        all(len(row["granted"]["queue"]) == clients[name].queue_count for name, rows in blocks.items()
            for row in rows))

    gates["every_granted_slot_is_drawn"] = bool(all(row["drawn"] for rows in blocks.values() for row in rows))
    gates["the_empty_hold_is_half_of_every_block"] = bool(
        all(abs(sum(1 for row in rows if row["empty"])/len(rows) - EMPTY_SHARE) < 1e-9 for rows in blocks.values()))
    gates["the_detector_sees_no_layout"] = bool(detect.__code__.co_argcount == 1)

    fractions = []
    for name in TRAIN:
        for row in blocks[name]:
            for slot in list(row["granted"]["queue"])+[row["granted"]["hold"]]:
                fractions.append((slot[0]/row["canvas"][0], slot[1]/row["canvas"][1],
                                  slot[2]/row["canvas"][0], slot[3]/row["canvas"][1]))
    control = tuple(float(value) for value in np.median(np.asarray(fractions), axis=0))
    control_boxes = {name: tuple(int(round(value*scale)) for value, scale in
                                 zip(control, (blocks[name][0]["canvas"][0], blocks[name][0]["canvas"][1],
                                               blocks[name][0]["canvas"][0], blocks[name][0]["canvas"][1])))
                     for name in HOLDOUT}
    gates["the_control_is_one_rectangle_per_frame"] = bool(
        all(left < right and top < bottom for left, top, right, bottom in control_boxes.values()))

    held = {name: score_client(name, blocks[name], control_boxes[name]) for name in HOLDOUT}
    train = {name: score_client(name, blocks[name], None) for name in TRAIN}

    claims = {
        "the_queue_slots_are_recovered": {
            "claim": ("every held-out client's queue slots are recovered from the frame at IoU `0.90` on at least"
                      " `0.90` of them"),
            "verdict": "met" if all((entry["queue_accuracy"] or 0.0) >= BAR for entry in held.values()) else "refused",
            "per_client": {name: {"value": entry["queue_accuracy"], "bar": BAR, "slots": entry["queue_slots"],
                                  "found": entry["queue_hits"], "control": entry["control_accuracy"]}
                           for name, entry in held.items()}},
        "the_hold_slot_is_recovered": {
            "claim": "every held-out client's hold slot is recovered from the frame at IoU `0.90` on at least `0.90` of boards",
            "verdict": "met" if all(entry["hold_accuracy"] >= BAR for entry in held.values()) else "refused",
            "per_client": {name: {"value": entry["hold_accuracy"], "bar": BAR, "boards": entry["hold_slots"]}
                           for name, entry in held.items()}},
        "the_empty_hold_is_recovered": {
            "claim": "every held-out client's empty-hold slot is recovered at IoU `0.90` on at least `0.90` of them",
            "verdict": "met" if all((entry["empty_accuracy"] or 0.0) >= BAR for entry in held.values()) else "refused",
            "per_client": {name: {"value": entry["empty_accuracy"], "bar": BAR, "boards": entry["empty_boards"]}
                           for name, entry in held.items()}},
        "the_pieces_are_carried": {
            "claim": ("every held-out client's predicted slot carries the same content count as the granted slot on at"
                      " least `0.90` of its slots"),
            "verdict": "met" if all((entry["content_accuracy"] or 0.0) >= BAR for entry in held.values()) else "refused",
            "per_client": {name: {"value": entry["content_accuracy"], "bar": BAR, "slots": entry["content_slots"]}
                           for name, entry in held.items()}},
    }

    gate_failed = not all(gates.values())
    verdicts = [entry["verdict"] for entry in claims.values()]
    if gate_failed:
        determination = {"kind": "void", "detail": "an admission gate failed, so no figure is a result"}
    elif all(verdict == "met" for verdict in verdicts):
        determination = {"kind": "slots-found",
                         "detail": ("every claim met on every held-out client: the frame's own fills carry the slot"
                                    " boxes EXP-164 and EXP-165 were granted")}
    elif any(verdict == "met" for verdict in verdicts):
        determination = {"kind": "slots-partial",
                         "detail": "some claims met; the others are refused on at least one held-out client"}
    else:
        determination = {"kind": "slots-fails",
                         "detail": ("no claim met: the frame's fill structure does not carry the granted slot boxes on a"
                                    " held-out client, and the granted box stays an unmeasured grant")}

    report = {"experiment": "EXP-166", "git": git_state(),
              "question": ("does a frame carry the panel's slot rectangles when the detector is given no client,"
                           " layout, palette or canvas - only the saved pixels?"),
              "bar": CARD, "block": {"fit_seed": arguments.fit_seed, "decide_seed": arguments.decide_seed,
                                     "boards_per_client": arguments.boards, "empty_share": EMPTY_SHARE},
              "detector": dict(CARD["detector"], fitted=False),
              "control": {"normalised": list(control),
                          "accuracy": {name: held[name]["control_accuracy"] for name in HOLDOUT},
                          "mean_iou": {name: held[name]["control_mean_iou"] for name in HOLDOUT}},
              "gates": gates, "void": gate_failed, "deployable": False,
              "held_out": held, "training": train,
              "claims": claims, "determination": determination,
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    summary = {"gates": gates, "verdict": determination["kind"],
               "claims": {name: entry["verdict"] for name, entry in claims.items()},
               "queue": {name: entry["queue_accuracy"] for name, entry in held.items()},
               "hold": {name: entry["hold_accuracy"] for name, entry in held.items()},
               "empty": {name: entry["empty_accuracy"] for name, entry in held.items()},
               "content": {name: entry["content_accuracy"] for name, entry in held.items()},
               "mean_iou": {name: entry["mean_iou"] for name, entry in held.items()},
               "control": {name: entry["control_accuracy"] for name, entry in held.items()},
               "no_prediction": {name: entry["boards_without_a_prediction"] for name, entry in held.items()},
               "seconds": report["seconds"]}
    print(json.dumps(summary, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
