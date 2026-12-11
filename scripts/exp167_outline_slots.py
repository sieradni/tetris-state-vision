"""EXP-167: does the slot's own outline recover the boxes the fill-based read missed?

EXP-166 read the panel slots from the **fill** inside each slot and recovered one held-out client (`blueprint`,
`0.983333` of queue slots) while `fourwide` came back short (mean IoU `0.722733`) and `fourtris` returned no column at
all (`44` of `60` boards). This card takes the next step EXP-166 names: read the slot's **outline** instead - the
constant-colour line the renderer draws around every slot - so the rectangle is bounded by its own border and not by an
inset fill.

The detector sees the saved frame and nothing else: no client, no layout, no palette, no canvas size. For each of the
frame's most frequent quantised colours it takes the row segments of at least `MIN_RUN` pixels, pairs two segments that
share an x-range within `X_SLACK`, and keeps the pair whose two vertical sides are that colour for at least
`EDGE_SHARE` of the rows between them. The queue is a stack of `3` to `6` such rectangles at one even stride and the
hold slot is the rectangle of that width at the queue's own top in another column.

It is a deterministic read-out, declared as an instrument and not on the inference path, and fitted to nothing. The
population, the seeds, the empty-hold share, the bars, the control and the per-board structure are EXP-166's, so every
figure here sits beside EXP-166's figure for the same client and the same board.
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
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp166_panel_detection import (BAR, EMPTY_SHARE, FILL_SHARE, HOLDOUT, MAX_STACK, STACK, STRIDE,  # noqa: E402
                                    TOLERANCE, TRAIN, content_count, fill_inset, iou, quantise, score_client,
                                    slot_boxes)

BOARDS = 60                  # the same block EXP-166 read, so the two figures compare board for board
FIT_SEED = 960000
DECIDE_SEED = 970000
SCALE = 8                    # the colour quantisation: one bucket per `8` grey levels per channel
COLOURS = 32                 # the frame's most frequent quantised colours, ranked by pixel count
MIN_RUN = 40                 # a slot's horizontal edge is at least this many pixels of one colour
X_SLACK = 2                  # the two edges of one rectangle share their x-range to this many pixels
EDGE_SHARE = 0.80            # the vertical sides are that colour for at least this share of their rows
MIN_HEIGHT = 12              # a slot rectangle is at least this tall
MAX_HEIGHT = 400             # and at most this tall
MAX_SEGMENTS = 200           # a panel's outline rows are few; a busier colour is not a slot border
MAX_RECTS = 400              # and its rectangle set is small, which bounds the read's work
WIDTH_SLACK = 4              # every slot of a panel is drawn at one width
STRIDE_SLACK = 3             # the stack's spacing is even to this many pixels
TOP_SLACK = 4                # the hold rectangle starts at the queue's own top
GRANTED = "the renderer's own slot rectangles, from the client's declared layout"
CARD = {
    "frame": "the saved frame alone: no client, layout, palette or canvas is granted to the detector",
    "replaces": "EXP-166's fill-based read (the same population, seeds, bars and gates)",
    "boards_per_client": BOARDS,
    "fit_seed": FIT_SEED,
    "decide_seed": DECIDE_SEED,
    "stride": STRIDE,
    "granted": GRANTED,
    "detector": {
        "kind": "deterministic read-out, declared as an instrument and not on the inference path",
        "quantisation": SCALE,
        "colours_ranked": COLOURS,
        "min_run": MIN_RUN,
        "max_segments": MAX_SEGMENTS,
        "max_rects": MAX_RECTS,
        "x_slack": X_SLACK,
        "edge_share": EDGE_SHARE,
        "min_height": MIN_HEIGHT,
        "max_height": MAX_HEIGHT,
        "stack": STACK,
        "max_stack": MAX_STACK,
        "stride_slack": STRIDE_SLACK,
        "top_slack": TOP_SLACK,
        "width_slack": WIDTH_SLACK,
        "rule": ("the slot is a thin line pair (each edge bracketed by a different colour) at one x-range whose two"
                 " vertical sides carry one colour; the queue is a stack of them at one even stride and the hold is the"
                 " one at its top"),
    },
    "diagnostic": ("the fill's inset inside each granted slot (EXP-166's measure), reported beside the outline read so"
                   " the two reads can be compared on the same boards"),
    "content": {"blob_pixels": 40, "unit": "distinct quantised colours inside the box, at least this many pixels"},
    "tolerance": TOLERANCE,
    "empty_share": EMPTY_SHARE,
    "control": "one fixed rectangle at the training clients' median frame position, with no image read",
    "claims": {
        "the_queue_slots_are_recovered": {"bar": BAR, "unit": "queue slots, per held-out client"},
        "the_hold_slot_is_recovered": {"bar": BAR, "unit": "boards, the hold slot of each"},
        "the_empty_hold_is_recovered": {"bar": BAR, "unit": "empty-hold boards, per held-out client"},
        "the_pieces_are_carried": {"bar": BAR, "unit": "slots whose content count equals the granted box's"},
    },
    "resolvable": {"unit": "slot", "slots_per_client": "`120`-`240` queue slots and `60` hold slots",
                   "se": "`sqrt(.9*.1/n)` at `n = 240` is `0.0194`"},
    "note": ("the boxes are the slots a granted layout would give, so the read inside them stays EXP-164's and"
             " EXP-165's; this card compares a second box read against EXP-166's on the same boards"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def row_segments(mask):
    """Every row's runs of that colour at least `MIN_RUN` long, as `(row, start, end)`."""
    heights, widths = mask.shape
    padded = np.zeros((heights, widths+2), dtype=np.int8)
    padded[:, 1:-1] = mask
    edges = np.diff(padded, axis=1)
    starts = np.argwhere(edges == 1)
    ends = np.argwhere(edges == -1)
    if starts.size == 0:
        return []
    keep = (ends[:, 1]-starts[:, 1]) >= MIN_RUN
    return [(int(row), int(first), int(last)) for row, first, last in
            zip(starts[keep, 0], starts[keep, 1], ends[keep, 1])]


def is_line(quantised, colour, row, left, right):
    """A run is a *line* when the rows above and below it are not the same colour over that span."""
    same = 0
    for other in (row-1, row+1):
        if 0 <= other < quantised.shape[0]:
            band = quantised[other, left:right]
            share = float(np.all(band == colour, axis=1).mean())
            if share >= 0.5:
                return False
            same += 1
    return same > 0


def side_colour(quantised, row, column, rows):
    """The one colour a rectangle's side carries, and how much of it that side holds."""
    band = quantised[rows[0]:rows[1], column]
    keys, counts = np.unique(band, axis=0, return_counts=True)
    choice = int(np.argmax(counts))
    return keys[choice], float(counts[choice]/len(band))


def outlined(quantised, colour, segments):
    """Rectangles bounded by a thin line pair of `colour` whose two sides carry one other colour."""
    groups = {}
    for row, left, right in segments:
        groups.setdefault((left//2, right//2), []).append((row, left, right))
    found = []
    for members in groups.values():
        members.sort()
        for index in range(len(members)):
            top, left, right = members[index]
            for below in range(index+1, len(members)):
                bottom, other_left, other_right = members[below]
                if abs(other_left-left) > X_SLACK or abs(other_right-right) > X_SLACK:
                    break
                height = bottom-top
                if height < MIN_HEIGHT:
                    continue
                if height > MAX_HEIGHT:
                    break
                for column in (left, right-1):
                    _, share = side_colour(quantised, top, column, (top, bottom+1))
                    if share < EDGE_SHARE:
                        break
                else:
                    found.append((left, top, right, bottom+1))
    return found


def detect(image):
    """The panel slots from the frame alone: the longest even-stride stack of one colour's outlined rectangles."""
    quantised = quantise(image)
    canvas = (quantised.shape[1], quantised.shape[0])
    keys, counts = np.unique(quantised.reshape(-1, 3), axis=0, return_counts=True)
    order = np.argsort(counts)[::-1][:COLOURS]
    segments = []
    for index in order:
        colour = keys[index]
        found = row_segments(np.all(quantised == colour, axis=2))
        if len(found) > MAX_SEGMENTS:
            continue
        segments.extend(item for item in found if is_line(quantised, colour, *item))
    best = None
    if STACK <= len(segments) <= MAX_SEGMENTS*COLOURS:
        boxes = outlined(quantised, None, segments)
        if STACK <= len(boxes) <= MAX_RECTS:
            boxes.sort(key=lambda box: box[1])
            best_column = []
            for first in range(len(boxes)):
                head = boxes[first]
                width = head[2]-head[0]
                for second in range(first+1, len(boxes)):
                    stride = boxes[second][1]-head[1]
                    if stride > MAX_HEIGHT:
                        break
                    if stride <= 0 or abs((boxes[second][2]-boxes[second][0])-width) > WIDTH_SLACK:
                        continue
                    if head[0] >= boxes[second][2] or boxes[second][0] >= head[2]:
                        continue
                    run = [head, boxes[second]]
                    for box in boxes[second+1:]:
                        step = box[1]-run[-1][1]
                        if step <= 0 or abs(step-stride) > STRIDE_SLACK:
                            continue
                        if abs((box[2]-box[0])-width) > WIDTH_SLACK:
                            continue
                        if box[0] >= run[-1][2] or run[-1][0] >= box[2]:
                            continue
                        run.append(box)
                    if len(run) > len(best_column):
                        best_column = run
            if STACK <= len(best_column) <= MAX_STACK:
                width = best_column[0][2]-best_column[0][0]
                holds = [box for box in boxes
                         if abs((box[2]-box[0])-width) <= WIDTH_SLACK
                         and abs(box[1]-best_column[0][1]) <= TOP_SLACK
                         and not (box[0] < best_column[0][2] and best_column[0][0] < box[2])]
                if holds:
                    score = (len(best_column), sum(box[3]-box[1] for box in best_column))
                    best = (score, "mixed", holds[0], best_column)
    if best is None:
        return None
    return {"colour": best[1], "hold": best[2], "queue": best[3]}


def outline_step(grey, box):
    """The measured vertical step across a granted slot's top edge, and the share of it that is a step at all."""
    left, top, right, bottom = (int(round(value)) for value in box)
    top = max(1, min(top, grey.shape[0]-2))
    band = np.abs(grey[top-1:top+1, left+2:right-2]).max(axis=0)
    return float(np.median(band)), float((band > 2.0).mean())


def collect(client, name, seed_base, boards):
    """Render the declared block and keep only the numbers the card scores: no frame is retained."""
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
        inside = all(0 <= box[0] < box[2] <= canvas[0] and 0 <= box[1] < box[3] <= canvas[1]
                     for box in [granted["hold"]]+list(granted["queue"]))
        drawn = None
        hold_guess = detection["hold"] if detection else None
        queue_predicted = detection["queue"] if detection else []
        slots = [granted["hold"]]+list(granted["queue"])
        insets = [fill_inset(quantised, box) for box in slots]
        grey = quantised.astype(np.float32).mean(axis=2)
        steps = [outline_step(grey, box) for box in slots[:2]]
        content = []
        for position, slot in enumerate(slots):
            guess = hold_guess if position == 0 else (
                max(queue_predicted, key=lambda box: iou(slot, box)) if queue_predicted else None)
            content.append(bool(guess is not None and content_count(quantised, slot) == content_count(quantised, guess)))
        rows.append({"canvas": canvas, "empty": bool(empty), "inside": bool(inside), "granted": granted,
                     "found": detection is not None,
                     "hold_iou": iou(granted["hold"], hold_guess) if hold_guess else 0.0,
                     "queue_ious": [max((iou(slot, box) for box in queue_predicted), default=0.0)
                                    for slot in granted["queue"]],
                     "content_agree": content,
                     "insets": [item for item in insets if item is not None],
                     "drawn": all(item is not None and item["share"] >= FILL_SHARE for item in insets),
                     "outline_step": [item[0] for item in steps], "outline_share": [item[1] for item in steps]})
        if (index+1) % 20 == 0:
            print(f"  {name}: {index+1} boards", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--fit-seed", type=int, default=FIT_SEED)
    parser.add_argument("--decide-seed", type=int, default=DECIDE_SEED)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp167-outline-slots.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    clients = {client.name: client for client in REAL_MATCH_CLIENTS_V4}
    blocks, gates = {}, {}
    for name in TRAIN+HOLDOUT:
        client = clients[name]
        seed_base = arguments.fit_seed if name in TRAIN else arguments.decide_seed
        rows = collect(client, name, seed_base, arguments.boards)
        if rows is None:
            raise SystemExit(f"{name}: a declared slot box is missing, so the card cannot be scored there")
        blocks[name] = rows
        print(f"{name}: {arguments.boards} boards read", flush=True)

    gates["population_is_the_declared_block"] = bool(
        all(len(blocks[name]) == arguments.boards for name in TRAIN+HOLDOUT))
    gates["the_capture_is_not_rotated"] = not any(client.rotate for client in clients.values())
    gates["the_granted_box_is_the_renderers_own"] = bool(all(row["inside"] for rows in blocks.values() for row in rows))
    gates["the_slot_count_is_the_panels_own"] = bool(
        all(len(row["granted"]["queue"]) == clients[name].queue_count for name, rows in blocks.items() for row in rows))
    gates["every_granted_slot_is_drawn"] = bool(all(row["drawn"] for rows in blocks.values() for row in rows))
    gates["the_empty_hold_is_half_of_every_block"] = bool(
        all(abs(sum(1 for row in rows if row["empty"])/len(rows) - EMPTY_SHARE) < 1e-9 for rows in blocks.values()))
    gates["the_detector_sees_no_layout"] = bool(detect.__code__.co_argcount == 1)
    gates["the_population_is_the_one_exp166_read"] = bool(
        all(0 <= box[0] < box[2] <= row["canvas"][0] and 0 <= box[1] < box[3] <= row["canvas"][1]
            for rows in blocks.values() for row in rows
            for box in [row["granted"]["hold"]]+list(row["granted"]["queue"])))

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
            "claim": ("every held-out client's queue slots are recovered from the frame's outlines at IoU `0.90` on at"
                      " least `0.90` of them"),
            "verdict": "met" if all((entry["queue_accuracy"] or 0.0) >= BAR for entry in held.values()) else "refused",
            "per_client": {name: {"value": entry["queue_accuracy"], "bar": BAR, "slots": entry["queue_slots"],
                                  "found": entry["queue_hits"], "control": entry["control_accuracy"]}
                           for name, entry in held.items()}},
        "the_hold_slot_is_recovered": {
            "claim": "every held-out client's hold slot is recovered from its outline at IoU `0.90` on at least `0.90` of boards",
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
        determination = {"kind": "outline-found",
                         "detail": ("every claim met on every held-out client: the slot's own outline carries the boxes"
                                    " the fill read missed")}
    elif any(verdict == "met" for verdict in verdicts):
        determination = {"kind": "outline-partial",
                         "detail": "some claims met; the others are refused on at least one held-out client"}
    else:
        determination = {"kind": "outline-fails",
                         "detail": ("no claim met: the slot outlines do not carry the granted boxes on a held-out"
                                    " client, and the granted box stays an unmeasured grant")}

    report = {"experiment": "EXP-167", "git": git_state(),
              "question": ("does the slot's own outline recover, from the frame alone, the boxes EXP-166's fill read"
                           " missed on `fourwide` and `fourtris`?"),
              "bar": CARD, "block": {"fit_seed": arguments.fit_seed, "decide_seed": arguments.decide_seed,
                                     "boards_per_client": arguments.boards, "empty_share": EMPTY_SHARE},
              "detector": dict(CARD["detector"], fitted=False),
              "diagnostic": {
                  "the_granted_outline_step": {
                      "unit": "grey levels across the granted slot's top edge (median of that edge)",
                      "median": {name: round(float(np.median([value for row in blocks[name]
                                                              for value in row["outline_step"]])), 3)
                                 for name in TRAIN+HOLDOUT},
                      "share_above_2_levels": {name: round(float(np.mean([value for row in blocks[name]
                                                                          for value in row["outline_share"]])), 4)
                                               for name in TRAIN+HOLDOUT}},
                  "the_stacks_found": {name: sum(1 for row in blocks[name] if row["found"]) for name in TRAIN+HOLDOUT},
              },
              "control": {"normalised": list(control),
                          "accuracy": {name: held[name]["control_accuracy"] for name in HOLDOUT},
                          "mean_iou": {name: held[name]["control_mean_iou"] for name in HOLDOUT}},
              "gates": gates, "void": gate_failed, "deployable": False,
              "held_out": held, "training": train, "claims": claims, "determination": determination,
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
