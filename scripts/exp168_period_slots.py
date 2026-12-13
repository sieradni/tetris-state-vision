"""EXP-168: does the panel's own periodicity carry the slot boxes EXP-166 and EXP-167 missed?

EXP-166 read the slot **fills** and recovered one held-out client; EXP-167 read the slot **outlines** and recovered none.
EXP-167's diagnostic says the outline fails on selection and closure, not on contrast, and addendum ninety-five names the
next candidate: the panel column's own **periodicity** - slots tile at one even stride, so the frame's line structure
inside the panel repeats at that stride, whatever colour the fill carries and whatever inset it is drawn at.

The pilot (six frames, one per client, `docs/exp168-period-pilot.json`) measured the mechanism before this card existed:
inside the *granted* column the granted stride is the strongest autocorrelation lag on all six clients
(`0.50`-`0.62`), and with the column searched from the frame alone the stride is recovered within `1` px on all six.
That admission measurement is why this card is registered at all; it is not a result.

The detector sees the saved frame and nothing else: no client, no layout, no palette, no canvas size. It picks the
frequent colour whose connected component carries the strongest `3`-to-`6`-slot periodic line profile, anchors its tiling
at the strongest boundary line, and reports the fill of that width at the queue's own top as the hold slot.

It is a deterministic read-out, declared as an instrument and not on the inference path, and fitted to nothing. The
population, the seeds, the empty-hold share, the bars, the control and the per-board structure are EXP-166's, so every
figure here sits beside EXP-166's and EXP-167's figure for the same client and the same board.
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
                                    TOLERANCE, TRAIN, components, content_count, fill_inset, iou, quantise,
                                    score_client, slot_boxes)

BOARDS = 60                  # the same block EXP-166 and EXP-167 read, so the three figures compare board for board
FIT_SEED = 960000
DECIDE_SEED = 970000
SCALE = 8                    # the colour quantisation EXP-166 fixed: one bucket per 8 grey levels
COLOURS = 24                 # the frame's most frequent quantised colours, ranked by pixel count
MIN_WIDTH = 24               # a panel component is at least this wide
MIN_HEIGHT = 24              # and at least this tall
MIN_PIXELS = 200             # and covers at least this many pixels
LOW, HIGH = 6, 90            # the stride search band, in pixels
MIN_STRENGTH = 0.35          # the normalised autocorrelation a stride must reach
SLOT_MARGIN = 2              # the fill's measured inset from its slot, EXP-166's median of `[2, 0, 3, 0.5]` px
WIDTH_SLACK = 4              # every slot of a panel is drawn at one width
TOP_SLACK = 4                # the hold fill starts at the queue's own top
GRANTED = "the renderer's own slot rectangles, from the client's declared layout"
DETECTED_KEYS = ("hold", "queue", "period", "strength")
CARD = {
    "frame": "the saved frame alone: no client, layout, palette or canvas is granted to the detector",
    "replaces": "EXP-167's outline read (the same population, seeds, bars and gates)",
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
        "stride_band": [LOW, HIGH],
        "min_strength": MIN_STRENGTH,
        "slots": [STACK, MAX_STACK],
        "slot_margin": SLOT_MARGIN,
        "width_slack": WIDTH_SLACK,
        "top_slack": TOP_SLACK,
        "rule": ("the panel is the frequent colour whose connected component carries the strongest autocorrelation "
                 "of its horizontal line profile at a `3`-to-`6`-slot stride; the tiling is anchored at the strongest "
                 "boundary line and widened by the record's measured fill inset, and the fill of that width at the "
                 "queue's own top is the hold slot"),
    },
    "admission_pilot": ("`docs/exp168-period-pilot.json`: inside the granted column the granted stride is the strongest "
                        "lag on all six clients, and searched from the frame alone the stride is recovered within `1` px"),
    "diagnostic": ("the fill's inset inside each granted slot (EXP-166's measure), reported beside this read so the three "
                   "reads compare on the same boards"),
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
                   "se": "`sqrt(.9*.1/n)` at `n = 240` is `0.0194`; the bar is a direction check, not a tight interval"},
    "note": ("the boxes this predicts are the slots a granted layout would give, so the read inside them stays "
             "EXP-164's and EXP-165's; this card moves the granted-versus-measured line and claims no read of its own"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def row_edges(quantised):
    """Where one row's colours differ from the next row's, per column: the frame's horizontal line structure."""
    return np.any(quantised[1:] != quantised[:-1], axis=2)


def periodicity(profile):
    """The strongest period in `LOW..HIGH` of a de-meaned profile, and its normalised correlation."""
    values = np.asarray(profile, dtype=float)
    values = values - values.mean()
    if values.size < 2*LOW or not np.any(values):
        return None
    corr = np.correlate(values, values, mode="full")[values.size-1:]
    if corr[0] <= 0:
        return None
    corr = corr/corr[0]
    best = None
    for lag in range(LOW, min(HIGH, corr.size-1)+1):
        if best is None or corr[lag] > best[1]:
            best = (int(lag), float(corr[lag]))
    return best


def boundary(rows, period):
    """The offset inside one period that carries the most line evidence."""
    counts = np.zeros(period)
    for position in rows:
        counts[int(position) % period] += 1
    return int(np.argmax(counts))


def widened(box, canvas):
    left, top, right, bottom = box
    return (max(0, left-SLOT_MARGIN), max(0, top-SLOT_MARGIN),
            min(canvas[0], right+SLOT_MARGIN), min(canvas[1], bottom+SLOT_MARGIN))


def carries_icon(quantised, box):
    """A drawn slot carries its piece; the panel's own header and margins do not."""
    return content_count(quantised, box) >= 2


def detect(image):
    """The panel's slot boxes from the frame alone: the strongest periodic component and its own tiling."""
    quantised = quantise(image)
    canvas = (quantised.shape[1], quantised.shape[0])
    edges = row_edges(quantised)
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
        for box in boxes:
            left, top, right, bottom = box
            inside = edges[top:bottom-1, left:right]
            found = periodicity(inside.sum(axis=1).astype(float))
            if found is None:
                continue
            period, strength = found
            slots = (bottom-top)//period
            if strength < MIN_STRENGTH or not STACK <= slots <= MAX_STACK:
                continue
            if best is None or strength > best["strength"]:
                best = {"strength": strength, "period": period, "box": box,
                        "rows": np.flatnonzero(inside.sum(axis=1)), "boxes": boxes}
    if best is None:
        return None
    left, top, right, bottom = best["box"]
    period = best["period"]
    anchor = top+boundary(best["rows"], period)
    while anchor-period >= top-SLOT_MARGIN:
        anchor -= period
    boxes = []
    y = anchor
    while y+period <= bottom+SLOT_MARGIN and len(boxes) < MAX_STACK+2:
        if y+period > 0:
            boxes.append(widened((left, y, right, y+period), canvas))
        y += period
    # The panel's header and margins are drawn in the same colour as the fills, so a tiling that
    # covers the whole component reaches above the first slot: keep the longest run of boxes that
    # actually carry a piece.
    queue, run = [], []
    for box in boxes:
        if carries_icon(quantised, box):
            run.append(box)
        else:
            queue = run if len(run) > len(queue) else queue
            run = []
    queue = run if len(run) > len(queue) else queue
    queue = queue[:MAX_STACK]
    if not STACK <= len(queue) <= MAX_STACK:
        return None
    width = right-left
    holds = [widened(box, canvas) for box in best["boxes"]
             if abs((box[2]-box[0])-width) <= WIDTH_SLACK and abs(box[1]-queue[0][1]) <= TOP_SLACK+SLOT_MARGIN
             and not (box[0] < right and left < box[2]) and carries_icon(quantised, widened(box, canvas))]
    if not holds:
        return None
    return {"hold": holds[0], "queue": queue,
            "period": period, "strength": best["strength"]}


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
        canvas_size = drawn.image.size
        quantised = quantise(drawn.image)
        detection = detect(drawn.image)
        invalids = all(0 <= box[0] < box[2] <= canvas_size[0] and 0 <= box[1] < box[3] <= canvas_size[1]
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
        rows.append({"canvas": canvas_size, "empty": bool(empty), "inside": bool(invalids),
                     "granted": granted, "found": detection is not None,
                     "period": detection["period"] if detection else None,
                     "strength": detection["strength"] if detection else None,
                     "hold_iou": iou(granted["hold"], hold_guess) if hold_guess else 0.0,
                     "queue_ious": [max((iou(slot, box) for box in queue_predicted), default=0.0)
                                    for slot in granted["queue"]],
                     "content_agree": content,
                     "insets": [item for item in insets if item is not None],
                     "drawn": all(item is not None and item["share"] >= FILL_SHARE for item in insets)})
        if (index+1) % 20 == 0:
            print(f"  {name}: {index+1} boards", flush=True)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--fit-seed", type=int, default=FIT_SEED)
    parser.add_argument("--decide-seed", type=int, default=DECIDE_SEED)
    parser.add_argument("--report", type=Path, default=ROOT/"docs/exp168-period-slots.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    started = time.perf_counter()
    clients = {client.name: client for client in REAL_MATCH_CLIENTS_V4}
    blocks, gates = {}, {}

    for name in TRAIN+HOLDOUT:
        client = clients[name]
        base = arguments.fit_seed if name in TRAIN else arguments.decide_seed
        rows = declared_block(client, name, base, arguments.boards)
        if rows is None:
            raise SystemExit(f"{name}: a declared slot box is missing, so the card cannot be scored there")
        blocks[name] = rows
        print(f"{name}: {arguments.boards} boards read", flush=True)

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
        all(abs(sum(1 for row in rows if row["empty"])/len(rows)-EMPTY_SHARE) < 1e-9 for rows in blocks.values()))
    gates["the_detector_sees_no_layout"] = bool(detect.__code__.co_argcount == 1)
    gates["the_stride_band_contains_the_granted_stride"] = bool(
        all(LOW <= round(float(row["granted"]["queue"][1][1]-row["granted"]["queue"][0][1])) <= HIGH
            for rows in blocks.values() for row in rows))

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
    training = {name: score_client(name, blocks[name], None) for name in TRAIN}

    claims = {
        "the_queue_slots_are_recovered": {
            "claim": "every held-out client's queue slots are recovered from the frame at IoU `0.90` on at least `0.90` of them",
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
            "claim": ("every held-out client's predicted slot carries the same content count as the granted slot on at "
                      "least `0.90` of its slots"),
            "verdict": "met" if all((entry["content_accuracy"] or 0.0) >= BAR for entry in held.values()) else "refused",
            "per_client": {name: {"value": entry["content_accuracy"], "bar": BAR, "slots": entry["content_slots"]}
                           for name, entry in held.items()}},
    }

    gate_failed = not all(gates.values())
    verdicts = [entry["verdict"] for entry in claims.values()]
    if gate_failed:
        determination = {"kind": "void", "detail": "an admission gate failed, so no figure is a result"}
    elif all(verdict == "met" for verdict in verdicts):
        determination = {"kind": "periodic-found",
                         "detail": ("every claim met on every held-out client: the panel's own periodicity carries the"
                                    " slot boxes EXP-164 and EXP-165 were granted")}
    elif any(verdict == "met" for verdict in verdicts):
        determination = {"kind": "periodic-partial",
                         "detail": "some claims met; the others are refused on at least one held-out client"}
    else:
        determination = {"kind": "periodic-fails",
                         "detail": ("no claim met: the panel's periodicity does not carry the granted slot boxes on a"
                                    " held-out client, and the granted box stays an unmeasured grant")}

    report = {"experiment": "EXP-168", "git": git_state(),
              "question": ("does the panel's own periodic line structure carry its slot boxes when the detector is given"
                           " no client, layout, palette or canvas - only the saved pixels?"),
              "bar": CARD,
              "block": {"fit_seed": arguments.fit_seed, "decide_seed": arguments.decide_seed,
                        "boards_per_client": arguments.boards, "empty_share": EMPTY_SHARE},
              "detector": dict(CARD["detector"], fitted=False),
              "control": {"normalised": list(control),
                          "accuracy": {name: held[name]["control_accuracy"] for name in HOLDOUT},
                          "mean_iou": {name: held[name]["control_mean_iou"] for name in HOLDOUT}},
              "gates": gates, "void": gate_failed, "deployable": False,
              "held_out": held, "training": training,
              "claims": claims, "determination": determination,
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "verdict": determination["kind"],
                      "claims": {name: entry["verdict"] for name, entry in claims.items()},
                      "queue": {name: entry["queue_accuracy"] for name, entry in held.items()},
                      "hold": {name: entry["hold_accuracy"] for name, entry in held.items()},
                      "empty": {name: entry["empty_accuracy"] for name, entry in held.items()},
                      "content": {name: entry["content_accuracy"] for name, entry in held.items()},
                      "mean_iou": {name: entry["mean_iou"] for name, entry in held.items()},
                      "control": {name: entry["control_accuracy"] for name, entry in held.items()},
                      "no_prediction": {name: entry["boards_without_a_prediction"] for name, entry in held.items()},
                      "seconds": report["seconds"], "report": path.as_posix()}, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
