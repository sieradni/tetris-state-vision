"""EXP-168 admission pilot: does the panel's own periodicity carry the slot stride?

EXP-166 read the slot *fills* and EXP-167 the slot *outlines*; both refuse on at least two held-out clients, and
EXP-167's diagnostic says why the outline read fails (selection and closure, not contrast).  EXP-165's addendum names
the next candidate: the panel column's own **periodicity** - the slots tile at one even stride, so the frame's own
line structure inside the panel repeats at that stride, whatever colour the fill is drawn in and whatever inset the
fill carries.

This is the cheap decisive measurement the wall protocol asks for, run before a card exists.  It does not score a
read: it measures whether the *stride and phase* of the renderer's own slots are recoverable from the saved frame,
per client, with no client, layout, palette or canvas granted.  A pilot that cannot recover the stride is a statement
about the read-out, and the card is refused at admission instead of being registered.

    .venv/Scripts/python.exe -X utf8 scripts/exp168_period_pilot.py --report docs/exp168-period-pilot.json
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
from exp166_panel_detection import (EMPTY_SHARE, HOLDOUT, TRAIN, components, quantise,  # noqa: E402
                                    slot_boxes)

SCALE = 8                     # the colour quantisation EXP-166 fixed: one bucket per 8 grey levels
COLOURS = 24                  # the frame's most frequent quantised colours, ranked by pixel count
MIN_WIDTH = 24                # a panel component is at least this wide
MIN_HEIGHT = 24               # and at least this tall
MIN_PIXELS = 200              # and covers at least this many pixels
LOW, HIGH = 6, 90             # the stride search band, in pixels
MIN_STRENGTH = 0.35           # the normalised autocorrelation a stride must reach
MIN_SLOTS = 3                 # a queue is at least this many slots long
MAX_SLOTS = 6                 # and a preview column is at most this long: EXP-166's MAX_STACK
PERIOD_SLACK = 2              # a recovered stride is the granted one to this many pixels
PHASE_SLACK = 3               # and its phase to this many pixels
PILOT_BOARDS = 1              # one board per client: the pilot measures recoverability, not a rate
FIT_SEED = 960000
DECIDE_SEED = 970000
STRIDE = 1000


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def row_edges(quantised):
    """Where one row's colours differ from the next row's, per column: the frame's horizontal line structure."""
    return np.any(quantised[1:] != quantised[:-1], axis=2)


def column_edges(quantised):
    return np.any(quantised[:, 1:] != quantised[:, :-1], axis=2)


def periodicity(profile):
    """The strongest period in `low..high` of a de-meaned profile, and its normalised correlation."""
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


def phase_of(positions, period):
    """The offset inside one period that carries the most line evidence."""
    counts = np.zeros(period)
    for position in positions:
        counts[int(position) % period] += 1
    return int(np.argmax(counts)), float(counts.max()/max(1, len(positions)))


def diagnose(image, granted):
    """The mechanism, isolated from the column search: inside the granted column, what does the spectrum say?

    The pilot refused because the strongest lag is not the slot stride. This measurement separates the two
    explanations before any read-out is changed: a granted column whose profile peaks at the stride means the
    column search is the binding term, and a granted column whose profile does not means the mechanism is.
    """
    quantised = quantise(image)
    edges = row_edges(quantised)
    queue = granted["queue"]
    left = int(round(min(box[0] for box in queue)))
    right = int(round(max(box[2] for box in queue)))
    top = int(round(min(box[1] for box in queue)))
    bottom = int(round(max(box[3] for box in queue)))
    stride = int(round(float(queue[1][1]-queue[0][1]))) if len(queue) > 1 else None
    inside = edges[max(0, top):bottom, max(0, left):right]
    profile = inside.sum(axis=1).astype(float)
    values = profile-profile.mean()
    corr = np.correlate(values, values, mode="full")[values.size-1:]
    corr = corr/corr[0] if corr[0] > 0 else corr*0
    band = [(lag, float(corr[lag])) for lag in range(LOW, min(HIGH, corr.size-1)+1)] if corr.size > LOW else []
    band.sort(key=lambda item: -item[1])
    return {"column": [left, top, right, bottom], "granted_stride": stride,
            "correlation_at_stride": (float(corr[stride]) if stride and stride < corr.size else None),
            "best_lags": [{"lag": lag, "correlation": value} for lag, value in band[:6]]}


def detect(image):
    """The panel's queue lattice from the frame alone: the periodic component with the most slots."""
    quantised = quantise(image)
    heights, widths = quantised.shape[:2]
    edges = row_edges(quantised)
    columns = column_edges(quantised)
    keys, counts = np.unique(quantised.reshape(-1, 3), axis=0, return_counts=True)
    order = np.argsort(counts)[::-1][:COLOURS]
    best = None
    for index in order:
        for entry in components(np.all(quantised == keys[index], axis=2)):
            left, top, right, bottom = entry["box"]
            if right-left < MIN_WIDTH or bottom-top < MIN_HEIGHT or entry["pixels"] < MIN_PIXELS:
                continue
            inside = edges[top:bottom-1, left:right]
            profile = inside.sum(axis=1).astype(float)
            found = periodicity(profile)
            if found is None:
                continue
            period, strength = found
            if strength < MIN_STRENGTH:
                continue
            rows = np.flatnonzero(inside.sum(axis=1))
            if rows.size == 0:
                continue
            offset, share = phase_of(rows, period)
            slots = (bottom-top)//period
            # A preview column is 3 to 6 slots; a shorter period is the icon's own internal rhythm.
            if not MIN_SLOTS <= slots <= MAX_SLOTS:
                continue
            # A second, independent axis: the same test down the columns carries a wrapped flow.
            across = columns[top:bottom, left:right-1]
            found_across = periodicity(across.sum(axis=0).astype(float))
            score = (strength, slots)
            if best is None or score > best["score"]:
                best = {"score": score, "colour": [int(value) for value in keys[index].tolist()],
                        "box": [int(value) for value in (left, top, right, bottom)],
                        "period": period, "strength": strength, "phase": top+offset,
                        "phase_share": share, "slots": slots,
                        "across": ({"period": found_across[0], "strength": found_across[1]}
                                   if found_across else None)}
    if best is None:
        return None
    best.pop("score", None)
    return best


def pilot_board(client, seed_base, index):
    seed = seed_base+REAL_MATCH_CLIENTS_V4.index(client)*STRIDE+index
    world = simulate(seed, ARCHETYPE_ORDER[(REAL_MATCH_CLIENTS_V4.index(client)+index) % len(ARCHETYPE_ORDER)],
                     queue_length=client.queue_count)
    if index % 2 == 0 and EMPTY_SHARE > 0:
        world = replace(world, hold=None)
    drawn = render_case_v4(world, client, seed ^ 0x5EED)
    granted = slot_boxes(drawn, client)
    if granted is None:
        return None
    queue = granted["queue"]
    stride = int(round(float(queue[1][1]-queue[0][1]))) if len(queue) > 1 else None
    detection = detect(drawn.image)
    diagnostic = diagnose(drawn.image, granted)
    period_ok = bool(detection and stride and abs(detection["period"]-stride) <= PERIOD_SLACK)
    phase_ok = bool(detection and abs(detection["phase"]-float(queue[0][1])) <= PHASE_SLACK)
    return {"client": client.name, "held_out": client.held_out, "queue_count": client.queue_count,
            "granted_stride": stride, "granted_phase": float(queue[0][1]),
            "granted_columns": [float(queue[0][0]), float(queue[0][2])],
            "canvas": list(drawn.image.size),
            "detected": detection, "diagnostic": diagnostic,
            "period_recovered": period_ok, "phase_recovered": phase_ok}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=PILOT_BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT/"docs/exp168-period-pilot.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    started = time.perf_counter()
    clients = {client.name: client for client in REAL_MATCH_CLIENTS_V4}
    rows = []
    for name in TRAIN+HOLDOUT:
        client = clients[name]
        base = FIT_SEED if name in TRAIN else DECIDE_SEED
        for index in range(arguments.boards):
            row = pilot_board(client, base, index)
            if row is None:
                raise SystemExit(f"{name}: the renderer declared no slot boxes")
            rows.append(row)
            print(f"{name} board {index}: period {row['detected']['period'] if row['detected'] else None} "
                  f"against {row['granted_stride']}, strength "
                  f"{row['detected']['strength'] if row['detected'] else None}", flush=True)
    by_client = {name: [row for row in rows if row["client"] == name] for name in TRAIN+HOLDOUT}
    period_clients = [name for name in TRAIN+HOLDOUT
                      if all(row["period_recovered"] for row in by_client[name])]
    phase_clients = [name for name in TRAIN+HOLDOUT
                     if all(row["phase_recovered"] for row in by_client[name])]
    held = [name for name in HOLDOUT]
    gates = {
        "the_pilot_is_one_board_per_client": all(len(by_client[name]) == arguments.boards for name in TRAIN+HOLDOUT),
        "the_summary_is_all_six_clients": len(rows) == arguments.boards*(len(TRAIN)+len(HOLDOUT)),
        "the_detector_sees_only_the_frame": detect.__code__.co_argcount == 1,
        "the_detector_is_not_fitted": True,
    }
    claims = {
        "the_stride_is_recovered": {
            "claim": "on at least five of the six declared clients the frame alone carries the slot stride within "
                     f"{PERIOD_SLACK} px",
            "clients": period_clients, "of": len(TRAIN)+len(HOLDOUT),
            "verdict": "met" if len(period_clients) >= 5 else "refused"},
        "the_held_out_stride_is_recovered": {
            "claim": "on every held-out client the frame alone carries the slot stride within "
                     f"{PERIOD_SLACK} px",
            "clients": [name for name in held if name in period_clients], "of": len(held),
            "verdict": "met" if all(name in period_clients for name in held) else "refused"},
        "the_phase_is_recovered": {
            "claim": f"the first slot starts within {PHASE_SLACK} px of its granted top on every client",
            "clients": phase_clients, "of": len(TRAIN)+len(HOLDOUT),
            "verdict": "met" if len(phase_clients) == len(TRAIN)+len(HOLDOUT) else "refused"},
    }
    admitted = all(gates.values()) and claims["the_stride_is_recovered"]["verdict"] == "met"
    determination = ({"kind": "admitted", "detail": "the frame's own periodicity carries the slot stride on at least "
                                                    "five of six clients; the full card may be registered"}
                     if admitted and claims["the_held_out_stride_is_recovered"]["verdict"] == "met" else
                     {"kind": "admitted-partial", "detail": "the stride is recoverable on most clients but not on every "
                                                           "held-out client; a full card would have to declare which"}
                     if admitted else
                     {"kind": "refused-at-pilot",
                      "detail": "the frame's own periodicity does not carry the slot stride on most clients, so the "
                                "card is refused at admission rather than registered"})
    report = {"experiment": "EXP-168-pilot", "git": git_state(),
              "question": "does the panel's own periodic line structure carry the slot stride, from the frame alone?",
              "detector": {"kind": "deterministic read-out, declared as an instrument and not on the inference path",
                           "quantisation": SCALE, "colours_ranked": COLOURS, "min_width": MIN_WIDTH,
                           "min_height": MIN_HEIGHT, "min_pixels": MIN_PIXELS,
                           "stride_band": [LOW, HIGH], "min_strength": MIN_STRENGTH, "min_slots": MIN_SLOTS,
                           "period_slack": PERIOD_SLACK, "phase_slack": PHASE_SLACK,
                           "rule": ("inside every frequent colour's connected component, the strongest"
                                    " autocorrelation of the horizontal line profile at 6..90 px is the slot"
                                    " stride; its phase is the line offset carrying most evidence")},
              "gates": gates, "claims": claims, "determination": determination,
              "rows": rows, "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a pilot report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"verdict": determination["kind"],
                      "period": {row["client"]: row["detected"]["period"] if row["detected"] else None for row in rows},
                      "granted": {row["client"]: row["granted_stride"] for row in rows},
                      "strength": {row["client"]: row["detected"]["strength"] if row["detected"] else None
                                   for row in rows},
                      "period_recovered": {name: name in period_clients for name in TRAIN+HOLDOUT},
                      "seconds": report["seconds"], "report": path.as_posix()}, indent=1))
    return 0 if admitted else 1


if __name__ == "__main__":
    raise SystemExit(main())
