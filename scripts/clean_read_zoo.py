"""Unseen-client instrument: score the clean read on undistorted renders of every declared client.

The real fixtures cover a handful of games, and the clean read's rules were written while looking
at them.  This instrument draws the generator's clients the way a screenshot would show them - no
rotation, perspective, blur, noise, resampling or screen effect - and scores board, queue, hold,
active piece and ghost against the simulated state.  It says whether a rule fits only the games it
was written on.  It is a synthetic diagnostic: it is not real-screenshot accuracy.

Clients are split by family.  `training` clients may be looked at while rules are developed;
`development` and `audit` clients are only scored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import m2_stream_v4 as stream
from tetris_vision import render_v4
from tetris_vision.clients_v4 import split_clients_v4

FIELDS = ("board", "queue", "hold", "active", "ghost")
SEED = 20261223
CELL = 36  # real desktop captures in the fixtures have cells of about 30 to 50 pixels


def clients(split):
    return {client.name: client for client in split_clients_v4(split, space="v4b")}


def undistorted(client):
    """The client's own look, enlarged where it can be, with every capture and screen effect removed.

    A layout that grows with its cells is drawn at a desktop cell size.  A layout with a fixed
    canvas keeps its own cell size, because larger cells would push its floor off the picture.

    The picture keeps the size it is drawn at.  A client may declare at most 1,024 pixels, which
    bounds training captures; a wide layout is larger, and shrinking it would blur a clean frame.
    """
    plain = replace(client, rotate=0.0, perspective=0.0, blur=0.0, noise=0.0, jpeg=None, gamma=1.0,
                    contrast=1.0, crop=False, crop_fraction=0.0, effects=())
    larger = replace(plain, cell=CELL)
    if render_v4._layout(larger).canvas != render_v4._layout(plain).canvas:
        plain = larger
    object.__setattr__(plain, "capture", max(render_v4._layout(plain).canvas))
    return plain


def draw(split, name, index):
    client = undistorted(clients(split)[name])
    seed = SEED + 1000 * index + int(hashlib.sha256(name.encode()).hexdigest()[:6], 16)
    archetype = stream.ARCHETYPE_ORDER[index % len(stream.ARCHETYPE_ORDER)]
    world, _, _ = stream._simulate_supported(seed, archetype, client.queue_count)
    return client, world, render_v4.render_case_v4(world, client, seed)


def score(client, world, state, read):
    """Which fields of one read are exact.  A field the client does not draw is not scored."""
    truth = state.board
    result = {}
    board = read.board
    wrong = [] if board is None else [
        [column, row, bool(world.locked[row][column])] for row in range(20) for column in range(10)
        if truth.rows[row][column].occupied is not None
        and board.rows[row][column].occupied != bool(world.locked[row][column])]
    result["board"] = board is not None and not wrong
    shown = [item.piece if item.status == "observed" else None for item in read.queue.items]
    if client.queue_count:
        result["queue"] = shown == list(world.queue[:client.queue_count])
    if client.hold:
        result["hold"] = (read.hold.status == "empty" if world.hold is None else
                          read.hold.status == "observed" and read.hold.piece == world.hold)
    for name, placed in (("active", world.active), ("ghost", world.ghost)):
        if getattr(state, name).status == "observed":
            seen = getattr(read, name)
            result[name] = (seen.status == "observed" and seen.piece == placed.piece
                            and set(seen.cells) == set(placed.cells))
    return result, wrong, shown


def _start(source):
    global _PARSER
    import torch
    torch.set_num_threads(1)
    _use_parser(source)
    import metamorphic_real
    from tetris_vision.runtime import ImageParser
    _PARSER = ImageParser.from_checkpoint(metamorphic_real.CHECKPOINT)


def _use_parser(source):
    """Read with another tree's parser, while this checkout still draws and scores the pictures."""
    if Path(source).resolve() == (ROOT / "src").resolve():
        return
    import importlib
    import importlib.util
    from tetris_vision import clean
    # The whole package under another name: `clean.py` alone would take its neighbours from here.
    folder = Path(source) / "tetris_vision"
    spec = importlib.util.spec_from_file_location("tetris_vision_other", folder / "__init__.py",
                                                  submodule_search_locations=[str(folder)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    module = importlib.import_module("tetris_vision_other.clean")
    clean.read_clean = module.read_clean


def run_case(case):
    split, name, index = case
    client, world, rendered = draw(split, name, index)
    started = time.perf_counter()
    read, confidence = _PARSER.parse_image_with_confidence(rendered.image)
    seconds = time.perf_counter() - started
    fields, wrong, shown = score(client, world, rendered.state, read)
    return {"split": split, "client": name, "index": index, "size": list(rendered.image.size),
            "producer": read.producer, "fields": fields, "exact": all(fields.values()),
            "wrong_cells": wrong, "queue": [list(world.queue[:client.queue_count]), shown],
            "hold": [world.hold, read.hold.piece or read.hold.status],
            "in_envelope": bool(confidence.get("in_envelope")), "seconds": seconds}


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["split"]].append(record)
        groups[f"{record['split']}/{record['client']}"].append(record)
    summary = {}
    for name, items in sorted(groups.items()):
        row = {"cases": len(items), "exact": sum(item["exact"] for item in items),
               "structural": sum(item["producer"] == "clean-structure" for item in items),
               "admitted": sum(item["in_envelope"] for item in items),
               "admitted_inexact": sum(item["in_envelope"] and not item["exact"] for item in items)}
        for field in FIELDS:
            scored = [item["fields"][field] for item in items if field in item["fields"]]
            row[field] = [sum(scored), len(scored)]
        summary[name] = row
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--splits", default="training,development,audit")
    parser.add_argument("--per-client", type=int, default=14)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--source", type=Path, default=ROOT / "src",
                        help="the src tree whose clean.py reads the pictures")
    args = parser.parse_args(argv)
    cases = [(split, name, index) for split in args.splits.split(",") for name in clients(split)
             for index in range(args.per_client)]
    with ProcessPoolExecutor(args.workers, initializer=_start,
                             initargs=(str(args.source),)) as pool:
        records = list(pool.map(run_case, cases, chunksize=2))
    import real_screenshot_scorecard as scorecard
    clean = args.source / "tetris_vision" / "clean.py"
    report = {"format": "clean-read-zoo-1", "git": scorecard.git_state(), "seed": SEED,
              "clean_py_sha256": hashlib.sha256(clean.read_bytes()).hexdigest(),
              "cases": len(records), "summary": summarize(records), "records": records}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for name, row in report["summary"].items():
        fields = " ".join(f"{field}={row[field][0]}/{row[field][1]}" for field in FIELDS)
        print(f"{name:40} exact={row['exact']}/{row['cases']} structural={row['structural']} {fields} "
              f"admitted={row['admitted']} wrong={row['admitted_inexact']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
