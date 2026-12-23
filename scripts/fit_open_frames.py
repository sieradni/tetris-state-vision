"""Fit the weights with which the second reader ranks candidate playfield frames (EXP-250).

Every picture gives one example: the candidate frames that `clean_open._candidates` proposes for it
and its true frame, each described by the properties `_Frames.edges` and `_Frames.cells` measure.
A linear score is fitted by the likelihood of choosing a frame within 0.3 cells of the true one.

Pictures: the development games of `open-games-r1` (frame marked by eye), older real screenshots
outside the held variants that the recorded parser read exactly (frame from that read), and
synthetic training clients (frame from the renderer).  Held pictures are never opened.

`--check` leaves whole games out, eight folds, and reports how often the best frame is the right one.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from tetris_vision import clean_open  # noqa: E402

NAMES = tuple(clean_open.FRAME_WEIGHTS)
EDGES = tuple(clean_open.EDGE_WEIGHTS)
RIGHT, FOLDS = 0.3, 8


def corner_error(frame, truth):
    """Largest corner displacement in cells."""
    x, y, wide, tall = truth
    return max(abs(frame[0] - x) / wide, abs(frame[1] - y) / tall,
               abs(frame[0] + 10 * frame[2] - x - 10 * wide) / wide,
               abs(frame[1] - 20 * frame[3] - y + 20 * tall) / tall)


def describe(job):
    kind, family, source, truth = job
    if kind == "synthetic":
        import clean_read_zoo as zoo
        try:
            render = zoo.draw(*source)[2]
        except Exception:  # a client that cannot draw this board gives no example
            return None
        image, lattice = render.image, render.state.board.lattice
        truth = (*lattice.origin, lattice.u[0], -lattice.v[1])
    else:
        image = Image.open(source)
    small, factor = clean_open._shrink(np.asarray(image.convert("RGB")))
    truth = tuple(value / factor for value in truth)
    frames, rows, errors = clean_open._Frames(small), [], []
    for frame in clean_open._candidates(frames.across, frames.down) + [truth]:
        cells = None if frames.outside(frame) else frames.cells(frame)
        if cells is not None:
            measured = {**frames.edges(frame), **cells}
            rows.append([measured[name] for name in NAMES])
            errors.append(corner_error(frame, truth))
    return kind, family, np.array(rows, np.float32), np.array(errors)


def examples(record):
    import clean_read_zoo as zoo
    import read_snapshot
    jobs = []
    document = json.loads((ROOT / "data" / "real-clean-benchmark" / "open-games-r1-expected.json")
                          .read_text(encoding="utf-8"))
    for frame in document["frames"]:
        if frame["split"] == "development":
            x, y, width, height = frame["board_rect"]
            jobs.append(("game", frame["client_family"], ROOT / document["image_root"] / frame["image"],
                         (x, y + height, width / 10, height / 20)))
    with gzip.open(record, "rt", encoding="utf-8") as stream:
        reads = {row["key"]: row for row in json.load(stream)["records"]}
    for entry, _ in read_snapshot.population("both", ["identity"]):
        if entry["split"] == "held" and entry["fixture"] in read_snapshot.VARIANT_FIXTURES:
            continue
        row = reads.get(f"{entry['fixture']}/{entry['frame']['sample_id']}/identity")
        if row and row["exact"]:
            lattice = row["read"]["lattice"]
            jobs.append(("older", entry["frame"]["client_family"], entry["path"],
                         (*lattice["origin"], lattice["u"][0], -lattice["v"][1])))
    jobs += [("synthetic", name, ("training", name, index), None)
             for name in zoo.clients("training") for index in range(20, 26)]
    return jobs


def fit(data, chosen, names, steps):
    """Weights in the units of the properties."""
    import torch
    torch.manual_seed(0)
    use = [NAMES.index(name) for name in names]
    data = [data[index] for index in chosen]
    stacked = np.concatenate([item[2][:, use] for item in data])
    scale = stacked.std(0) + 1e-3
    most = max(len(item[2]) for item in data)
    looks = torch.zeros(len(data), most, len(use))
    known, right = torch.zeros(len(data), most, dtype=bool), torch.zeros(len(data), most, dtype=bool)
    for index, item in enumerate(data):
        count = len(item[2])
        looks[index, :count] = torch.tensor((item[2][:, use] - stacked.mean(0)) / scale)
        known[index, :count], right[index, :count] = True, torch.tensor(item[3] < RIGHT)
    families = [item[:2] for item in data]
    share = torch.tensor([(4.0 if item[0] == "game" else 1.0) / families.count(item[:2]) ** 0.5
                          for item in data])
    weight = torch.zeros(len(use), requires_grad=True)
    optimizer = torch.optim.AdamW([weight], lr=0.02, weight_decay=0.01)
    for _ in range(steps):
        score = (looks @ weight).masked_fill(~known, -1e9)
        loss = (torch.logsumexp(score, 1) - torch.logsumexp(score.masked_fill(~right, -1e9), 1)) * share
        optimizer.zero_grad()
        (loss.sum() / share.sum()).backward()
        optimizer.step()
    return dict(zip(names, (weight.detach().numpy() / scale).tolist()))


def right_choices(data, chosen, weights):
    """Per kind: pictures whose best proposed frame is right, and pictures."""
    tally = {}
    for index in chosen:
        kind, _, rows, errors = data[index]
        score = rows[:-1] @ np.array([weights[name] for name in NAMES])  # the last one is the truth
        count = tally.setdefault(kind, [0, 0])
        count[0] += bool(len(score) and errors[int(score.argmax())] < 0.45)
        count[1] += 1
    return tally


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", type=Path,
                        default=ROOT / "docs" / "evidence" / "exp249" / "snapshot.json.gz")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    with ProcessPoolExecutor(args.workers) as pool:
        data = [item for item in pool.map(describe, examples(args.record), chunksize=2) if item]
    everything = range(len(data))
    report = {"format": "open-frame-weights-1", "examples": len(data),
              "frame_weights": fit(data, everything, NAMES, 800),
              "edge_weights": fit(data, everything, EDGES, 800)}
    report["shipped"] = {"frame_weights": clean_open.FRAME_WEIGHTS,
                         "right_choices": right_choices(data, everything, clean_open.FRAME_WEIGHTS)}
    report["right_choices"] = right_choices(data, everything, report["frame_weights"])
    if args.check:
        families = sorted({item[:2] for item in data})
        order = np.random.default_rng(0).permutation(len(families))
        fold = {families[index]: place % FOLDS for place, index in enumerate(order)}
        total = {}
        for part in range(FOLDS):
            inside = [index for index in everything if fold[data[index][:2]] != part]
            outside = [index for index in everything if fold[data[index][:2]] == part]
            for kind, (good, count) in right_choices(data, outside, fit(data, inside, NAMES, 500)).items():
                both = total.setdefault(kind, [0, 0])
                both[0], both[1] = both[0] + good, both[1] + count
        report["right_choices_games_left_out"] = total
    args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if "choices" in key
                      or key == "examples"}), report["shipped"]["right_choices"])
    for name in NAMES:
        print(f"{name:10s} fitted {report['frame_weights'][name]:9.4f} "
              f"shipped {clean_open.FRAME_WEIGHTS[name]:9.4f}")


if __name__ == "__main__":
    main()
