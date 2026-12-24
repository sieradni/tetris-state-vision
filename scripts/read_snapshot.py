"""Record every field the clean read returns on a fixed population, and compare two records.

`record` reads each frozen real screenshot, and each label-preserving variant from
`metamorphic_real`, and keeps the full state, the confidence verdict and the score.  A speed
change must leave every kept field equal; an accuracy change can be read as an exact list of
gained and lost cases.  `--source` points at another `src` tree, so two parsers are always
measured by the same script on the same images.

`latency` times two trees on the same images, alternating between them on one thread, so a busy
host slows both alike.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANT_FIXTURES = ("corpus", "independent", "independent-r2", "independent-r3", "event-r2")
PLAIN_FIXTURES = ("diagram-r1", "video-match-r1", "video-match-r2", "video-match-r3",
                  "video-varied-r1", "calibration-r2", "holdout-r1", "holdout-r2", "robustness-r1")
# Real screenshots of games no other fixture holds.  They are their own population (`--games`).
GAME_FIXTURES = ("open-games-r1", "open-games-r2", "open-games-r3")
FIELDS = ("board", "queue", "hold", "active", "ghost")
_STATE = {}


def _start(source):
    # Import the chosen tree before the instrument modules, which add this checkout's `src`.
    sys.path.insert(0, source)
    import torch
    torch.set_num_threads(1)
    from tetris_vision import clean
    from tetris_vision.runtime import ImageParser
    import metamorphic_real
    if Path(clean.__file__).resolve().parents[1] != Path(source).resolve():
        raise SystemExit(f"loaded {clean.__file__}, not the tree at {source}")
    _STATE.update(module=metamorphic_real,
                  parser=ImageParser.from_checkpoint(metamorphic_real.CHECKPOINT))


def compact(document):
    state = document["state"]
    board = state.get("board") or {}
    return {"lattice": board.get("lattice"),
            "occupied": ["".join("?" if cell["occupied"] is None else ".#"[cell["occupied"]]
                                 for cell in row) for row in board.get("rows", [])],
            "types": ["".join(cell.get("semantic") or "." for cell in row)
                      for row in board.get("rows", [])],
            "active": state["active"], "ghost": state["ghost"], "queue": state["queue"],
            "hold": state["hold"], "decision": state["decision"], "producer": state.get("producer"),
            "confidence": document["confidence"]}


def run_case(case):
    from PIL import Image
    from tetris_vision.tool import read_image
    entry, name = case
    module = _STATE["module"]
    frame = entry["frame"]
    record = {"key": f"{entry['fixture']}/{frame['sample_id']}/{name}", "split": entry["split"],
              "family": frame["client_family"], "transform": name}
    try:
        image = Image.open(entry["path"]).convert("RGB")
        if name in module.COVERS:
            image = module.COVERS[name](image, entry["place"])
        else:
            image = {**module.TRANSFORMS, **module.DESKTOPS}[name](image)
        started = time.perf_counter()
        document = read_image(_STATE["parser"], image)
        record["seconds"] = time.perf_counter() - started
    except Exception as error:  # a crash is a failed read, and is kept as one
        return {**record, "error": f"{type(error).__name__}: {error}", "exact": False, "missed": ["error"]}
    scored = module.scorecard.score_frame(frame, document)
    # A field the image does not settle is named by its label and is not scored.
    missed = [field for field in FIELDS
              if not scored[field]["exact"] and field not in frame.get("unscored_fields", ())]
    return {**record, "exact": not missed, "missed": missed,
            "fp": scored["board"]["false_positive_cells"], "fn": scored["board"]["false_negative_cells"],
            "read": compact(document)}


def population(split, variants, games=None, as_labelled=False):
    import metamorphic_real
    cases = []
    if games:
        return [(entry, name) for entry in metamorphic_real.load_frames((games,), as_labelled)
                if split in (entry["split"], "both") for name in variants]
    places = metamorphic_real.board_places() if set(variants) & set(metamorphic_real.COVERS) else {}
    for entry in metamorphic_real.load_frames(VARIANT_FIXTURES, as_labelled):
        if split in (entry["split"], "both"):
            place = places.get(f"{entry['fixture']}/{entry['frame']['sample_id']}")
            cases += [({**entry, "place": place} if name in metamorphic_real.COVERS else entry, name)
                      for name in variants if place or name not in metamorphic_real.COVERS]
    if split == "both" or (split == "dev" and "identity" in variants):
        cases += [(entry, "identity") for entry in metamorphic_real.load_frames(PLAIN_FIXTURES, as_labelled)
                  if split in (entry["split"], "both")]
    return cases


def record(args):
    import metamorphic_real
    variants = (args.transforms.split(",") if args.transforms
                else ["identity"] if args.games else list(metamorphic_real.TRANSFORMS))
    cases = population(args.split, variants, args.games, args.as_labelled)
    source = str(args.source.resolve())
    started = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_start, initargs=(source,)) as pool:
        records = list(pool.map(run_case, cases, chunksize=4))
    clean = Path(source) / "tetris_vision" / "clean.py"
    report = {"format": "read-snapshot-1", "git": metamorphic_real.scorecard.git_state(),
              "clean_py_sha256": hashlib.sha256(clean.read_bytes()).hexdigest(),
              "cases": len(records), "seconds": time.perf_counter() - started, "records": records}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report) + "\n", encoding="utf-8")
    print(f"{len(records)} cases, exact {sum(r['exact'] for r in records)}, "
          f"errors {sum('error' in r for r in records)}")
    return 0


def difference(before, after):
    """Compare two records of the same population; every case is either equal or listed."""
    old = {row["key"]: row for row in before["records"]}
    new = {row["key"]: row for row in after["records"]}
    if set(old) != set(new):
        raise SystemExit(f"the populations differ: {len(set(old) ^ set(new))} keys are in one only")
    changed, tally = [], defaultdict(Counter)
    for key, was in old.items():
        now = new[key]
        group = was["transform"] if was["transform"] != "identity" else key.split("/")[0]
        tally[group].update(cases=1, before=was["exact"], after=now["exact"])
        fields = sorted(field for field in set(was.get("read", {})) | set(now.get("read", {}))
                        if was.get("read", {}).get(field) != now.get("read", {}).get(field))
        if fields or was.get("error") != now.get("error"):
            changed.append({"key": key, "split": was["split"], "fields": fields,
                            "before": was["exact"], "after": now["exact"],
                            "missed": [was["missed"], now["missed"]]})
    return {"format": "read-snapshot-difference-1",
            "clean_py_sha256": [before["clean_py_sha256"], after["clean_py_sha256"]],
            "cases": len(old), "changed": len(changed),
            "exact": [sum(r["exact"] for r in old.values()), sum(r["exact"] for r in new.values())],
            "gained": [c["key"] for c in changed if c["after"] and not c["before"]],
            "lost": [c["key"] for c in changed if c["before"] and not c["after"]],
            "groups": {name: dict(count) for name, count in sorted(tally.items())},
            "changes": changed}


def compare(args):
    result = difference(json.loads(args.before.read_text(encoding="utf-8")),
                        json.loads(args.after.read_text(encoding="utf-8")))
    if args.report:
        args.report.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name, count in result["groups"].items():
        print(f"{name:20} {count['before']:4} -> {count['after']:4} / {count['cases']}")
    print(f"changed {result['changed']} of {result['cases']}; exact {result['exact']}; "
          f"gained {len(result['gained'])}, lost {len(result['lost'])}")
    return int(bool(args.require_equal and result["changed"]))


def held_summary(report, opened=()):
    """Held variants by transform, without the frames a card has opened for development."""
    import metamorphic_real
    skipped = set(opened)
    rows = [row for row in report["records"] if row["split"] == "held"
            and row["key"].split("/")[0] in VARIANT_FIXTURES and row["key"].split("/")[1] not in skipped]
    registered = [row for row in rows if row["transform"] not in ("identity", *metamorphic_real.DIAGNOSTICS,
                                                                       *metamorphic_real.DESKTOPS,
                                                                       *metamorphic_real.COVERS)]
    admitted = [row for row in registered if row.get("read", {}).get("confidence", {}).get("in_envelope")]
    transforms = {}
    for row in rows:
        transforms.setdefault(row["transform"], []).append(bool(row["exact"]))
    return {"frames": len({row["key"].rsplit("/", 1)[0] for row in rows}),
            "variants": [sum(row["exact"] for row in registered), len(registered)],
            "admitted": [sum(not row["exact"] for row in admitted), len(admitted)],
            "errors": sum("error" in row for row in rows),
            "transforms": {name: [sum(hits), len(hits)] for name, hits in sorted(transforms.items())}}


def summary(args):
    report = json.loads(args.record.read_text(encoding="utf-8"))
    opened = [name for name in args.opened.split(",") if name]
    print(json.dumps({"clean_py_sha256": report["clean_py_sha256"], "opened": opened,
                      **held_summary(report, opened)}, indent=1))
    return 0


def latency_child(source):
    """Serve timings on stdin/stdout: one image path in, one read time in milliseconds out."""
    _start(source)
    from PIL import Image
    from tetris_vision.tool import read_image
    print("ready", flush=True)
    for line in sys.stdin:
        image = Image.open(line.strip()).convert("RGB")
        image.load()
        started = time.perf_counter()
        read_image(_STATE["parser"], image)
        print((time.perf_counter() - started) * 1000.0, flush=True)
    return 0


def latency(args):
    import metamorphic_real
    frames = sorted(metamorphic_real.load_frames(VARIANT_FIXTURES), key=lambda f: f["sha256"])
    frames = frames[:args.frames]
    trees = {"before": args.before, "after": args.after}
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    children = {name: subprocess.Popen(
        [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "latency-child",
         str(tree.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env=environment) for name, tree in trees.items()}

    def ask(name, path):
        children[name].stdin.write(path + "\n")
        children[name].stdin.flush()
        return float(children[name].stdout.readline())

    for child in children.values():
        if child.stdout.readline().strip() != "ready":
            raise SystemExit("a timing child did not start")
    for name in trees:  # the first read pays for imports and allocator growth
        ask(name, frames[0]["path"])
    best = {name: [] for name in trees}
    for index, frame in enumerate(frames):
        rounds = {name: [] for name in trees}
        for turn in range(args.repeats):
            order = list(trees) if (index + turn) % 2 == 0 else list(trees)[::-1]
            for name in order:
                rounds[name].append(ask(name, frame["path"]))
        for name in trees:
            best[name].append(min(rounds[name]))
    for child in children.values():
        child.stdin.close()
        child.wait()
    summary = {name: {"median_ms": statistics.median(values),
                      "p90_ms": sorted(values)[int(0.9 * (len(values) - 1))],
                      "mean_ms": statistics.fmean(values)} for name, values in best.items()}
    summary["median_speedup"] = statistics.median(a / b for a, b in zip(best["before"], best["after"]))
    report = {"format": "read-latency-1", "git": metamorphic_real.scorecard.git_state(),
              "frames": len(frames), "repeats": args.repeats, "threads": 1,
              "clean_py_sha256": {name: hashlib.sha256((tree / "tetris_vision" / "clean.py").read_bytes()).hexdigest()
                                  for name, tree in trees.items()},
              "summary": summary, "per_frame_best_ms": best}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("record")
    one.add_argument("--report", type=Path, required=True)
    one.add_argument("--source", type=Path, default=ROOT / "src")
    one.add_argument("--split", choices=("dev", "held", "both"), default="both")
    one.add_argument("--transforms", default="")
    one.add_argument("--games", nargs="?", const=GAME_FIXTURES[0], choices=GAME_FIXTURES,
                     help="read the screenshots of unfamiliar games instead (default: the first set)")
    one.add_argument("--as-labelled", action="store_true",
                     help="score the labels without label-corrections-r1")
    one.add_argument("--workers", type=int, default=1)
    two = commands.add_parser("compare")
    two.add_argument("before", type=Path)
    two.add_argument("after", type=Path)
    two.add_argument("--report", type=Path)
    two.add_argument("--require-equal", action="store_true")
    four = commands.add_parser("summary", help="held variants, optionally without opened frames")
    four.add_argument("record", type=Path)
    four.add_argument("--opened", default="", help="comma-separated sample ids to leave out")
    three = commands.add_parser("latency")
    three.add_argument("--before", type=Path, required=True)
    three.add_argument("--after", type=Path, default=ROOT / "src")
    three.add_argument("--frames", type=int, default=24)
    three.add_argument("--repeats", type=int, default=3)
    three.add_argument("--report", type=Path)
    child = commands.add_parser("latency-child")
    child.add_argument("source")
    args = parser.parse_args(argv)
    if args.command == "latency-child":
        return latency_child(args.source)
    return {"record": record, "compare": compare, "latency": latency, "summary": summary}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
