"""EXP-112: does an enlarged census resolve per-cell error against the requirement at all?

EXP-111 left the enlargement `exp111-indeterminate`: the point (`0.000833333`) is *below* the requirement
`0.000870657`, but the clustered interval `[0.000564330, 0.001131243]` over `200` states covers it, and its
half-width (`0.000283`) is seven times the `0.000037` gap. So the binding term is **interval precision**, not
the fit. This instrument measures that term directly.

What it does, and does not, do:

- **No refit.** The read is the model EXP-111's shards wrote (`runs/exp111/model.npz`). The census is scored
  from it, and the fit population, seed, steps, learning rate and objective are untouched.
- **The census is the whole held-out pool**, not a subset: all `1,728` development groups at three client
  views = `5,184` boards, so the clustered interval has `1,728` state clusters instead of `200`.
- **The frozen-read control runs first**, on the committed `200`-state census EXP-111 scored, and must
  reproduce `34`/`446` stage and `301`/`446` granted before any treatment number is computed.
- **The decision is a variance decision.** If the enlarged interval no longer covers the requirement the read
  is resolved and the report says which side it lands on; if it still covers it, the read is `unresolved` and
  the report states the measured half-width against EXP-111's `0.000283` and the cluster count that would be
  needed to separate the gap.

The census is sharded because rendering `5,184` boards costs about `7,500` s at the measured `1.453` s/board.
Each shard fills its own rows of preallocated memory-mapped arrays, so no shard holds more than one board.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
from pixel_ceiling import raster  # noqa: E402
import reader_trial_read as read  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402
import exp094_frame_regression as base  # noqa: E402
import exp047_exactness_price as price  # noqa: E402
from exact_decode import decode_exact  # noqa: E402
import exp104_enlarged_fit as harness  # noqa: E402
import exp111_admission as prev  # noqa: E402

CARD = "EXP-112"
VIEWS = (0, 1, 2)
FIRST_GROUP = 6912
CENSUS_GROUPS = 1728
BOARDS = CENSUS_GROUPS * len(VIEWS)
CELLS = channel.CELLS
REQUIREMENT = prev.REQUIREMENT
PREV_HALF_WIDTH = 0.000283
PREV_CLUSTERS = 200
REPLICATES = 10000
BOOTSTRAP_SEED = 20261130
REPLAY = prev.REPLAY
NEAR_CELLS = prev.NEAR_CELLS
MODEL = ROOT / "runs" / "exp111" / "model.npz"
CENSUS = ROOT / "runs" / "exp112" / "census"
SHARD_GROUPS = 432

FIELDS = ("client", "case", "group", "view", "stage_displacement", "truth_supported", "replay_exact",
          "known", "labels", "features_stage", "features_granted")


def say(message):
    print(message, flush=True)


def widths():
    with np.load(MODEL, allow_pickle=False) as stored:
        return int(stored["mean"].shape[0])


def shapes():
    width = widths()
    return {
        "client": (BOARDS,), "case": (BOARDS,), "group": (BOARDS,), "view": (BOARDS,),
        "stage_displacement": (BOARDS,), "truth_supported": (BOARDS,), "replay_exact": (BOARDS,),
        "known": (BOARDS, CELLS), "labels": (BOARDS, CELLS),
        "features_stage": (BOARDS, CELLS, width), "features_granted": (BOARDS, CELLS, width),
    }


def dtypes():
    return {
        "client": "U32", "case": "U96", "group": np.int32, "view": np.int8,
        "stage_displacement": np.float64, "truth_supported": np.bool_, "replay_exact": np.bool_,
        "known": np.bool_, "labels": np.bool_,
        # float32 is what the committed MLP consumes; `apply_mlp` casts to it anyway, so storing it loses
        # nothing the scoring sees and keeps the census inside the retained-bytes line.
        "features_stage": np.float32, "features_granted": np.float32,
    }


def locate():
    CENSUS.mkdir(parents=True, exist_ok=True)
    return {name: CENSUS / f"{name}.npy" for name in FIELDS}


def allocate():
    """Preallocate every array once; later shards open it read-write and fill their own rows."""
    paths, shape, dtype = locate(), shapes(), dtypes()
    created = []
    for name, path in paths.items():
        if not path.exists():
            np.lib.format.open_memmap(path, mode="w+", dtype=dtype[name], shape=shape[name])
            created.append(name)
    return paths, created


def row_index(group, view):
    return (group - FIRST_GROUP) * len(VIEWS) + view


def census_shard(first, last):
    """Render groups `[first, last)` at three views into their rows of the preallocated census."""
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    paths, created = allocate()
    if created:
        say(f"allocated census arrays: {', '.join(created)}")
    store = {name: np.lib.format.open_memmap(paths[name], mode="r+") for name in FIELDS}
    started = time.monotonic()
    written = skipped = 0
    for group in range(first, last):
        for view in VIEWS:
            case = sample_case_v4(group, view, "development", channel.SEED, space=read.SPACE)
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            known = target["known"].reshape(-1).numpy().astype(bool)
            index = row_index(group, view)
            store["client"][index] = str(case.record.get("client") or "")
            store["case"][index] = str(case.record.get("sample_id") or case.record.get("name") or "")
            store["group"][index] = group
            store["view"][index] = view
            store["known"][index] = known
            if int(known.sum()) != CELLS:
                skipped += 1
                store["labels"][index] = False
                store["truth_supported"][index] = False
                store["replay_exact"][index] = False
                store["stage_displacement"][index] = float("nan")
                store["features_stage"][index] = 0.0
                store["features_granted"][index] = 0.0
                continue
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = base.stage_or_none(pixels)
            if stage is None:
                raise SystemExit("the stage refused a census board; the control could not be reproduced")
            labels = target["occupied"].reshape(-1).numpy().astype(bool)
            unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
            truth_margin = [REPLAY if (cell and label) else (-REPLAY if cell else 0.0)
                            for cell, label in zip(known, labels)]
            _, replay_board, _, _ = decode_exact(truth_margin)
            store["labels"][index] = labels
            store["truth_supported"][index] = price.supported(list(labels))
            store["replay_exact"][index] = bool(np.array_equal(
                np.asarray(replay_board, dtype=bool) & known, labels & known))
            store["stage_displacement"][index] = round(base.displacement(stage, truth, unit), 6)
            store["features_stage"][index] = channel.rich_features(pixels, stage)
            store["features_granted"][index] = channel.rich_features(pixels, truth)
            written += 1
        if (group - first + 1) % 48 == 0:
            rate = (time.monotonic() - started) / (group - first + 1)
            say(f"shard {first}-{last}: {group - first + 1}/{last - first} groups at {rate:.4f} s/group, "
                f"{rate * (last - first):.1f} s for this shard")
    for array in store.values():
        array.flush()
    say(f"shard {first}-{last} done: {written} boards written, {skipped} with an unsupported truth, "
        f"{time.monotonic() - started:.1f} s")


def open_census():
    paths = locate()
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise SystemExit(f"the census is incomplete ({len(missing)} arrays missing); nothing is scored")
    return {name: np.load(paths[name], mmap_mode="r") for name in FIELDS}


def record(store, index):
    return {
        "client": str(store["client"][index]), "case": str(store["case"][index]),
        "group": int(store["group"][index]), "view": int(store["view"][index]),
        "stage_displacement": float(store["stage_displacement"][index]),
        "truth_supported": bool(store["truth_supported"][index]),
        "replay_exact": bool(store["replay_exact"][index]),
        "known": store["known"][index], "labels": store["labels"][index],
        "features_stage": store["features_stage"][index],
        "features_granted": store["features_granted"][index],
    }


def clustered(rows, clusters, replicates=REPLICATES, seed=BOOTSTRAP_SEED):
    """Cluster bootstrap over states; vectorised so `1,728` clusters x `10,000` draws stays a few seconds."""
    groups = sorted({row["group"] for row in rows})
    position = {group: index for index, group in enumerate(groups)}
    wrong = np.zeros(len(groups), dtype=np.float64)
    known = np.zeros(len(groups), dtype=np.float64)
    for row in rows:
        index = position[row["group"]]
        wrong[index] += row["wrong_after"]
        known[index] += row["known"]
    point = float(wrong.sum() / known.sum())
    rng = np.random.default_rng(seed)
    means = []
    remaining = replicates
    while remaining > 0:
        take = min(512, remaining)
        pick = rng.integers(0, len(groups), size=(take, len(groups)))
        means.append(wrong[pick].sum(1) / known[pick].sum(1))
        remaining -= take
    means = np.concatenate(means)
    return {
        "point": point,
        "lower": float(np.percentile(means, 2.5)),
        "upper": float(np.percentile(means, 97.5)),
        "requirement": REQUIREMENT,
        "ratio_to_requirement": point / REQUIREMENT,
        "method": "cluster bootstrap over census states, 10,000 replicates, seed "
                  f"{seed}, percentile 2.5/97.5",
        "clusters": len(groups),
        "boards": len(rows),
        "replicates": replicates,
    }


def decide(interval):
    if interval["upper"] <= REQUIREMENT:
        return "exp112-resolved-admitted"
    if interval["lower"] > REQUIREMENT:
        return "exp112-resolved-misses"
    return "exp112-unresolved"


def score(output, declared_ceiling):
    import torch
    prev.base.single_thread(torch)
    started = time.monotonic()

    with np.load(MODEL, allow_pickle=False) as stored:
        model = {"mean": stored["mean"], "scale": stored["scale"],
                 "state": {name[len("state/"):]: torch.tensor(stored[name])
                           for name in stored.files if name.startswith("state/")}}
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()

    control_boards = prev.census("development", prev.CENSUS_GROUPS, prev.CENSUS_CACHE)
    say(f"frozen-read control population: {len(control_boards)} boards")
    frozen = harness.frozen_read_control(control_boards, prev.evaluate)
    if not frozen["passed"]:
        raise SystemExit("the frozen-read control did not reproduce; no treatment number is reported")
    say("control passed before any treatment number")

    store = open_census()
    count = BOARDS
    say(f"census opened: {count} boards, {len(store)} arrays (memory-mapped)")
    # A board whose target does not name all `200` cells has no representable decode: the committed decoder
    # solves over the known mask, and with a partial mask its frontier is unbounded (V-333). Those rows are
    # counted as unsupported and never decoded, which is what EXP-111 did for its two unsupported truths by
    # a different route (its census happened to give every board a full mask).
    indices = [index for index in range(count) if int(np.count_nonzero(store["known"][index])) == CELLS]
    say(f"boards with a full known-cell target: {len(indices)} of {count}")
    rows = prev.evaluate((record(store, index) for index in indices), model)
    say(f"census scored at {time.monotonic() - started:.1f} s")
    supported = [row for row in rows if row["truth_supported"]]
    unsupported = count - len(rows) + (len(rows) - len(supported))
    replay_failures = sum(1 for row in supported if not row["replay_exact"])
    interval = clustered(supported, CENSUS_GROUPS)
    half_width = (interval["upper"] - interval["lower"]) / 2
    gap = abs(interval["point"] - REQUIREMENT)
    needed = int(math.ceil(len({row["group"] for row in supported}) * (half_width / gap) ** 2)) if gap else None
    verdict = decide(interval)
    summary = prev.summary(supported)
    near = [row for row in supported if row["stage_displacement"] <= NEAR_CELLS]
    far = [row for row in supported if row["stage_displacement"] > NEAR_CELLS]

    say(f"interval {interval['point']:.9f} [{interval['lower']:.9f}, {interval['upper']:.9f}] over "
        f"{interval['clusters']} states / {interval['boards']} boards; requirement {REQUIREMENT:.9f}")
    say(f"half-width {half_width:.9f} against EXP-111's {PREV_HALF_WIDTH:.9f} "
        f"({half_width / PREV_HALF_WIDTH:.4f}x); verdict {verdict}")

    report = {
        "instrument": "exp112-variance", "card": CARD,
        "card_commit": "", "replaces": "nothing: it decides the variance question EXP-111 left open",
        "revises": "nothing: EXP-111's verdict stands as written",
        "seed": channel.SEED, "space": read.SPACE,
        "declared": {
            "census": {"groups": CENSUS_GROUPS, "views": list(VIEWS), "boards": BOARDS,
                       "first_group": FIRST_GROUP, "last_group": FIRST_GROUP + CENSUS_GROUPS - 1},
            "clusters": CENSUS_GROUPS, "replicates": REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
            "requirement": REQUIREMENT, "previous_half_width": PREV_HALF_WIDTH,
            "previous_clusters": PREV_CLUSTERS,
            "model": str(MODEL.relative_to(ROOT)).replace("\\", "/"), "model_sha256": digest,
            "refit": False,
            "refit_note": "the read is the model EXP-111's shards wrote; this pass fits nothing",
            "census_storage": "float32 features, memory-mapped, one board per row",
            "decoder": "EXP-082's committed exact support decode, imported unchanged",
            "interval": "cluster bootstrap over census states",
            "declared_ceiling": declared_ceiling,
        },
        "frozen_read_control": frozen,
        "census": dict(summary, rows_total=count, rows_with_full_target=len(indices)),
        "split": {"near": {"boards": len(near), "decoded_exact": sum(1 for r in near if r["decoded_exact"])},
                  "far": {"boards": len(far), "decoded_exact": sum(1 for r in far if r["decoded_exact"])}},
        "interval": interval,
        "variance": {
            "half_width": half_width, "previous_half_width": PREV_HALF_WIDTH,
            "ratio_to_previous": half_width / PREV_HALF_WIDTH,
            "gap_to_requirement": gap,
            "clusters_needed_to_separate": needed,
            "held_out_clusters": CENSUS_GROUPS,
            "needed_exceeds_pool": bool(needed is not None and needed > CENSUS_GROUPS),
        },
        "complete_state": prev.complete_state(),
        "admission": {"boards": len(rows), "reachable": len(supported),
                      "unsupported_truths": unsupported, "replay_failures": replay_failures,
                      "frozen_read_passed": frozen["passed"]},
        "decision": {
            "verdict": verdict,
            "resolved": verdict != "exp112-unresolved",
            "side": ("admitted" if verdict == "exp112-resolved-admitted"
                     else "misses" if verdict == "exp112-resolved-misses" else "unresolved"),
            "point": interval["point"], "lower": interval["lower"], "upper": interval["upper"],
            "requirement": REQUIREMENT,
            "covers_requirement": bool(interval["lower"] <= REQUIREMENT <= interval["upper"]),
            "half_width": half_width,
            "rule": "resolved iff the enlarged interval no longer covers the requirement; otherwise "
                    "unresolved, with the half-width and the cluster count needed to separate the gap",
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= declared_ceiling),
    }
    head = Path(ROOT / ".git" / "HEAD")
    if head.exists():
        import subprocess
        report["head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                        text=True).stdout.strip()
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"report {path.as_posix()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("census", "score"), required=True)
    parser.add_argument("--groups-from", type=int, default=0)
    parser.add_argument("--groups-to", type=int, default=0)
    parser.add_argument("--output", default="runs/exp112/score.json")
    parser.add_argument("--declared-ceiling", type=int, default=2800)
    args = parser.parse_args()
    require_bounded_job()
    if args.phase == "census":
        if args.groups_to <= args.groups_from:
            raise SystemExit("--groups-from/--groups-to must describe a non-empty shard")
        census_shard(FIRST_GROUP + args.groups_from, FIRST_GROUP + args.groups_to)
        return
    score(args.output, args.declared_ceiling)


if __name__ == "__main__":
    main()
