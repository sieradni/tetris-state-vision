"""EXP-111: the enlarged read's admission decision, with a clustered interval over census states.

`read103b-unadmitted` left the enlargement measured but unlicensed: `398` of `444` at `0.000968` under a
control chosen after the number was known. The ruling settled the control and the size on 2026-11-29 (a
frozen-read refit needs no approval, the size is a card parameter), and this instrument takes that
settlement once, at a size no pass has run: `1,024` training-split groups.

What it adds to EXP-104's harness, whose builder, fit, decode, emitter check and frozen-read control it
imports unchanged:

- **the cluster key.** The census is `~149` states rendered by three held-out clients, so boards are not
  independent. Every scored row carries its group and view and the interval is a bootstrap over groups, not
  boards.
- **the admission rule.** The card decides on `0.000870657` (EXACTNESS_ARITHMETIC section 4's relaxed
  requirement) by whether the clustered interval covers it: `admitted` only when the upper bound is at or
  below the requirement, `misses` when the lower bound is above it, `indeterminate` otherwise.
- **the conjunction terms.** Board exactness is measured here. Queue, hold and `all_three` are reported as
  **not measured**: this read has no queue or hold head, and the board-only count is never substituted for
  the gate's complete-state term.
"""
import argparse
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

CARD = "EXP-111"
FIT_GROUPS = 1024
CENSUS_GROUPS = 200
VIEWS = (0, 1, 2)
CONTROL_BOARDS = 446
REACHABLE = 444
UNSUPPORTED = 2
REPLAY = 12.0
REQUIREMENT = 0.000870657
COMMITTED_DECODE = 315
COMMITTED_DECODE_ERROR = 0.003502
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261130
NEAR_CELLS = 0.25
CACHE = ROOT / "runs" / "exp104" / "cache"
CENSUS_CACHE = ROOT / "runs" / "exp111" / "census.npz"
MODEL = ROOT / "runs" / "exp111" / "model.npz"
CHECKPOINT = ROOT / "runs" / "exp111" / "fit-state.pt"
FIT_NOTE = ROOT / "runs" / "exp111" / "fit.json"


def say(message):
    print(message, flush=True)


def exact(row):
    return row["wrong_after"] == 0


def census(split, limit, cache_path=CENSUS_CACHE):
    """Render `limit` groups at three views once and cache every model-independent quantity.

    The features do not depend on the fitted read, so they are computed once here and both the frozen-read
    control and the treatment score from them. Holding `446` boards' pixels and targets instead cost over
    `1.5` GiB, and re-rendering the census for a re-entry cost `651` s of a `2,800` s ceiling: memory and
    time plumbing, not a change to what is scored.
    """
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    key = f"{split}:{limit}:{channel.SEED}:{read.SPACE}:{read.MAX_SIDE}"
    cache_path = Path(cache_path)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as stored:
            if str(stored["key"]) == key:
                count = int(stored["boards"])
                fields = {name: stored[name] for name in
                          ("client", "case", "group", "view", "stage_displacement", "truth_supported",
                           "replay_exact", "known", "labels", "features_stage", "features_granted")}
                say(f"census restored from {cache_path.relative_to(ROOT).as_posix()}: {count} boards")
                return [{"client": str(fields["client"][index]),
                         "case": str(fields["case"][index]),
                         "group": int(fields["group"][index]),
                         "view": int(fields["view"][index]),
                         "stage_displacement": float(fields["stage_displacement"][index]),
                         "truth_supported": bool(fields["truth_supported"][index]),
                         "replay_exact": bool(fields["replay_exact"][index]),
                         "known": fields["known"][index],
                         "labels": fields["labels"][index],
                         "features_stage": fields["features_stage"][index],
                         "features_granted": fields["features_granted"][index]}
                        for index in range(count)]

    chosen = list(read._split_groups(split))
    chosen = chosen[:limit] if split != "training" else chosen[-limit:]
    boards = []
    for group in chosen:
        for view in VIEWS:
            case = sample_case_v4(group, view, split, channel.SEED, space=read.SPACE)
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != channel.CELLS:
                continue
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = base.stage_or_none(pixels)
            if stage is None:
                raise SystemExit("the stage refused a census board; the control cannot reproduce")
            labels = target["occupied"].reshape(-1).numpy().astype(bool)
            unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
            truth_margin = [REPLAY if (cell and label) else (-REPLAY if cell else 0.0)
                            for cell, label in zip(known, labels)]
            _, replay_board, _, _ = decode_exact(truth_margin)
            boards.append({
                "client": case.record.get("client"),
                "case": case.record.get("sample_id") or case.record.get("name"),
                "group": int(group), "view": int(view),
                "stage_displacement": round(base.displacement(stage, truth, unit), 6),
                "truth_supported": bool(price.supported(list(labels))),
                "replay_exact": bool(np.array_equal(
                    np.asarray(replay_board, dtype=bool) & known, labels & known)),
                "known": known, "labels": labels,
                "features_stage": channel.rich_features(pixels, stage),
                "features_granted": channel.rich_features(pixels, truth)})
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, key=key, boards=len(boards),
             client=np.array([board["client"] for board in boards], dtype="U32"),
             case=np.array([board["case"] for board in boards], dtype="U96"),
             group=np.array([board["group"] for board in boards], dtype=np.int32),
             view=np.array([board["view"] for board in boards], dtype=np.int8),
             stage_displacement=np.array([board["stage_displacement"] for board in boards]),
             truth_supported=np.array([board["truth_supported"] for board in boards]),
             replay_exact=np.array([board["replay_exact"] for board in boards]),
             known=np.array([board["known"] for board in boards]),
             labels=np.array([board["labels"] for board in boards]),
             features_stage=np.array([board["features_stage"] for board in boards]),
             features_granted=np.array([board["features_granted"] for board in boards]))
    say(f"census cached to {cache_path.relative_to(ROOT).as_posix()}")
    return boards


def evaluate(boards, model):
    """Score one model on the granted lattice from the cached features; rows carry their cluster key."""
    rows = []
    for board in boards:
        known = board["known"]
        labels = board["labels"]
        logits_stage = channel.apply_mlp(model, board["features_stage"])
        logits_granted = channel.apply_mlp(model, board["features_granted"])
        margin = harness.margin_of(logits_granted, known)
        thresholded = np.asarray(logits_granted > 0.0, dtype=bool)
        _, decoded, descent, _ = decode_exact(margin)
        decoded = np.asarray(decoded, dtype=bool)
        rows.append({
            "client": board["client"], "case": board["case"],
            "group": board["group"], "view": board["view"],
            "stage_displacement": board["stage_displacement"],
            "truth_supported": board["truth_supported"],
            "replay_exact": board["replay_exact"],
            "known": int(known.sum()),
            "wrong_stage": int(np.sum((np.asarray(logits_stage > 0.0) != labels) & known)),
            "wrong_thresholded": int(np.sum((thresholded != labels) & known)),
            "wrong_after": int(np.sum((decoded != labels) & known)),
            "stage_exact": bool(np.array_equal(np.asarray(logits_stage > 0.0), labels)),
            "thresholded_exact": bool(np.array_equal(thresholded, labels)),
            "descent_equals_decode": bool(np.array_equal(np.asarray(descent, dtype=bool), decoded)),
        })
        rows[-1]["decoded_exact"] = exact(rows[-1])
    return rows


def fit_read(rich, labels, micro_batch=262144, upto=None, checkpoint=CHECKPOINT):
    """`exp104`'s fit on the float32 cache, accumulating the full-batch objective in `262,144`-row chunks.

    The chunk size is `exp104`'s own. It is not part of the declared schedule (seed, steps, learning rate,
    initialisation and feature width are), but it is what the committed pass ran and what the measured rate
    is priced at. The fit costs `~2,714` s on this host, more than one job's declared ceiling, so it is
    sharded: `upto` stops after that step and writes the net and Adam state, and the next job resumes from
    it. The schedule, the order of the data and the objective are unchanged, so the resumed fit is the same
    fit.
    """
    import torch

    torch.manual_seed(channel.SEED)
    count, width = rich.shape
    total = np.zeros(width, dtype=np.float64)
    square = np.zeros(width, dtype=np.float64)
    for start in range(0, count, 131072):
        chunk = np.asarray(rich[start:start + 131072], dtype=np.float64)
        total += chunk.sum(0)
        square += (chunk * chunk).sum(0)
    mean = total / count
    scale = np.sqrt(np.maximum(square / count - mean * mean, 0.0))
    scale[scale < 1e-9] = 1.0
    mean32, scale32 = mean.astype(np.float32), scale.astype(np.float32)
    for start in range(0, count, 131072):
        block = rich[start:start + 131072]
        block -= mean32
        block /= scale32
        np.clip(block, -channel.CLIP, channel.CLIP, out=block)
    x = torch.from_numpy(np.ascontiguousarray(rich))
    y = torch.tensor(np.asarray(labels, dtype=np.float32)[:, None])
    net = torch.nn.Sequential(torch.nn.Linear(width, channel.MLP_HIDDEN), torch.nn.GELU(),
                              torch.nn.Linear(channel.MLP_HIDDEN, 1))
    with torch.no_grad():
        net[-1].weight.mul_(0.01)
        net[-1].bias.zero_()
    optimizer = torch.optim.Adam(net.parameters(), lr=channel.MLP_LR)
    loss = torch.nn.BCEWithLogitsLoss()
    net.train()
    first = 1
    if checkpoint is not None and Path(checkpoint).exists():
        stored = torch.load(checkpoint, weights_only=False)
        net.load_state_dict(stored["net"])
        optimizer.load_state_dict(stored["opt"])
        first = int(stored["step"]) + 1
        say(f"fit resumed at step {first} from {Path(checkpoint).name}")
    started = time.monotonic()
    last = channel.MLP_STEPS if upto is None else min(int(upto), channel.MLP_STEPS)
    for step in range(first, last + 1):
        optimizer.zero_grad()
        for start in range(0, count, micro_batch):
            stop = min(start + micro_batch, count)
            value = loss(net(x[start:stop]), y[start:stop])
            (value * ((stop - start) / count)).backward()
        optimizer.step()
        if step % 250 == 0:
            rate = (time.monotonic() - started) / (step - first + 1)
            say(f"fit step {step}/{channel.MLP_STEPS} at {rate:.6f} s/step, "
                f"{rate * (last - first + 1):.1f} s for this shard")
    net.eval()
    if last < channel.MLP_STEPS:
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"step": last, "net": net.state_dict(), "opt": optimizer.state_dict()}, checkpoint)
        say(f"fit checkpoint at step {last} written to {Path(checkpoint).name}")
        return {"partial": True, "step": last, "seconds": round(time.monotonic() - started, 3)}
    return {"mean": mean, "scale": scale, "partial": False, "seconds": round(time.monotonic() - started, 3),
            "state": {name: tensor.detach().clone() for name, tensor in net.state_dict().items()}}


def clustered(rows, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    """Cluster bootstrap over census groups: resample states, keep every board of a chosen state."""
    by_group = {}
    for row in rows:
        by_group.setdefault(row["group"], []).append((row["wrong_after"], row["known"]))
    keys = sorted(by_group)
    rng = np.random.default_rng(seed)
    means = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        picked = rng.integers(0, len(keys), len(keys))
        wrong = known = 0
        for choice in picked:
            for wrong_board, known_board in by_group[keys[choice]]:
                wrong += wrong_board
                known += known_board
        means[index] = wrong / known
    point = sum(row["wrong_after"] for row in rows) / sum(row["known"] for row in rows)
    return {
        "point": point,
        "lower": float(np.percentile(means, 2.5)),
        "upper": float(np.percentile(means, 97.5)),
        "ratio_to_requirement": point / REQUIREMENT,
        "requirement": REQUIREMENT,
        "method": "cluster bootstrap over census groups (states), 10,000 replicates, seed "
                  f"{BOOTSTRAP_SEED}, percentile 2.5/97.5",
        "clusters": len(keys),
        "boards": len(rows),
        "replicates": replicates,
    }


def decide(interval, replay_failures, protocol_ok, control_ok):
    if not control_ok:
        return "exp111-control-refused"
    if not protocol_ok:
        return "exp111-protocol"
    if replay_failures:
        return "exp111-void"
    if interval["upper"] <= REQUIREMENT:
        return "exp111-admitted"
    if interval["lower"] > REQUIREMENT:
        return "exp111-misses"
    return "exp111-indeterminate"


def summary(rows):
    clients = sorted({row["client"] for row in rows})
    return {
        "boards": len(rows),
        "decoded_exact": sum(1 for row in rows if row["decoded_exact"]),
        "thresholded_exact": sum(1 for row in rows if row["thresholded_exact"]),
        "stage_exact": sum(1 for row in rows if row["stage_exact"]),
        "error": sum(row["wrong_after"] for row in rows) / sum(row["known"] for row in rows),
        "by_client": {client: {"boards": sum(1 for row in rows if row["client"] == client),
                               "decoded_exact": sum(1 for row in rows
                                                    if row["client"] == client and row["decoded_exact"]),
                               "error": (sum(row["wrong_after"] for row in rows if row["client"] == client)
                                         / sum(row["known"] for row in rows if row["client"] == client))}
                      for client in clients},
    }


def complete_state():
    """The gate's other two terms are not this read's, and are never filled in with the board count."""
    return {
        "board": "measured by this pass on the census below",
        "queue": "not measured: this read has no queue head",
        "hold": "not measured: this read has no hold head",
        "all_three": "not measured: the conjunct requires queue and hold, which this read does not produce",
        "only_measurement_in_record": "runs/fullparse-read-r1.json (15 cases, board 0/15, queue 0/12, "
                                      "hold 0/15, all_three 0/15) and EXP-080's certified instrument "
                                      "(board 28/28, hold 1/25) - neither is this population",
    }


def prepare_fit(fit_groups, census_groups, expect_boards, expect_cells):
    training = list(read._split_groups("training"))
    development = list(read._split_groups("development"))
    groups = training[:fit_groups]
    if max(groups) >= min(development):
        raise SystemExit("the fit population overlaps the evaluation split; nothing is scored")
    fit_rich, fit_labels, cache_info = harness.enlarged_fit(
        CACHE / f"fit-{fit_groups}.npz", groups, expect_boards, expect_cells, strict=True)
    fit_boards = int(len(fit_rich) // channel.CELLS)
    separation = {"fit_groups": len(groups), "last_fit_group": int(max(groups)),
                  "census_groups": census_groups, "first_census_group": int(min(development)),
                  "disjoint": bool(max(groups) < min(development)),
                  "fit_boards": fit_boards, "cells": int(len(fit_rich))}
    return fit_rich, fit_labels, cache_info, fit_boards, separation


def fit_phase(fit_groups, census_groups, expect_boards, expect_cells, upto):
    """One fit shard: run to `upto` and checkpoint, or finish and write the model."""
    import torch
    base.single_thread(torch)
    started = time.monotonic()
    fit_rich, fit_labels, cache_info, fit_boards, separation = prepare_fit(
        fit_groups, census_groups, expect_boards, expect_cells)
    say(f"fit population ready: {fit_boards} boards, {len(fit_rich)} cells "
        f"at {time.monotonic() - started:.1f} s ({cache_info['stored_dtype']} cache)")
    model = fit_read(fit_rich, fit_labels, upto=upto)
    note = {"instrument": "exp111-admission", "card": CARD, "phase": "fit", "upto": upto,
            "steps": channel.MLP_STEPS, "micro_batch": 262144, "fit_groups": fit_groups,
            "boards": fit_boards, "cells": int(expect_cells), "separation": separation,
            "cache": cache_info, "cache_note": "the float32 expanded-fit cache EXP-104 committed",
            "shards": [], "complete": False}
    if FIT_NOTE.exists():
        previous = json.loads(FIT_NOTE.read_text(encoding="utf-8"))
        note["shards"] = list(previous.get("shards", []))
    note["shards"].append({"upto": upto, "step_reached": model.get("step", channel.MLP_STEPS),
                           "seconds": model["seconds"], "partial": bool(model["partial"])})
    if not model["partial"]:
        np.savez(MODEL, mean=model["mean"], scale=model["scale"],
                 **{f"state/{name}": tensor.numpy() for name, tensor in model["state"].items()})
        note["complete"] = True
        note["fit_seconds"] = round(sum(shard["seconds"] for shard in note["shards"]), 3)
        say(f"read fitted on {fit_boards} boards in {note['fit_seconds']} s across "
            f"{len(note['shards'])} shards")
        say(f"model {MODEL.relative_to(ROOT).as_posix()}")
    FIT_NOTE.parent.mkdir(parents=True, exist_ok=True)
    FIT_NOTE.write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
    say(f"fit note {FIT_NOTE.relative_to(ROOT).as_posix()}")


def score_phase(card_commit, output, census_groups, expect_boards, expect_cells, declared_ceiling):
    import torch
    base.single_thread(torch)
    started = time.monotonic()
    if not FIT_NOTE.exists():
        raise SystemExit("no fit note: the fit has not run, so there is nothing to score")
    note = json.loads(FIT_NOTE.read_text(encoding="utf-8"))
    if not note.get("complete"):
        raise SystemExit("the fit has not reached its last step; nothing is scored")
    with np.load(MODEL, allow_pickle=False) as stored:
        model = {"mean": stored["mean"], "scale": stored["scale"],
                 "state": {name[len("state/"):]: torch.tensor(stored[name])
                           for name in stored.files if name.startswith("state/")}}
    fit_boards = int(note["boards"])
    separation = note["separation"]
    cache_info = note["cache"]

    census_boards = census("development", census_groups)
    census_seconds = round(time.monotonic() - started, 3)
    say(f"census ready: {len(census_boards)} boards, features cached at {census_seconds} s")
    frozen = harness.frozen_read_control(census_boards, evaluate)
    if not frozen["passed"]:
        refusal = {"instrument": "exp111-admission", "card": CARD, "card_commit": card_commit,
                   "declared": {"fit_groups": note["fit_groups"], "expected_boards": expect_boards,
                                "expected_cells": expect_cells, "declared_ceiling": declared_ceiling},
                   "separation": separation, "frozen_read_control": frozen,
                   "decision": {"verdict": "exp111-control-refused"},
                   "refusal": "the frozen-read control did not reproduce; no treatment number is reported",
                   "elapsed_seconds": round(time.monotonic() - started, 3)}
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(refusal, indent=2) + "\n", encoding="utf-8")
        say("REFUSED: the frozen-read control did not reproduce; no number reported")
        return

    emitter = harness.emitter_agreement()
    say(f"emitter agreement: {emitter['pairs']} pairs, max |abs difference| {emitter['max_abs_difference']:.3e}")
    if not emitter["agrees"]:
        raise SystemExit("the vectorised emitter disagrees with the scalar reference; nothing is decoded")

    scored = evaluate(census_boards, model)
    say(f"census decoded at {time.monotonic() - started:.1f} s")
    supported = [row for row in scored if row["truth_supported"]]
    unsupported = len(scored) - len(supported)
    replay_failures = sum(1 for row in supported if not row["replay_exact"])
    protocol_ok = (len(scored) == CONTROL_BOARDS and len(supported) == REACHABLE
                   and unsupported == UNSUPPORTED and fit_boards == expect_boards)
    interval = clustered(supported)
    census_summary = summary(supported)
    near = [row for row in supported if row["stage_displacement"] <= NEAR_CELLS]
    far = [row for row in supported if row["stage_displacement"] > NEAR_CELLS]
    split = {"near": {"boards": len(near),
                      "decoded_exact": sum(1 for row in near if row["decoded_exact"])},
             "far": {"boards": len(far),
                     "decoded_exact": sum(1 for row in far if row["decoded_exact"])}}
    verdict = decide(interval, replay_failures, protocol_ok, frozen["passed"])
    say(f"interval {interval['point']:.9f} [{interval['lower']:.9f}, {interval['upper']:.9f}] over "
        f"{interval['clusters']} states / {interval['boards']} boards; requirement {REQUIREMENT:.9f}")
    say(f"verdict {verdict}: {census_summary['decoded_exact']} of {census_summary['boards']} exact at "
        f"{census_summary['error']:.9f} ({interval['ratio_to_requirement']:.4f}x the requirement)")

    report = {
        "instrument": "exp111-admission", "card": CARD, "card_commit": card_commit,
        "replaces": "read103b-unadmitted (EXP-103b's fit population, unlicensed control)",
        "supersedes_question": "EXP-104's enlargement, re-scored here with a clustered interval",
        "seed": channel.SEED, "space": read.SPACE,
        "declared": {"fit_groups": note["fit_groups"], "views": list(VIEWS), "fit_boards": expect_boards,
                     "fit_cells": expect_cells, "census_groups": census_groups,
                     "requirement": REQUIREMENT,
                     "committed_decode": COMMITTED_DECODE,
                     "committed_decode_error": COMMITTED_DECODE_ERROR,
                     "reachable_boards": REACHABLE, "declared_ceiling": declared_ceiling,
                     "ceiling": {"wall_seconds": declared_ceiling, "memory_mib": 3072,
                                 "work_items": CONTROL_BOARDS},
                     "launch_declaration": {"wall_seconds": declared_ceiling, "memory_mib": 1792,
                                            "work_items": CONTROL_BOARDS,
                                            "note": "the card declared 3,072 MiB; the host's system-commit guard "
                                                    "refused that reservation while ~38 GB was committed "
                                                    "elsewhere, and 1,792 MiB was launched after the job's own "
                                                    "measured peak (1,474,457,600 B at r1) and the fit's smaller "
                                                    "micro-batch"},
                     "decoder": "EXP-082's committed exact support decode, imported unchanged",
                     "population": "the granted lattice; no alphabet and no candidate row is scored",
                     "interval": "cluster bootstrap over census states"},
        "separation": separation,
        "emitter_agreement": emitter,
        "frozen_read_control": frozen,
        "read": {"fit_seconds": note["fit_seconds"], "shards": note["shards"],
                 "micro_batch": note["micro_batch"], "census_seconds": census_seconds,
                 "census_note": "rendered once; features, labels and the replay decode are cached per board on "
                                 "disk and both the control and the treatment score from that cache",
                 "fit_note": "same full-batch Adam objective, seed, 2,000 steps and learning rate as the "
                              "committed channel, accumulated in exp104's own 262,144-row chunks, and run in "
                              "shards that checkpoint the net and Adam state because the whole fit costs "
                              "more than one job's declared ceiling on this host",
                 "features": str((CACHE / f"fit-{note['fit_groups']}.npz").relative_to(ROOT)).replace("\\", "/"),
                 "cache": cache_info},
        "census": census_summary,
        "split": split,
        "interval": interval,
        "complete_state": complete_state(),
        "admission": {"boards": len(scored), "reachable": len(supported),
                      "unsupported_truths": unsupported, "replay_failures": replay_failures,
                      "frozen_read_passed": frozen["passed"]},
        "boards": supported,
        "decision": {"verdict": verdict, "admitted": verdict == "exp111-admitted",
                     "point": interval["point"], "lower": interval["lower"], "upper": interval["upper"],
                     "requirement": REQUIREMENT, "covers_requirement": bool(
                         interval["lower"] <= REQUIREMENT <= interval["upper"]),
                     "ratio_to_requirement": interval["ratio_to_requirement"],
                     "rule": "admitted only when the clustered upper bound is at or below the requirement; "
                             "misses when the lower bound is above it; indeterminate otherwise"},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= declared_ceiling),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"report {path.as_posix()}")


def probe(fit_groups, output):
    started = time.monotonic()
    groups = list(read._split_groups("training"))[:fit_groups]
    fit_rich, _, cache_info = harness.enlarged_fit(CACHE / f"fit-{fit_groups}.npz", groups,
                                                  0, 0, strict=False, build_only=True)
    payload = {"instrument": "exp111-admission", "probe": "build-only", "fit_groups": fit_groups,
               "boards": int(len(fit_rich) // channel.CELLS), "cells": int(len(fit_rich)),
               "cache": str((CACHE / f"fit-{fit_groups}.npz").relative_to(ROOT)).replace("\\", "/"),
               "cache_dtype": cache_info["stored_dtype"], "cache_bytes": int(cache_info["bytes"]),
               "cache_mib": round(cache_info["bytes"] / 2 ** 20, 1),
               "seconds": round(time.monotonic() - started, 3)}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    say(f"probe: {payload['boards']} boards, {payload['cells']} cells, "
        f"{payload['cache_mib']} MiB {payload['cache_dtype']} at {payload['seconds']} s")
    say(f"probe report {Path(output).as_posix()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card-commit", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fit-groups", type=int, default=FIT_GROUPS)
    parser.add_argument("--census-groups", type=int, default=CENSUS_GROUPS)
    parser.add_argument("--expect-boards", type=int, default=0)
    parser.add_argument("--expect-cells", type=int, default=0)
    parser.add_argument("--declared-ceiling", type=int, default=2800)
    parser.add_argument("--phase", choices=("fit", "score"), default="score")
    parser.add_argument("--upto", type=int, default=0,
                        help="fit shard: stop after this step and checkpoint (0 = run to the last step)")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    require_bounded_job()
    if args.build_only:
        probe(args.fit_groups, args.output)
        return
    if args.expect_boards <= 0 or args.expect_cells <= 0:
        raise SystemExit("the population must be declared with --expect-boards/--expect-cells")
    if args.phase == "fit":
        fit_phase(args.fit_groups, args.census_groups, args.expect_boards, args.expect_cells,
                  args.upto or channel.MLP_STEPS)
        return
    score_phase(args.card_commit, args.output, args.census_groups, args.expect_boards,
                args.expect_cells, args.declared_ceiling)


if __name__ == "__main__":
    main()
