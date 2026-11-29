"""EXP-104: the reader fitted on 2,048 training-split groups, with the frozen-read control inside the run.

EXP-103b measured the enlarged read at `398` of `444` at `0.000968` against the committed decode's `315` at
`0.003502`, but under a control chosen after that number was known, so the record carries it as
`read103b-unadmitted`. This instrument changes one variable - the fit population - and adds the control the
ruling request priced: before the treatment model is scored, the committed `192`-board read is refitted inside the
run from `runs/exp094/cache/read.npz` and must read `34` stage and `301` of `446` granted. A mismatch is a
refusal recorded as the result, never a number.

The population is declared rather than inferred: `--expect-boards` / `--expect-cells` carry the counts the
`--build-only` probe measured on the same cache, and the fit refuses a population that disagrees with them.
Features are cached as `float32` (about `740.6` MiB at the `2,048`-group cap) and cast to `float64` for the fit,
so the cache sits inside the retained-bytes line the ruling names.
"""
import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
from pixel_ceiling import raster  # noqa: E402
import reader_trial_read as read  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402
import exp094_frame_regression as base  # noqa: E402
import exp096_grid_frame as grid  # noqa: E402
import exp047_exactness_price as price  # noqa: E402
from exact_decode import decode_exact  # noqa: E402

FIT_GROUPS = 512
EXPECTED_BOARDS = 1535
EXPECTED_CELLS = 307000
VIEWS = (0, 1, 2)
CENSUS_GROUPS = 200
WARM_GROUPS = 64
CONTROL_STAGE = 34
CONTROL_GRANTED = 301
CONTROL_BOARDS = 446
REACHABLE = 444
COMMITTED_THRESHOLDED = 300
COMMITTED_DECODE = 315
COMMITTED_DECODE_ERROR = 0.003502
REPLAY = 12.0
EMITTER_PAIRS = 400
EMITTER_BOARDS = 50
EMITTER_ROWS = 8
NEAR_CELLS = 0.25
REQUIREMENT = 0.000871
ORACLE_BOARDS = REACHABLE - int(np.floor(REQUIREMENT * REACHABLE * channel.CELLS))
GAP = ORACLE_BOARDS - COMMITTED_DECODE
CARRY_BOARDS = COMMITTED_DECODE + int(np.ceil(0.5 * GAP))
PARTIAL_BOARDS = COMMITTED_DECODE + int(np.ceil(0.10 * GAP))
POPULATION = ROOT / "runs" / "exp094" / "cache"
ALPHABET = ROOT / "runs" / "exp096" / "cache" / "alphabet.npz"
CACHE = ROOT / "runs" / "exp104" / "cache"
ARMS = ("stage", "granted", "decode")
KEYS = {"stage": "stage_exact", "granted": "thresholded_exact", "decode": "decoded_exact"}
SMOKE = {"census": 1, "fit": 2}


def say(message):
    print(message, flush=True)


# The fit's rate line prints every quarter of a `1,000`-step schedule and every eighth of the `2,000`-step one, so
# a `--wall-seconds` can be checked against measured progress inside the stage (V-318).
FIT_PROGRESS_EVERY = 250


def exact_from_counts(block):
    return block["false_positive"] == 0 and block["false_negative"] == 0


def margin_of(logits, known):
    return [float(value) if cell else 0.0 for cell, value in zip(known, logits)]


def emitter_agreement():
    """The vectorised displacement emitter against EXP-094's scalar reference on `400` pairs."""
    with np.load(ALPHABET) as data:
        vectors = np.asarray(data["classes_1535"], dtype=np.float64)
    with np.load(POPULATION / "population.npz") as data:
        stages, truths = data["stage_fields"], data["truth_fields"]
    sample = np.linspace(0, len(vectors) - 1, EMITTER_ROWS, dtype=int)
    pairs, worst = 0, 0.0
    for board in range(0, len(stages), max(1, len(stages) // EMITTER_BOARDS)):
        if pairs >= EMITTER_PAIRS:
            break
        stage = channel.Lattice(stages[board][0:2], stages[board][2:4], stages[board][4:6])
        truth = channel.Lattice(truths[board][0:2], truths[board][2:4], truths[board][4:6])
        unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
        vectorised = grid.class_displacements(stage, truth, vectors[sample])
        for position, index in enumerate(sample):
            scalar = base.displacement(grid.class_lattice(stage, vectors[index]), truth, unit)
            worst = max(worst, abs(float(vectorised[position]) - float(scalar)))
            pairs += 1
    return {"pairs": int(pairs), "required_pairs": EMITTER_PAIRS, "max_abs_difference": worst,
            "agrees": bool(pairs >= EMITTER_PAIRS and worst < 1e-9)}


def cached_readout(torch, model):
    net = torch.nn.Sequential(torch.nn.Linear(len(model["mean"]), channel.MLP_HIDDEN),
                              torch.nn.GELU(), torch.nn.Linear(channel.MLP_HIDDEN, 1))
    net.load_state_dict(model["state"])
    net.eval()

    def evaluate(features):
        matrix = np.clip((np.asarray(features, dtype=np.float64) - model["mean"]) / model["scale"],
                         -channel.CLIP, channel.CLIP)
        with torch.no_grad():
            return net(torch.tensor(matrix, dtype=torch.float32))[:, 0].numpy()

    return evaluate


def _build_shard(shard, groups):
    """One chunk of the population, accumulated as float32 so a large build fits the declared memory."""
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    rich, labels = [], []
    for group in groups:
        for view in VIEWS:
            case = sample_case_v4(group, view, "training", channel.SEED, space=read.SPACE)
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != channel.CELLS:
                continue
            pixels = raster(case.frame.image)
            rich.append(channel.rich_features(pixels, channel.granted_lattice(case.frame.state))[known]
                        .astype(np.float32))
            labels.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
    shard.parent.mkdir(parents=True, exist_ok=True)
    np.savez(shard, fit_rich=np.vstack(rich), fit_labels=np.concatenate(labels))


class _BuiltShape:
    """Shape-only stand-in for the merged population in a build-only probe."""

    def __init__(self, shape):
        self.shape = shape

    def __len__(self):
        return int(self.shape[0])


def _build_population(cache, groups, shard_groups, load=True):
    """Chunked, resumable build: each shard is written before the next group starts."""
    shards = cache.with_suffix("") / "shards"
    started = time.monotonic()
    for start in range(0, len(groups), shard_groups):
        shard = shards / f"shard-{start:06d}.npz"
        if shard.exists():
            continue
        _build_shard(shard, groups[start:start + shard_groups])
        say(f"fit population {min(start + shard_groups, len(groups))}/{len(groups)} groups at "
            f"{time.monotonic() - started:.1f} s")
    parts = sorted(shards.glob("shard-*.npz"))
    rows = 0
    for part in parts:
        with np.load(part) as data:
            rows += len(data["fit_rich"])
    # Merge through a disk-backed memmap, so the merge never holds the population in private commit.
    staging = cache.with_suffix(".merge.npy")
    merged = np.lib.format.open_memmap(staging, mode="w+", dtype=np.float32, shape=(rows, 158))
    labels = np.empty(rows, dtype=bool)
    position = 0
    for part in parts:
        with np.load(part) as data:
            chunk = data["fit_rich"]
            merged[position:position + len(chunk)] = chunk
            labels[position:position + len(chunk)] = data["fit_labels"]
            position += len(chunk)
    merged.flush()
    del merged
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, fit_rich=np.load(staging, mmap_mode="r"), fit_labels=labels)
    staging.unlink()
    for part in parts:
        part.unlink()
    shards.rmdir()
    if not load:
        say(f"fit population built: ({rows}, 158) at {time.monotonic() - started:.1f} s, cached as float32")
        return _BuiltShape((rows, 158)), labels
    with np.load(cache) as data:
        rich = np.asarray(data["fit_rich"], dtype=np.float32)
    say(f"fit population built: {rich.shape} at {time.monotonic() - started:.1f} s, cached as float32")
    return rich, labels


def _cached_header(cache):
    """Shape and dtype of the cached population without reading its rows."""
    with zipfile.ZipFile(cache) as archive:
        with archive.open("fit_rich.npy") as handle:
            version = np.lib.format.read_magic(handle)
            reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                      else np.lib.format.read_array_header_2_0)
            shape, _, dtype = reader(handle)
    return tuple(int(part) for part in shape), str(dtype)


def enlarged_fit(cache, groups, expected_boards, expected_cells, strict=True, build_only=False,
                 shard_groups=64):
    """`groups` training-split groups at three views, cached as float32 and fitted in place."""
    stored_dtype = None
    fit_labels = None
    if cache.exists() and build_only:
        shape, stored_dtype = _cached_header(cache)
        fit_rich = _BuiltShape(shape)
        say(f"fit population restored from cache header: {shape} ({stored_dtype} stored)")
    elif cache.exists():
        with np.load(cache) as data:
            stored = data["fit_rich"]
            stored_dtype = str(stored.dtype)
            fit_rich = np.asarray(stored, dtype=np.float32)
            fit_labels = np.asarray(data["fit_labels"], dtype=bool)
        say(f"fit population restored from cache: {fit_rich.shape} ({stored_dtype} stored)")
    else:
        rich, labels = _build_population(cache, groups, shard_groups, load=not build_only)
        stored_dtype = "float32"
        fit_rich = rich if build_only else np.asarray(rich, dtype=np.float32)
        fit_labels = labels
    rows, boards = len(fit_rich), len(fit_rich) // channel.CELLS
    if strict:
        assert rows == expected_cells and boards == expected_boards, (
            rows, boards, expected_cells, expected_boards)
    else:
        assert rows > 0, rows
        if expected_boards > 0:
            assert rows <= expected_boards * channel.CELLS, (rows, expected_boards)
    with np.load(POPULATION / "read.npz") as previous:
        width = int(previous["fit_rich"].shape[1])
    assert fit_rich.shape[1] == width, (fit_rich.shape[1], width)
    return fit_rich, fit_labels, {"stored_dtype": stored_dtype, "bytes": cache.stat().st_size if cache.exists() else 0}


def frozen_read_control(cases, evaluate_committed):
    """Refit the committed `192`-board read and require its own controls before the treatment is scored."""
    with np.load(POPULATION / "read.npz") as committed:
        rich = np.asarray(committed["fit_rich"], dtype=np.float64)
        labels = np.asarray(committed["fit_labels"], dtype=bool)
    started = time.monotonic()
    committed_model = channel.fit_mlp(rich, labels)
    say(f"frozen-read control fitted on {len(rich) // channel.CELLS} boards in "
        f"{time.monotonic() - started:.1f} s")
    rows = evaluate_committed(cases, committed_model)
    stage = sum(1 for row in rows if row["stage_exact"])
    granted = sum(1 for row in rows if row["thresholded_exact"])
    control = {"boards": len(rows), "required_boards": CONTROL_BOARDS,
               "stage_exact": stage, "required_stage": CONTROL_STAGE,
               "granted_exact": granted, "required_granted": CONTROL_GRANTED,
               "seconds": round(time.monotonic() - started, 3),
               "passed": bool(len(rows) == CONTROL_BOARDS and stage == CONTROL_STAGE
                              and granted == CONTROL_GRANTED),
               "note": "the committed 192-board read is refitted inside the run; a mismatch refuses the "
                       "treatment rather than reporting a number"}
    say(f"frozen-read control: stage {stage}/{CONTROL_BOARDS} (required {CONTROL_STAGE}), granted "
        f"{granted}/{CONTROL_BOARDS} (required {CONTROL_GRANTED}) -> "
        f"{'passed' if control['passed'] else 'REFUSED'}")
    return control


def _fit_float32(rich, labels):
    """The same MLP, seed, steps and optimizer as `channel.fit_mlp`, fitted on the float32 cache.

    Moment accumulation is chunked in float64 over the stored float32 values, so the standardisation matches
    `channel.standardize` to rounding and the training tensors never exceed one float32 copy of the population.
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
    # Standardise in place and hand the same buffer to torch, so the run holds one copy of the population.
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
    # Full-batch Adam, accumulated over micro-batches: the objective is the mean over the whole population, but
    # one chunk of activations is alive at a time, so the fit stays inside a small commit reservation.
    batch = 262144
    fit_started = time.monotonic()
    for step in range(1, channel.MLP_STEPS + 1):
        optimizer.zero_grad()
        for start in range(0, count, batch):
            stop = min(start + batch, count)
            value = loss(net(x[start:stop]), y[start:stop])
            (value * ((stop - start) / count)).backward()
        optimizer.step()
        # V-318: a ceiling has to be checkable against a measured rate while the stage runs, not only against the
        # price written before it. The line is the instrument, so it prints at a fixed boundary rather than at a
        # wall-clock deadline that a slower machine would never reach in the same place.
        if step % FIT_PROGRESS_EVERY == 0:
            rate = (time.monotonic() - fit_started) / step
            say(f"fit step {step}/{channel.MLP_STEPS} at {rate:.6f} s/step, "
                f"{rate * channel.MLP_STEPS:.1f} s projected for the fit")
    net.eval()
    return {"mean": mean, "scale": scale,
            "state": {name: tensor.detach().clone() for name, tensor in net.state_dict().items()}}


def enlarged_score(card_commit, output, fit_groups, census_groups, warm_groups,
                   expect_boards, expect_cells, declared_ceiling):
    import torch
    base.single_thread(torch)

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()
    training = list(read._split_groups("training"))
    development = list(read._split_groups("development"))
    groups = training[:fit_groups]
    strict = bool(expect_boards > 0 and expect_cells > 0)
    declared_boards = expect_boards if strict else len(groups) * len(VIEWS)
    fit_rich, fit_labels, cache_info = enlarged_fit(
        CACHE / f"fit-{fit_groups}.npz", groups, expect_boards, expect_cells, strict=strict)
    fit_ready = time.monotonic() - started
    say(f"fit population ready: {len(fit_rich) // channel.CELLS} boards, {len(fit_rich)} cells "
        f"at {fit_ready:.1f} s ({cache_info['stored_dtype']} cache, {cache_info['bytes']} B)")
    separation = {
        "fit_groups": len(groups), "last_fit_group": max(groups),
        "census_groups": census_groups, "first_census_group": min(development),
        "disjoint": bool(max(groups) < min(development)),
        "fit_boards": int(len(fit_rich) // channel.CELLS), "cells": int(len(fit_rich)),
        "previous_fit_boards": 192, "previous_fit_cells": 192 * channel.CELLS,
    }
    if not separation["disjoint"]:
        raise SystemExit("the fit population overlaps the evaluation split; nothing is scored")

    state = {"readout": {"pairs": 0, "max_abs_difference": None, "agrees": False}}
    model = None

    def build(split, groups_limit, description):
        cases = []
        split_groups = list(read._split_groups(split))
        chosen = (split_groups[:groups_limit] if split == "development"
                  else split_groups[-groups_limit:])
        for group in chosen:
            for view in VIEWS:
                case = sample_case_v4(group, view, split, channel.SEED, space=read.SPACE)
                prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
                target = targets_for(case.frame.state, prepared)
                known = target["known"].reshape(-1).numpy().astype(bool)
                if int(known.sum()) == channel.CELLS:
                    cases.append((case, target))
        say(f"{description} population {len(cases)} boards at {time.monotonic() - started:.1f} s")
        return cases

    def evaluate(cases, replay_all, model_used=None):
        active = model if model_used is None else model_used
        blocks = {name: [] for name in ARMS}
        rows, unsupported, replay_failures = [], 0, 0
        for case, target in cases:
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = base.stage_or_none(pixels)
            if stage is None:
                raise SystemExit("the stage refused a census board; the control cannot reproduce")
            unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
            known = target["known"].reshape(-1).numpy().astype(bool)
            labels = target["occupied"].reshape(-1).numpy().astype(bool)
            logits_stage = channel.apply_mlp(active, channel.rich_features(pixels, stage))
            logits_granted = channel.apply_mlp(active, channel.rich_features(pixels, truth))
            if model_used is None and state["readout"]["max_abs_difference"] is None:
                difference = float(np.max(np.abs(readout(channel.rich_features(pixels, truth))
                                                 - logits_granted)))
                state["readout"] = {"pairs": int(channel.CELLS), "max_abs_difference": difference,
                                    "agrees": bool(difference < 1e-5)}
                say(f"read-out agreement: {state['readout']}")
                if not state["readout"]["agrees"]:
                    raise SystemExit("the cached read-out disagrees with the committed one")
            margin = margin_of(logits_granted, known)
            thresholded = np.asarray(logits_granted > 0.0, dtype=bool)
            supported = bool(price.supported(list(labels)))
            unsupported += int(not supported)
            truth_margin = [REPLAY if (cell and label) else (-REPLAY if cell else 0.0)
                            for cell, label in zip(known, labels)]
            _, replay_board, _, _ = decode_exact(truth_margin)
            replay_exact = bool(np.array_equal(np.asarray(replay_board, dtype=bool) & known, labels & known))
            replay_failures += int(replay_all and not replay_exact)
            _, decoded, descent, _ = decode_exact(margin)
            decoded = np.asarray(decoded, dtype=bool)
            blocks["stage"].append(channel.counts(logits_stage, labels, known))
            blocks["granted"].append(channel.counts(logits_granted, labels, known))
            blocks["decode"].append(channel.counts(decoded.astype(np.float64), labels, known))
            wrong_before = int(np.sum((thresholded != labels) & known))
            wrong_after = int(np.sum((decoded != labels) & known))
            rows.append({"client": case.record.get("client"),
                         "case": case.record.get("sample_id") or case.record.get("name"),
                         "stage_displacement": round(base.displacement(stage, truth, unit), 6),
                         "truth_supported": supported, "replay_exact": replay_exact,
                         "thresholded_exact": bool(exact_from_counts(blocks["granted"][-1])),
                         "decoded_exact": bool(exact_from_counts(blocks["decode"][-1])),
                         "stage_exact": bool(exact_from_counts(blocks["stage"][-1])),
                         "wrong_before": wrong_before, "wrong_after": wrong_after,
                         "changed_cells": int(np.sum(decoded != thresholded)),
                         "descent_equals_decode": bool(np.array_equal(
                             np.asarray(descent, dtype=bool), decoded))})
        return rows, blocks, unsupported, replay_failures

    census_cases = build("development", census_groups, "census")
    frozen = frozen_read_control(
        census_cases, lambda cases, committed: evaluate(cases, False, model_used=committed)[0])
    if not frozen["passed"]:
        refusal = {
            "instrument": "exp104-enlarged-fit", "card": "EXP-104", "card_commit": card_commit,
            "seed": channel.SEED, "space": read.SPACE,
            "declared": {"fit_groups": fit_groups, "views": list(VIEWS),
                         "expected_boards": expect_boards, "expected_cells": expect_cells,
                         "census_groups": census_groups, "declared_ceiling": declared_ceiling},
            "separation": separation, "cache": cache_info,
            "frozen_read_control": frozen,
            "decision": {"verdict": "exp104-frozen-read-refusal"},
            "refusal": "the frozen-read control did not reproduce; no treatment number is reported",
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(refusal, indent=2) + "\n", encoding="utf-8")
        say(f"REFUSED: frozen-read control {frozen['stage_exact']}/{frozen['required_stage']} stage, "
            f"{frozen['granted_exact']}/{frozen['required_granted']} granted; no number reported")
        say(f"report {path.as_posix()}")
        return

    fit_started = time.monotonic()
    fit_cells = int(len(fit_rich))
    model = _fit_float32(fit_rich, fit_labels)
    del fit_rich, fit_labels
    fit_seconds = round(time.monotonic() - fit_started, 3)
    say(f"read fitted on {fit_cells // channel.CELLS} boards in {fit_seconds} s")

    emitter = emitter_agreement()
    say(f"emitter agreement: {emitter['pairs']} pairs, max |abs difference| {emitter['max_abs_difference']:.3e}")
    if not emitter["agrees"]:
        raise SystemExit("the vectorised emitter disagrees with the scalar reference; nothing is decoded")
    readout = cached_readout(torch, model)

    censused, census_blocks, unsupported, replay_failures = evaluate(census_cases, replay_all=True)
    say(f"census decoded at {time.monotonic() - started:.1f} s")
    warm_rows, warm_blocks, _, _ = evaluate(build("training", warm_groups, "training-mix"),
                                            replay_all=False)
    say(f"training-mix decoded at {time.monotonic() - started:.1f} s")

    def summary(rows, blocks):
        out = {}
        clients = sorted({row["client"] for row in rows})
        for name in ARMS:
            exact = sum(1 for row in rows if row[KEYS[name]])
            out[name] = {"exact_boards": exact, "boards": len(rows),
                         "exact_rate": round(exact / len(rows), 6),
                         "error": round(channel.error_rate(channel.pool(blocks[name])), 6),
                         "by_client": {client: {"boards": sum(1 for row in rows if row["client"] == client),
                                                "exact_boards": sum(1 for row in rows
                                                                    if row["client"] == client
                                                                    and row[KEYS[name]])}
                                       for client in clients}}
        return out

    keep = [index for index, row in enumerate(censused) if row["truth_supported"]]
    census_rows = [censused[index] for index in keep]
    census_blocks = {name: [census_blocks[name][index] for index in keep] for name in ARMS}
    census = summary(census_rows, census_blocks)
    warm = summary(warm_rows, warm_blocks)
    near = [row for row in census_rows if row["stage_displacement"] <= NEAR_CELLS]
    far = [row for row in census_rows if row["stage_displacement"] > NEAR_CELLS]
    split = {"near": {"boards": len(near)}, "far": {"boards": len(far)}}
    for name in ARMS:
        split["near"][name] = sum(1 for row in near if row[KEYS[name]])
        split["far"][name] = sum(1 for row in far if row[KEYS[name]])
    changed = sum(1 for row in census_rows if row["changed_cells"] > 0)
    fixed = sum(1 for row in census_rows if row["decoded_exact"] and not row["thresholded_exact"])
    broken = sum(1 for row in census_rows if row["thresholded_exact"] and not row["decoded_exact"])
    wrong_before = sum(row["wrong_before"] for row in census_rows)
    wrong_after = sum(row["wrong_after"] for row in census_rows)

    whole_stage = sum(1 for row in censused if row["stage_exact"])
    whole_granted = sum(1 for row in censused if row["thresholded_exact"])
    whole_unsupported = sum(1 for row in censused if not row["truth_supported"])
    reproduced = (len(censused) == CONTROL_BOARDS and len(census_rows) == REACHABLE
                  and whole_unsupported == 2)
    scored_replay_failures = sum(1 for row in census_rows if not row["replay_exact"])
    total = census["decode"]["exact_boards"]
    vertex_error = census["decode"]["error"]
    ceiling_boards = census["granted"]["exact_boards"]
    ceiling_error = census["granted"]["error"]
    if not reproduced or separation["fit_boards"] != declared_boards:
        verdict = "exp104-protocol"
    elif scored_replay_failures:
        verdict = "exp104-void"
    elif total >= ORACLE_BOARDS and vertex_error <= REQUIREMENT:
        verdict = "exp104-oracle"
    elif total >= CARRY_BOARDS and vertex_error < COMMITTED_DECODE_ERROR:
        verdict = "exp104-carries"
    elif total >= PARTIAL_BOARDS and vertex_error < COMMITTED_DECODE_ERROR:
        verdict = "exp104-partial"
    else:
        verdict = "exp104-refused"

    elapsed = round(time.monotonic() - started, 3)
    report = {
        "instrument": "exp104-enlarged-fit", "card": "EXP-104", "card_commit": card_commit,
        "replaces": "EXP-103b (read103b-unadmitted)", "seed": channel.SEED, "space": read.SPACE,
        "declared": {"fit_groups": fit_groups, "views": list(VIEWS), "fit_boards": declared_boards,
                     "expected_boards": expect_boards, "expected_cells": expect_cells,
                     "fit_cells": fit_cells, "census_groups": census_groups,
                     "warm_groups": warm_groups, "near_cells": NEAR_CELLS, "replay_margin": REPLAY,
                     "requirement": REQUIREMENT, "reachable_boards": REACHABLE,
                     "committed_thresholded": COMMITTED_THRESHOLDED,
                     "committed_decode": COMMITTED_DECODE,
                     "committed_decode_error": COMMITTED_DECODE_ERROR,
                     "oracle_boards": ORACLE_BOARDS, "gap": GAP,
                     "carry_boards": CARRY_BOARDS, "partial_boards": PARTIAL_BOARDS,
                     "cache_dtype": "float32",
                     "declared_ceiling": declared_ceiling,
                     "ceiling": {"wall_seconds": declared_ceiling, "memory_mib": 3072,
                                 "work_items": CONTROL_BOARDS},
                     "decoder": "EXP-082's committed broken-profile exact support decode, imported unchanged",
                     "population": "the granted lattice; no alphabet and no candidate row is scored"},
        "separation": separation,
        "emitter_agreement": emitter, "readout_agreement": state["readout"],
        "read": {"fit_seconds": fit_seconds, "fit_ready_seconds": round(fit_ready, 3),
                 "cache": cache_info,
                 "features": str((CACHE / f"fit-{fit_groups}.npz").relative_to(ROOT)).replace("\\", "/")},
        "census": census, "warm": warm, "split": split,
        "control": {"reproduced": reproduced, "boards": len(censused),
                    "reachable": len(census_rows), "unsupported_truths": whole_unsupported,
                    "stage_diagnostic": whole_stage, "granted_this_fit": whole_granted,
                    "committed_stage": CONTROL_STAGE, "committed_granted": CONTROL_GRANTED,
                    "frozen_read": frozen,
                    "note": "the stage arm is read-dependent and conditions nothing; the frozen-read control "
                            "and the census construction are the controls"},
        "admission": {"unsupported_truths": unsupported, "replay_failures": scored_replay_failures,
                      "replay_failures_on_all_boards": replay_failures,
                      "replay_boards": len(census_rows),
                      "frozen_read_passed": frozen["passed"]},
        "effect": {"boards_changed": changed, "fixed_boards": fixed, "broken_boards": broken,
                   "boards_where_descent_equals_decode": sum(1 for row in census_rows
                                                             if row["descent_equals_decode"]),
                   "total_wrong_before": wrong_before, "total_wrong_after": wrong_after,
                   "mean_wrong_before": round(wrong_before / len(census_rows), 6),
                   "mean_wrong_after": round(wrong_after / len(census_rows), 6)},
        "boards": census_rows,
        "decision": {"verdict": verdict, "total": total, "error": vertex_error,
                     "baseline_error": COMMITTED_DECODE_ERROR,
                     "ceiling_boards": ceiling_boards, "ceiling_error": ceiling_error,
                     "error_improved": bool(vertex_error < COMMITTED_DECODE_ERROR),
                     "gain_vs_committed_decode": total - COMMITTED_DECODE,
                     "gap_share": round((total - COMMITTED_DECODE) / GAP, 6),
                     "bar": {"baseline": COMMITTED_DECODE, "partial": PARTIAL_BOARDS,
                             "carry": CARRY_BOARDS, "oracle": ORACLE_BOARDS,
                             "requirement": REQUIREMENT, "boards": REACHABLE}},
        "elapsed_seconds": elapsed,
        "within_declared_ceiling": bool(elapsed <= declared_ceiling),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"verdict {verdict}: {total} of {REACHABLE} at {vertex_error:.6f} "
        f"(committed decode {COMMITTED_DECODE} at {COMMITTED_DECODE_ERROR:.6f})")
    say(f"report {path.as_posix()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card-commit", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fit-groups", type=int, default=FIT_GROUPS)
    parser.add_argument("--census-groups", type=int, default=CENSUS_GROUPS)
    parser.add_argument("--warm-groups", type=int, default=WARM_GROUPS)
    parser.add_argument("--expect-boards", type=int, default=None)
    parser.add_argument("--expect-cells", type=int, default=None)
    parser.add_argument("--declared-ceiling", type=int, default=3300)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    require_bounded_job()
    global CACHE
    census_groups = args.census_groups
    fit_groups = args.fit_groups
    warm_groups = args.warm_groups
    expect_boards = 0 if args.expect_boards is None else args.expect_boards
    expect_cells = 0 if args.expect_cells is None else args.expect_cells
    if args.smoke:
        CACHE = CACHE / "smoke"
        census_groups, fit_groups, warm_groups = SMOKE["census"], SMOKE["fit"], 1
        expect_boards, expect_cells = 0, 0
    if args.build_only:
        started = time.monotonic()
        groups = list(read._split_groups("training"))[:fit_groups]
        fit_rich, _, cache_info = enlarged_fit(CACHE / f"fit-{fit_groups}.npz", groups,
                                               expect_boards, expect_cells,
                                               strict=False, build_only=True)
        payload = {"instrument": "exp104-enlarged-fit", "probe": "build-only",
                   "fit_groups": fit_groups,
                   "boards": int(len(fit_rich) // channel.CELLS), "cells": int(len(fit_rich)),
                   "cache": str((CACHE / f"fit-{fit_groups}.npz").relative_to(ROOT)).replace("\\", "/"),
                   "cache_dtype": cache_info["stored_dtype"], "cache_bytes": int(cache_info["bytes"]),
                   "cache_mib": round(cache_info["bytes"] / 2 ** 20, 1),
                   "seconds": round(time.monotonic() - started, 3)}
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        say(f"probe: {payload['boards']} boards, {payload['cells']} cells, "
            f"{payload['cache_mib']} MiB {payload['cache_dtype']} at {payload['seconds']} s")
        say(f"report {path.as_posix()}")
        return
    if expect_boards <= 0 or expect_cells <= 0:
        raise SystemExit("the population must be declared with --expect-boards/--expect-cells; "
                         "nothing is scored")
    enlarged_score(args.card_commit, args.output, fit_groups, census_groups, warm_groups,
                   expect_boards, expect_cells, args.declared_ceiling)


if __name__ == "__main__":
    main()
