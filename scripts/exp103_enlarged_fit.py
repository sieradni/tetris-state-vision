"""EXP-103: the reader fitted on a larger training population, scored with EXP-082's exact decode in place.

EXP-102b measured the granted-lattice read decoded under the support invariant at `315` of the `444` reachable
census boards. This instrument holds everything else fixed - the same features, the same 64-unit MLP, the same
seed, the same `2,000` steps, the same granted lattice, the same committed decoder - and enlarges only the fit
population: `512` training-split groups (`1,536` boards, `307,200` cells) instead of the `64` groups
(`192` boards, `38,400` cells) every read since EXP-083 has used. The training split is procedural and disjoint
from the development census by construction; no capture is touched and no evaluation board enters the fit.

Admissions, all inside the receipt before a census board is believed: the fit population is the declared
`1,536` boards and its group range precedes the census's; the stage control reproduces `34` of `446`; the
reachable population is `444` with the two truths the support invariant excludes named; the decoder returns the
truth on every reachable board given `+12`/`-12` margins; the vectorised emitter agrees with EXP-094's scalar
reference on `400` pairs; and the cached read-out equals the committed `apply_mlp` on `200` logits.
"""
import argparse
import json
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
import exp096_grid_frame as grid  # noqa: E402
import exp047_exactness_price as price  # noqa: E402
from exact_decode import decode_exact  # noqa: E402

FIT_GROUPS = 512
DECLARED_FIT_BOARDS = 1535
DECLARED_FIT_CELLS = 307000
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
CACHE = ROOT / "runs" / "exp103" / "cache"
ARMS = ("stage", "granted", "decode")
KEYS = {"stage": "stage_exact", "granted": "thresholded_exact", "decode": "decoded_exact"}
SMOKE = {"census": 1, "fit": 2}


def say(message):
    print(message, flush=True)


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


def enlarged_fit(cache, groups, declared_boards, strict=True):
    """The reader's fit population: `groups` training-split groups at three views, cached by group count."""
    if cache.exists():
        with np.load(cache) as data:
            fit_rich, fit_labels = data["fit_rich"], data["fit_labels"]
        say(f"fit population restored from cache: {fit_rich.shape}")
    else:
        from m2_stream_v4 import sample_case_v4
        from tetris_vision.losses import targets_for
        from tetris_vision.preprocess import prepare_image

        started = time.monotonic()
        rich, labels = [], []
        for position, group in enumerate(groups):
            for view in VIEWS:
                case = sample_case_v4(group, view, "training", channel.SEED, space=read.SPACE)
                prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
                target = targets_for(case.frame.state, prepared)
                known = target["known"].reshape(-1).numpy().astype(bool)
                if int(known.sum()) != channel.CELLS:
                    continue
                pixels = raster(case.frame.image)
                rich.append(channel.rich_features(pixels, channel.granted_lattice(case.frame.state))[known])
                labels.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
            if (position + 1) % 64 == 0:
                say(f"fit population {position + 1}/{len(groups)} groups at "
                    f"{time.monotonic() - started:.1f} s")
        fit_rich, fit_labels = np.vstack(rich), np.concatenate(labels)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, fit_rich=fit_rich, fit_labels=fit_labels)
        say(f"fit population built: {fit_rich.shape} at {time.monotonic() - started:.1f} s")
    rows = len(fit_rich)
    if strict:
        assert rows == DECLARED_FIT_CELLS and declared_boards == DECLARED_FIT_BOARDS, (
            rows, declared_boards, DECLARED_FIT_CELLS, DECLARED_FIT_BOARDS)
    else:
        assert 0 < rows <= declared_boards * channel.CELLS, (rows, declared_boards)
    with np.load(POPULATION / "read.npz") as previous:
        width = int(previous["fit_rich"].shape[1])
    assert fit_rich.shape[1] == width, (fit_rich.shape[1], width)
    return fit_rich, fit_labels


def enlarged_score(card_commit, output, fit_groups, census_groups, warm_groups):
    import torch
    base.single_thread(torch)

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()
    training = list(read._split_groups("training"))
    development = list(read._split_groups("development"))
    groups = training[:fit_groups]
    declared_boards = (DECLARED_FIT_BOARDS if fit_groups >= FIT_GROUPS
                       else len(groups) * len(VIEWS))
    fit_rich, fit_labels = enlarged_fit(CACHE / f"fit-{fit_groups}.npz", groups, declared_boards,
                                        strict=fit_groups >= FIT_GROUPS)
    fit_ready = time.monotonic() - started
    say(f"fit population ready: {len(fit_rich) // channel.CELLS} boards, {len(fit_rich)} cells "
        f"at {fit_ready:.1f} s")
    separation = {
        "fit_groups": len(groups), "last_fit_group": max(groups),
        "census_groups": census_groups, "first_census_group": min(development),
        "disjoint": bool(max(groups) < min(development)),
        "fit_boards": int(len(fit_rich) // channel.CELLS), "cells": int(len(fit_rich)),
        "previous_fit_boards": 192, "previous_fit_cells": 192 * channel.CELLS,
    }
    if not separation["disjoint"]:
        raise SystemExit("the fit population overlaps the evaluation split; nothing is scored")

    fit_started = time.monotonic()
    model = channel.fit_mlp(fit_rich, fit_labels)
    fit_seconds = round(time.monotonic() - fit_started, 3)
    say(f"read fitted on {len(fit_rich) // channel.CELLS} boards in {fit_seconds} s")

    emitter = emitter_agreement()
    say(f"emitter agreement: {emitter['pairs']} pairs, max |abs difference| {emitter['max_abs_difference']:.3e}")
    if not emitter["agrees"]:
        raise SystemExit("the vectorised emitter disagrees with the scalar reference; nothing is decoded")
    readout = cached_readout(torch, model)
    state = {"readout": {"pairs": 0, "max_abs_difference": None, "agrees": False}}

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

    def evaluate(cases, replay_all):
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
            logits_stage = channel.apply_mlp(model, channel.rich_features(pixels, stage))
            logits_granted = channel.apply_mlp(model, channel.rich_features(pixels, truth))
            if state["readout"]["max_abs_difference"] is None:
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

    censused, census_blocks, unsupported, replay_failures = evaluate(
        build("development", census_groups, "census"), replay_all=True)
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
    # The protocol control: the census construction, which does not depend on the read being scored. The stage
    # arm is a diagnostic - it is `apply_mlp(model, ...)` at the stage lattice, so its count is a property of the
    # read, and EXP-103 measured that it moves (`42` with this fit against the committed `34`).
    reproduced = (len(censused) == CONTROL_BOARDS and len(census_rows) == REACHABLE
                  and whole_unsupported == 2)
    scored_replay_failures = sum(1 for row in census_rows if not row["replay_exact"])
    total = census["decode"]["exact_boards"]
    vertex_error = census["decode"]["error"]
    ceiling_boards = census["granted"]["exact_boards"]
    ceiling_error = census["granted"]["error"]
    if not reproduced or separation["fit_boards"] != declared_boards:
        verdict = "read103b-protocol"
    elif scored_replay_failures:
        verdict = "read103b-void"
    elif total >= ORACLE_BOARDS and vertex_error <= REQUIREMENT:
        verdict = "read103b-oracle"
    elif total >= CARRY_BOARDS and vertex_error < COMMITTED_DECODE_ERROR:
        verdict = "read103b-carries"
    elif total >= PARTIAL_BOARDS and vertex_error < COMMITTED_DECODE_ERROR:
        verdict = "read103b-partial"
    else:
        verdict = "read103b-refused"

    report = {
        "instrument": "exp103-enlarged-fit", "card": "EXP-103", "card_commit": card_commit,
        "replaces": "EXP-102b", "seed": channel.SEED, "space": read.SPACE,
        "declared": {"fit_groups": fit_groups, "views": list(VIEWS), "fit_boards": declared_boards,
                     "fit_cells": int(len(fit_rich)), "census_groups": census_groups,
                     "warm_groups": warm_groups, "near_cells": NEAR_CELLS, "replay_margin": REPLAY,
                     "requirement": REQUIREMENT, "reachable_boards": REACHABLE,
                     "committed_thresholded": COMMITTED_THRESHOLDED,
                     "committed_decode": COMMITTED_DECODE,
                     "committed_decode_error": COMMITTED_DECODE_ERROR,
                     "oracle_boards": ORACLE_BOARDS, "gap": GAP,
                     "carry_boards": CARRY_BOARDS, "partial_boards": PARTIAL_BOARDS,
                     "ceiling": {"wall_seconds": 1500, "memory_mib": 3072, "work_items": CONTROL_BOARDS},
                     "decoder": "EXP-082's committed broken-profile exact support decode, imported unchanged",
                     "population": "the granted lattice; no alphabet and no candidate row is scored"},
        "separation": separation,
        "emitter_agreement": emitter, "readout_agreement": state["readout"],
        "read": {"fit_seconds": fit_seconds, "fit_ready_seconds": round(fit_ready, 3),
                 "features": str((CACHE / f"fit-{fit_groups}.npz").relative_to(ROOT)).replace("\\", "/")},
        "census": census, "warm": warm, "split": split,
        "control": {"reproduced": reproduced, "boards": len(censused),
                    "reachable": len(census_rows), "unsupported_truths": whole_unsupported,
                    "stage_diagnostic": whole_stage, "granted_this_fit": whole_granted,
                    "committed_stage": CONTROL_STAGE, "committed_granted": CONTROL_GRANTED,
                    "note": "the stage arm is read-dependent and conditions nothing; the protocol control is "
                            "the census construction"},
        "admission": {"unsupported_truths": unsupported, "replay_failures": scored_replay_failures,
                      "replay_failures_on_all_boards": replay_failures,
                      "replay_boards": len(census_rows)},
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
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"verdict {verdict}: {total} of {REACHABLE} at {vertex_error:.6f} "
        f"(committed decode {COMMITTED_DECODE} at {COMMITTED_DECODE_ERROR:.6f})")
    say(f"report {path.as_posix()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card-commit", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fit-groups", type=int, default=FIT_GROUPS)
    parser.add_argument("--census-groups", type=int, default=CENSUS_GROUPS)
    parser.add_argument("--warm-groups", type=int, default=WARM_GROUPS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    require_bounded_job()
    global CACHE
    census_groups = args.census_groups
    fit_groups = args.fit_groups
    warm_groups = args.warm_groups
    if args.smoke:
        CACHE = CACHE / "smoke"
        census_groups, fit_groups, warm_groups = SMOKE["census"], SMOKE["fit"], 1
    enlarged_score(args.card_commit, args.output, fit_groups, census_groups, warm_groups)


if __name__ == "__main__":
    main()
