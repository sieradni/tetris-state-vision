"""EXP-102: decode the granted-lattice read under the support invariant instead of thresholding it.

The standing read thresholds its per-cell logits at zero. This instrument feeds the same logits, at the same
granted lattice, to EXP-082's committed broken-profile dynamic program and counts the boards the read then
gets exactly right - so the term that changes is the read's output rule, not any ranking of candidates. No
alphabet is loaded and no candidate row is scored.

Admissions, all inside this receipt before a decoded board is believed: the stage and thresholded-granted
controls reproduce, every census truth is supported, the decoder returns the truth on every board when given
`+12`/`-12` margins around it, the vectorised emitter agrees with EXP-094's scalar reference on `400` pairs,
and the cached read-out equals the committed `apply_mlp`.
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

NEAR_CELLS = 0.25
CENSUS_GROUPS = 200
WARM_GROUPS = 64
CONTROL_STAGE = 34
CONTROL_GRANTED = 301
CONTROL_BOARDS = 446
REPLAY = 12.0
EMITTER_PAIRS = 400
EMITTER_BOARDS = 50
EMITTER_ROWS = 8
REQUIREMENT = 0.000871
ORACLE_BOARDS = CONTROL_BOARDS - int(np.floor(REQUIREMENT * CONTROL_BOARDS * channel.CELLS))
GAP = ORACLE_BOARDS - CONTROL_GRANTED
CARRY_BOARDS = CONTROL_GRANTED + int(np.ceil(0.5 * GAP))
PARTIAL_BOARDS = CONTROL_GRANTED + int(np.ceil(0.10 * GAP))
POPULATION = ROOT / "runs" / "exp094" / "cache"
ALPHABET = ROOT / "runs" / "exp096" / "cache" / "alphabet.npz"
ARMS = ("stage", "granted", "decode")
SMOKE = {"census": 1, "warm": 1}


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


def support_score(card_commit, output, census_groups, warm_groups, reachable_only=False):
    import torch
    base.single_thread(torch)

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()
    with np.load(POPULATION / "read.npz") as read_data:
        model = channel.fit_mlp(read_data["fit_rich"], read_data["fit_labels"])
    refit_seconds = round(time.monotonic() - started, 3)
    say(f"read refit in {refit_seconds} s")
    emitter = emitter_agreement()
    say(f"emitter agreement: {emitter['pairs']} pairs, max |difference| {emitter['max_abs_difference']:.3e}")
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
            for view in (0, 1, 2):
                case = sample_case_v4(group, view, split, channel.SEED, space=read.SPACE)
                prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
                target = targets_for(case.frame.state, prepared)
                known = target["known"].reshape(-1).numpy().astype(bool)
                if int(known.sum()) == channel.CELLS:
                    cases.append((case, target))
        say(f"{description} population {len(cases)} boards at {time.monotonic() - started:.1f} s")
        return cases

    def evaluate(cases, replay_all):
        """Decode every census board; `reachable` later selects the ones a decode can represent."""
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

    census_rows, census_blocks, unsupported, replay_failures = evaluate(
        build("development", census_groups, "census"), replay_all=True)
    say(f"census decoded at {time.monotonic() - started:.1f} s")
    warm_rows, warm_blocks, _, _ = evaluate(build("training", warm_groups, "training-mix"), replay_all=False)
    say(f"training-mix decoded at {time.monotonic() - started:.1f} s")

    keys = {"stage": "stage_exact", "granted": "thresholded_exact", "decode": "decoded_exact"}

    def summary(rows, blocks):
        out = {}
        clients = sorted({row["client"] for row in rows})
        for name in ARMS:
            exact = sum(1 for row in rows if row[keys[name]])
            out[name] = {"exact_boards": exact, "boards": len(rows),
                         "exact_rate": round(exact / len(rows), 6),
                         "error": round(channel.error_rate(channel.pool(blocks[name])), 6),
                         "by_client": {client: {"boards": sum(1 for row in rows if row["client"] == client),
                                                "exact_boards": sum(1 for row in rows
                                                                    if row["client"] == client
                                                                    and row[keys[name]])}
                                       for client in clients}}
        return out

    censused = census_rows
    if reachable_only:
        keep = [index for index, row in enumerate(censused) if row["truth_supported"]]
        census_rows = [censused[index] for index in keep]
        census_blocks = {name: [census_blocks[name][index] for index in keep] for name in ARMS}
        scored_replay_failures = sum(1 for row in census_rows if not row["replay_exact"])
    else:
        scored_replay_failures = replay_failures
    census = summary(census_rows, census_blocks)
    warm = summary(warm_rows, warm_blocks)
    near = [row for row in census_rows if row["stage_displacement"] <= NEAR_CELLS]
    far = [row for row in census_rows if row["stage_displacement"] > NEAR_CELLS]
    split = {"near": {"boards": len(near)}, "far": {"boards": len(far)}}
    for name in ARMS:
        split["near"][name] = sum(1 for row in near if row[keys[name]])
        split["far"][name] = sum(1 for row in far if row[keys[name]])
    changed = sum(1 for row in census_rows if row["changed_cells"] > 0)
    fixed = sum(1 for row in census_rows if row["decoded_exact"] and not row["thresholded_exact"])
    broken = sum(1 for row in census_rows if row["thresholded_exact"] and not row["decoded_exact"])
    partial_only = sum(1 for row in census_rows if row["descent_equals_decode"])

    whole_stage = sum(1 for row in censused if row["stage_exact"])
    whole_granted = sum(1 for row in censused if row["thresholded_exact"])
    reproduced = (whole_stage == CONTROL_STAGE and whole_granted == CONTROL_GRANTED
                  and len(censused) == CONTROL_BOARDS)
    scored_boards = len(census_rows)
    total = census["decode"]["exact_boards"]
    baseline_boards = census["granted"]["exact_boards"]
    vertex_error = census["decode"]["error"]
    baseline_error = census["granted"]["error"]
    oracle_boards = scored_boards - int(np.floor(REQUIREMENT * scored_boards * channel.CELLS))
    board_gap = oracle_boards - baseline_boards
    carry_boards = baseline_boards + int(np.ceil(0.5 * board_gap))
    partial_boards = baseline_boards + int(np.ceil(0.10 * board_gap))
    if not reproduced:
        verdict = "control-diverges"
    elif scored_replay_failures or (unsupported and not reachable_only):
        verdict = "read-void"
    elif total >= oracle_boards and vertex_error <= REQUIREMENT:
        verdict = "read-oracle"
    elif total >= carry_boards and vertex_error < baseline_error:
        verdict = "read-carries"
    elif total >= partial_boards and vertex_error < baseline_error:
        verdict = "read-partial"
    else:
        verdict = "read-refused"

    report = {
        "instrument": "exp102-support-decode", "card": "EXP-102", "card_commit": card_commit,
        "replaces": "EXP-101", "seed": channel.SEED, "space": read.SPACE,
        "declared": {"census_groups": census_groups, "warm_groups": warm_groups,
                     "near_cells": NEAR_CELLS, "replay_margin": REPLAY,
                     "requirement": REQUIREMENT, "scored_boards": scored_boards,
                     "reachable_only": bool(reachable_only),
                     "oracle_boards": oracle_boards, "gap": board_gap,
                     "carry_boards": carry_boards, "partial_boards": partial_boards,
                     "baseline_boards": baseline_boards,
                     "decoder": "EXP-082's committed broken-profile exact support decode, imported unchanged",
                     "population": "the granted lattice only; no alphabet and no candidate row is scored"},
        "emitter_agreement": emitter, "readout_agreement": state["readout"],
        "read": {"refit_seconds": refit_seconds,
                 "features": str((POPULATION / "read.npz").relative_to(ROOT)).replace("\\", "/")},
        "staged": {"execution": "one decode pass, no fit", "refit_seconds": refit_seconds,
                   "score_seconds": round(time.monotonic() - started, 3)},
        "control": {"reproduced": bool(reproduced), "stage": census["stage"]["exact_boards"],
                    "granted": census["granted"]["exact_boards"], "boards": len(census_rows),
                    "expected": {"stage": CONTROL_STAGE, "granted": CONTROL_GRANTED,
                                 "boards": CONTROL_BOARDS}},
        "admission": {"unsupported_truths": unsupported,
                      "replay_failures": scored_replay_failures,
                      "replay_failures_on_all_boards": replay_failures,
                      "replay_boards": len(census_rows)},
        "census": census, "warm": warm, "split": split,
        "effect": {"boards_changed": changed, "fixed_boards": fixed, "broken_boards": broken,
                   "boards_where_descent_equals_decode": partial_only,
                   "mean_wrong_before": round(float(np.mean([row["wrong_before"] for row in census_rows])), 6),
                   "mean_wrong_after": round(float(np.mean([row["wrong_after"] for row in census_rows])), 6),
                   "total_wrong_before": sum(row["wrong_before"] for row in census_rows),
                   "total_wrong_after": sum(row["wrong_after"] for row in census_rows)},
        "decision": {"verdict": verdict, "total": total, "error": vertex_error,
                     "baseline_error": baseline_error,
                     "baseline_boards": baseline_boards,
                     "error_improved": bool(vertex_error < baseline_error),
                     "gap_share": round((total - baseline_boards) / max(1, board_gap), 6),
                     "bar": {"baseline": baseline_boards, "partial": partial_boards,
                             "carry": carry_boards, "oracle": oracle_boards,
                             "requirement": REQUIREMENT, "boards": scored_boards}},
        "boards": census_rows, "warm_boards": warm_rows,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if reproduced else "void",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    say(json.dumps({"verdict": verdict,
                    "census": {name: census[name]["exact_boards"] for name in ARMS},
                    "split": split, "effect": report["effect"], "decision": report["decision"],
                    "control": report["control"], "admission": report["admission"],
                    "elapsed": report["elapsed_seconds"]}, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "exp102" / "report-r1.json")
    parser.add_argument("--card-commit", required=True)
    parser.add_argument("--smoke", action="store_true", help="a path check at tiny scale, not evidence")
    parser.add_argument("--warm-groups", type=int, default=WARM_GROUPS,
                        help="the bounded training-mix diagnostic; the DECLARED cost control")
    parser.add_argument("--reachable", action="store_true",
                        help="score the arm, its bars and its split on the reachable population only")
    args = parser.parse_args(argv)
    require_bounded_job()
    census_groups, warm_groups = CENSUS_GROUPS, args.warm_groups
    if args.smoke:
        census_groups, warm_groups = SMOKE["census"], SMOKE["warm"]
    support_score(args.card_commit, args.output, census_groups, warm_groups,
                  reachable_only=args.reachable)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
