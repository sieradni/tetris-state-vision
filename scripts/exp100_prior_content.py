"""EXP-100: the decision reads *what* each candidate predicts, not how confidently it predicts it.

EXP-099 measured that the `|logit|`-magnitude decision collapses at `1,536` rows (`3` of `446`, `31` below
the stage) while the same set makes `283` boards reachable with `38` far, and its record names the next
signal: one that normalises for what the read predicts. This instrument scores every candidate by the
content of its predicted occupancy on the board's known cells, against one fixed vector measured on the
training split before the run - the per-cell mean of the reader's own fit labels - and chooses the smallest
mean absolute mismatch. No `|logit|` enters the decision, no threshold on confidence is applied, and no
candidate's prediction is compared with another candidate's prediction; the tie-break is the lower index,
identity first.

Three agreements are proven before any board is scored: the vectorised `class_displacements` against
EXP-094's scalar `displacement`, the cached read-out against the committed `apply_mlp`, and the prior's own
shape and range against the cached fit labels it is computed from.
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

NEAR_CELLS = 0.25
CENSUS_GROUPS = 200
WARM_GROUPS = 64
CONTROL_STAGE = 34
CONTROL_GRANTED = 301
CONTROL_BOARDS = 446
# Bars, from committed numbers only: the stage `34` and EXP-096's truth-chosen `195` for this alphabet.
STAGE = 34
TRUTH_CHOSEN = 195
HEADROOM = TRUTH_CHOSEN - STAGE                      # 161
CARRY_TOTAL = STAGE + int(np.ceil(0.5 * HEADROOM))    # 115
ORACLE_TOTAL = STAGE + int(np.ceil(0.75 * HEADROOM))  # 155
CARRY_NEAR = 34
CARRY_FAR = 10
PARTIAL_TOTAL = 70                                    # above EXP-098's measured 69-board ceiling
PRIOR_MEAN_LOW, PRIOR_MEAN_HIGH = 0.10, 0.20
POPULATION = ROOT / "runs" / "exp094" / "cache"
ALPHABET = ROOT / "runs" / "exp096" / "cache" / "alphabet.npz"
ARMS = ("stage", "content", "granted", "displacement")
SMOKE = {"census": 1, "warm": 1}


def say(message):
    print(message, flush=True)


def exact_from_counts(block):
    return block["false_positive"] == 0 and block["false_negative"] == 0


def row_vectors():
    with np.load(ALPHABET) as data:
        classes = np.asarray(data["classes_1535"], dtype=np.float64)
    assert np.allclose(classes[0], 0.0), "row 0 must be the identity"
    return classes.copy(), {"rows": int(len(classes)), "identity_class": 0,
                            "source": str(ALPHABET.relative_to(ROOT)).replace("\\", "/")}


def training_prior():
    """Per-cell occupancy frequency over the reader's own fit boards; training split only."""
    with np.load(POPULATION / "read.npz") as data:
        labels = np.asarray(data["fit_labels"], dtype=np.float64)
    boards = labels.size // channel.CELLS
    assert labels.size == boards * channel.CELLS, labels.shape
    prior = labels.reshape(boards, channel.CELLS).mean(axis=0)
    assert prior.shape == (channel.CELLS,), prior.shape
    # Cells the training split never occupies keep a prior of exactly `0.0` (the top rows of a tetris
    # stack), so the admitted range is `[0, 1)`; the card was corrected to this before any scored run.
    assert float(prior.min()) >= 0.0 and float(prior.max()) < 1.0, (prior.min(), prior.max())
    mean = float(prior.mean())
    assert PRIOR_MEAN_LOW < mean < PRIOR_MEAN_HIGH, mean
    return prior, {"boards": int(boards), "cells": int(channel.CELLS), "mean": round(mean, 6),
                   "min": round(float(prior.min()), 6), "max": round(float(prior.max()), 6),
                   "source": str((POPULATION / "read.npz").relative_to(ROOT)).replace("\\", "/"),
                   "split": "training (the reader's own fit labels)"}


def emitter_agreement(vectors):
    with np.load(POPULATION / "population.npz") as data:
        stages, truths = data["stage_fields"], data["truth_fields"]
    sample = np.linspace(0, len(vectors) - 1, 8, dtype=int)
    vectorised, scalar = [], []
    for board in range(0, len(stages), 257):
        stage = channel.Lattice(stages[board][0:2], stages[board][2:4], stages[board][4:6])
        truth = channel.Lattice(truths[board][0:2], truths[board][2:4], truths[board][4:6])
        unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
        vectorised.append(grid.class_displacements(stage, truth, vectors[sample]))
        for index in sample:
            scalar.append(base.displacement(grid.class_lattice(stage, vectors[index]), truth, unit))
    difference = float(np.max(np.abs(np.concatenate(vectorised) - np.asarray(scalar))))
    return {"pairs": int(len(scalar)), "max_abs_difference": difference,
            "agrees": bool(difference < 1e-9)}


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


def stage_score(card_commit, output, census_groups, warm_groups):
    import torch
    base.single_thread(torch)

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()
    with np.load(POPULATION / "read.npz") as data:
        model = channel.fit_mlp(data["fit_rich"], data["fit_labels"])
    refit_seconds = round(time.monotonic() - started, 3)
    say(f"read refit in {refit_seconds} s at {time.monotonic() - started:.1f} s")
    vectors, candidate_meta = row_vectors()
    prior, prior_meta = training_prior()
    say(f"prior: {prior_meta['boards']} fit boards, per-cell mean "
        f"{prior_meta['mean']:.6f}, range [{prior_meta['min']:.6f}, {prior_meta['max']:.6f}]")
    agreement = emitter_agreement(vectors)
    say(f"emitter agreement: {agreement['pairs']} pairs, max |difference| "
        f"{agreement['max_abs_difference']:.3e}")
    if not agreement["agrees"]:
        raise SystemExit("the vectorised emitter disagrees with the scalar reference; nothing is scored")
    readout = cached_readout(torch, model)

    unavailable = 0
    readout_check = {"pairs": 0, "max_abs_difference": None, "agrees": False}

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

    def evaluate(cases):
        nonlocal unavailable, readout_check
        blocks = {name: [] for name in ARMS}
        ceiling, rows = [], []
        for case, target in cases:
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = base.stage_or_none(pixels)
            if stage is None:
                unavailable += 1
                continue
            unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
            known = target["known"].reshape(-1).numpy().astype(bool)
            labels = target["occupied"].reshape(-1).numpy().astype(bool)
            prior_known = prior[known]
            logits_stage = channel.apply_mlp(model, channel.rich_features(pixels, stage))
            logits_granted = channel.apply_mlp(model, channel.rich_features(pixels, truth))
            mismatches, distances, exact, counts = [], [], [], []
            for index in range(len(vectors)):
                lattice = grid.class_lattice(stage, vectors[index])
                features = channel.rich_features(pixels, lattice)
                logits = readout(features)
                if index == 0 and readout_check["max_abs_difference"] is None:
                    difference = float(np.max(np.abs(logits - logits_stage)))
                    readout_check = {"pairs": int(len(logits)), "max_abs_difference": difference,
                                     "agrees": bool(difference < 1e-5)}
                    say(f"read-out agreement on the first board: {readout_check}")
                    if not readout_check["agrees"]:
                        raise SystemExit("the cached read-out disagrees with the committed one")
                block = channel.counts(logits, labels, known)
                predicted = (logits[known] > 0.0).astype(np.float64)
                mismatches.append(float(np.mean(np.abs(predicted - prior_known))))
                distances.append(base.displacement(lattice, truth, unit))
                exact.append(bool(exact_from_counts(block)))
                counts.append(block)
            best = float(np.min(mismatches))
            choice = int(np.argmax([-value for value in mismatches]))
            nearest = int(np.argmin(distances))
            blocks["stage"].append(channel.counts(logits_stage, labels, known))
            blocks["granted"].append(channel.counts(logits_granted, labels, known))
            blocks["content"].append(counts[choice])
            blocks["displacement"].append(counts[nearest])
            exact_indices = [index for index, flag in enumerate(exact) if flag]
            predicted_known = (counts[choice]["true_positive"] + counts[choice]["false_positive"])
            row = {"client": case.record.get("client"),
                   "case": case.record.get("sample_id") or case.record.get("name"),
                   "stage_displacement": round(base.displacement(stage, truth, unit), 6),
                   "rotation_deg": round(base.rotation_degrees(stage, truth), 6),
                   "content_choice": choice, "displacement_choice": nearest,
                   "chosen_mismatch": round(mismatches[choice], 6),
                   "best_mismatch": round(best, 6),
                   "tied_at_best": int(sum(1 for value in mismatches if abs(value - best) < 1e-12)),
                   "chosen_displacement": round(distances[choice], 6),
                   "nearest_displacement": round(distances[nearest], 6),
                   "chosen_predicted_fill": round(predicted_known / max(1, int(known.sum())), 6),
                   "truth_fill": round(float(labels[known].mean()), 6),
                   "prior_fill": round(float(prior_known.mean()), 6),
                   "exact_count": len(exact_indices),
                   "exact_choices_head": exact_indices[:8],
                   "arms": {"stage": bool(exact_from_counts(blocks["stage"][-1])),
                            "granted": bool(exact_from_counts(blocks["granted"][-1])),
                            "content": exact[choice], "displacement": exact[nearest]}}
            ceiling.append(bool(exact_indices))
            rows.append(row)
        return rows, blocks, ceiling

    census_rows, census_blocks, census_ceiling = evaluate(
        build("development", census_groups, "census"))
    say(f"census scored at {time.monotonic() - started:.1f} s")
    warm_rows, warm_blocks, _ = evaluate(build("training", warm_groups, "training-mix"))
    say(f"training-mix slice scored at {time.monotonic() - started:.1f} s")

    def summary(rows, blocks):
        out = {}
        clients = sorted({row["client"] for row in rows})
        for name in ARMS:
            exact = sum(1 for row in rows if row["arms"][name])
            if name == "stage":
                values = [row["stage_displacement"] for row in rows]
            elif name == "content":
                values = [row["chosen_displacement"] for row in rows]
            elif name == "displacement":
                values = [row["nearest_displacement"] for row in rows]
            else:
                values = [0.0 for _ in rows]
            out[name] = {"exact_boards": exact, "boards": len(rows),
                         "exact_rate": round(exact / len(rows), 6),
                         "error": round(channel.error_rate(channel.pool(blocks[name])), 6),
                         "mean_displacement": round(float(np.mean(values)), 6)}
            if name in ("stage", "content", "granted"):
                out[name]["by_client"] = {
                    client: {"boards": sum(1 for row in rows if row["client"] == client),
                             "exact_boards": sum(1 for row in rows
                                                 if row["client"] == client and row["arms"][name])}
                    for client in clients}
        return out

    census = summary(census_rows, census_blocks)
    warm = summary(warm_rows, warm_blocks)
    near = [row for row in census_rows if row["stage_displacement"] <= NEAR_CELLS]
    far = [row for row in census_rows if row["stage_displacement"] > NEAR_CELLS]
    split = {"near": {"boards": len(near)}, "far": {"boards": len(far)}}
    for name in ARMS:
        split["near"][name] = sum(1 for row in near if row["arms"][name])
        split["far"][name] = sum(1 for row in far if row["arms"][name])

    set_ceiling = sum(1 for flag in census_ceiling if flag)
    ceiling = {
        "boards_with_an_exact_candidate": set_ceiling,
        "boards": len(census_ceiling),
        "share": round(set_ceiling / len(census_ceiling), 6),
        "chosen_is_displacement_choice": round(
            sum(1 for row in census_rows if row["content_choice"] == row["displacement_choice"])
            / len(census_rows), 6),
        "chosen_is_exact_choice": round(
            sum(1 for row in census_rows if row["arms"]["content"]) / len(census_rows), 6),
        "chosen_identity": sum(1 for row in census_rows if row["content_choice"] == 0),
        "boards_with_two_or_more_exact": sum(1 for row in census_rows if row["exact_count"] > 1),
        "candidate_count": len(vectors),
        "mean_tied_at_best": round(float(np.mean([row["tied_at_best"] for row in census_rows])), 3),
        "max_tied_at_best": max(row["tied_at_best"] for row in census_rows),
        "mean_predicted_fill": round(float(np.mean([row["chosen_predicted_fill"]
                                                    for row in census_rows])), 6),
        "mean_truth_fill": round(float(np.mean([row["truth_fill"] for row in census_rows])), 6),
        "mean_prior_fill": round(float(np.mean([row["prior_fill"] for row in census_rows])), 6),
    }
    if len(census_ceiling) == CONTROL_BOARDS and set_ceiling < TRUTH_CHOSEN:
        raise SystemExit(f"the alphabet's own ceiling {set_ceiling} is below EXP-096's truth-chosen "
                         f"{TRUTH_CHOSEN}; the cached alphabet changed and nothing is scored")

    reproduced = (census["stage"]["exact_boards"] == CONTROL_STAGE
                  and census["granted"]["exact_boards"] == CONTROL_GRANTED
                  and len(census_rows) == CONTROL_BOARDS)
    total = census["content"]["exact_boards"]
    reaches_oracle = (total >= ORACLE_TOTAL and split["near"]["content"] >= CARRY_NEAR
                      and split["far"]["content"] >= CARRY_FAR)
    carries = (total >= CARRY_TOTAL and split["near"]["content"] >= CARRY_NEAR
               and split["far"]["content"] >= CARRY_FAR)
    if not reproduced:
        verdict = "control-diverges"
    elif reaches_oracle:
        verdict = "content-oracle"
    elif carries:
        verdict = "content-carries"
    elif total >= PARTIAL_TOTAL:
        verdict = "content-partial"
    else:
        verdict = "content-refused"

    report = {
        "instrument": "exp100-prior-content", "card": "EXP-100", "card_commit": card_commit,
        "replaces": "EXP-099", "seed": channel.SEED, "space": read.SPACE,
        "declared": {"candidates": len(vectors), "census_groups": census_groups,
                     "warm_groups": warm_groups, "near_cells": NEAR_CELLS,
                     "statistic": "mean absolute mismatch between the candidate's predicted occupancy "
                                  "on the known cells and the training-split per-cell occupancy prior",
                     "tie_break": "lower candidate index, identity first",
                     "carry": {"total": CARRY_TOTAL, "near": CARRY_NEAR, "far": CARRY_FAR},
                     "partial_total": PARTIAL_TOTAL, "oracle_total": ORACLE_TOTAL,
                     "headroom": HEADROOM, "truth_chosen": TRUTH_CHOSEN,
                     "candidate_source": "every row of EXP-096's 1,536-row alphabet, identity first"},
        "candidates": candidate_meta, "prior": prior_meta,
        "emitter_agreement": agreement, "readout_agreement": readout_check,
        "read": {"refit_seconds": refit_seconds,
                 "features": str((POPULATION / "read.npz").relative_to(ROOT)).replace("\\", "/")},
        "staged": {"execution": "one scoring pass, no fit; cached population, reader and fit labels",
                   "refit_seconds": refit_seconds,
                   "score_seconds": round(time.monotonic() - started, 3)},
        "control": {"reproduced": bool(reproduced), "stage": census["stage"]["exact_boards"],
                    "granted": census["granted"]["exact_boards"], "boards": len(census_rows),
                    "expected": {"stage": CONTROL_STAGE, "granted": CONTROL_GRANTED,
                                 "boards": CONTROL_BOARDS}},
        "census": census, "warm": warm, "split": split, "ceiling": ceiling,
        "decision": {"verdict": verdict, "total": total, "reaches_oracle": bool(reaches_oracle),
                     "gap_share": round((total - CONTROL_STAGE)
                                        / (CONTROL_GRANTED - CONTROL_STAGE), 6),
                     "ceiling_share": round(total / max(1, set_ceiling), 6),
                     "far_share": round(split["far"]["content"] / max(1, split["far"]["granted"]), 6),
                     "bar": {"total": CARRY_TOTAL, "near": CARRY_NEAR, "far": CARRY_FAR,
                             "partial": PARTIAL_TOTAL, "oracle": ORACLE_TOTAL,
                             "headroom": HEADROOM, "stage": STAGE,
                             "truth_chosen": TRUTH_CHOSEN}},
        "unavailable_boards": unavailable,
        "boards": census_rows, "warm_boards": warm_rows,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if reproduced else "void",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    say(json.dumps({"verdict": verdict,
                    "census": {name: census[name]["exact_boards"] for name in ARMS},
                    "split": split, "ceiling": ceiling, "decision": report["decision"],
                    "control": report["control"], "elapsed": report["elapsed_seconds"]}, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "exp100" / "report-r1.json")
    parser.add_argument("--card-commit", required=True)
    parser.add_argument("--smoke", action="store_true", help="a path check at tiny scale, not evidence")
    args = parser.parse_args(argv)
    require_bounded_job()
    census_groups, warm_groups = CENSUS_GROUPS, WARM_GROUPS
    if args.smoke:
        census_groups, warm_groups = SMOKE["census"], SMOKE["warm"]
    stage_score(args.card_commit, args.output, census_groups, warm_groups)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
