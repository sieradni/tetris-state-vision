"""EXP-099: the reader's confidence as the decision over every training lattice.

EXP-098 measured that the `64`-class alphabet's ceiling is `69` boards with `1` of `195` far boards
reachable, and that reading all `64` rows adds nothing to the eight most frequent ones - the medoids never
land on a far board's lattice. EXP-096 measured the ladder's top: `1,536` rows, identity plus every training
target, whose truth-chosen ceiling is `195` of `446`. This instrument reads every one of those rows on every
census board and chooses by the reader's mean `|logit|` over the board's known cells - the same statistic as
EXP-097 and EXP-098, unchanged - so the only thing that moves is coverage.

Two agreements are proven before any board is scored: the vectorised `class_displacements` against EXP-094's
scalar `displacement`, and the cached-module read-out against the committed `apply_mlp`. The second exists
because `apply_mlp` rebuilds a module per call; the cached path evaluates identical weights, which the
pricing probe measured as an exact match, and this run re-proves it on its own board rather than trusting
the probe.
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
# Bars, all from committed numbers: the stage `34`, EXP-096's truth-chosen `195` for this alphabet, and
# EXP-098's measured `69`-board ceiling for the `64`-row subset.
STAGE = 34
TRUTH_CHOSEN = 195
NARROW_CEILING = 69
HEADROOM = TRUTH_CHOSEN - STAGE                    # 161
CARRY_TOTAL = STAGE + int(np.ceil(0.5 * HEADROOM))   # 115: half the committed headroom
ORACLE_TOTAL = STAGE + int(np.ceil(0.75 * HEADROOM))  # 155: three quarters of it
CARRY_NEAR = 34
CARRY_FAR = 10
PARTIAL_TOTAL = NARROW_CEILING + 1                    # 70: above the narrower alphabet's whole ceiling
POPULATION = ROOT / "runs" / "exp094" / "cache"
ALPHABET = ROOT / "runs" / "exp096" / "cache" / "alphabet.npz"
ARMS = ("stage", "margin", "granted", "displacement")
SMOKE = {"census": 1, "warm": 1}


def say(message):
    print(message, flush=True)


def exact_from_counts(block):
    return block["false_positive"] == 0 and block["false_negative"] == 0


def row_vectors():
    """Every row of EXP-096's largest alphabet: identity first, then every training target."""
    with np.load(ALPHABET) as data:
        classes = np.asarray(data["classes_1535"], dtype=np.float64)
    assert np.allclose(classes[0], 0.0), "row 0 must be the identity"
    return classes.copy(), {"rows": int(len(classes)), "identity_class": 0,
                            "source": str(ALPHABET.relative_to(ROOT)).replace("\\", "/")}


def emitter_agreement(vectors):
    """The vectorised emitter must agree with EXP-094's scalar reference before anything is scored."""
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
    """The committed weights in one module: identical arithmetic, without rebuilding it per read."""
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
    agreement = emitter_agreement(vectors)
    say(f"emitter agreement: {agreement['pairs']} pairs, max |difference| "
        f"{agreement['max_abs_difference']:.3e}")
    if not agreement["agrees"]:
        raise SystemExit("the vectorised emitter disagrees with the scalar reference; nothing is scored")
    readout = cached_readout(torch, model)
    say(f"candidates: {candidate_meta['rows']} alphabet rows, identity class "
        f"{candidate_meta['identity_class']}")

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
        exact_margin_sum, exact_count_total = 0.0, 0
        inexact_margin_sum, inexact_count_total = 0.0, 0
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
            logits_stage = channel.apply_mlp(model, channel.rich_features(pixels, stage))
            logits_granted = channel.apply_mlp(model, channel.rich_features(pixels, truth))
            margins, distances, exact, counts = [], [], [], []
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
                margin = float(np.abs(logits[known]).mean())
                margins.append(margin)
                distances.append(base.displacement(lattice, truth, unit))
                flag = bool(exact_from_counts(block))
                exact.append(flag)
                counts.append(block)
                if flag:
                    exact_margin_sum += margin
                    exact_count_total += 1
                else:
                    inexact_margin_sum += margin
                    inexact_count_total += 1
            choice = int(np.argmax(margins))
            nearest = int(np.argmin(distances))
            blocks["stage"].append(channel.counts(logits_stage, labels, known))
            blocks["granted"].append(channel.counts(logits_granted, labels, known))
            blocks["margin"].append(counts[choice])
            blocks["displacement"].append(counts[nearest])
            exact_indices = [index for index, flag in enumerate(exact) if flag]
            row = {"client": case.record.get("client"),
                   "case": case.record.get("sample_id") or case.record.get("name"),
                   "stage_displacement": round(base.displacement(stage, truth, unit), 6),
                   "rotation_deg": round(base.rotation_degrees(stage, truth), 6),
                   "margin_choice": choice, "displacement_choice": nearest,
                   "chosen_margin": round(margins[choice], 6),
                   "chosen_displacement": round(distances[choice], 6),
                   "nearest_displacement": round(distances[nearest], 6),
                   "best_margin": round(float(np.max(margins)), 6),
                   "exact_count": len(exact_indices),
                   "exact_choices_head": exact_indices[:8],
                   "arms": {"stage": bool(exact_from_counts(blocks["stage"][-1])),
                            "granted": bool(exact_from_counts(blocks["granted"][-1])),
                            "margin": exact[choice], "displacement": exact[nearest]}}
            ceiling.append(bool(exact_indices))
            rows.append(row)
        stats = {"exact_margin_mean": round(exact_margin_sum / max(1, exact_count_total), 6),
                 "inexact_margin_mean": round(inexact_margin_sum / max(1, inexact_count_total), 6),
                 "exact_pairs": exact_count_total, "inexact_pairs": inexact_count_total}
        return rows, blocks, ceiling, stats

    census_rows, census_blocks, census_ceiling, margin_stats = evaluate(
        build("development", census_groups, "census"))
    say(f"census scored at {time.monotonic() - started:.1f} s")
    warm_rows, warm_blocks, _, _ = evaluate(build("training", warm_groups, "training-mix"))
    say(f"training-mix slice scored at {time.monotonic() - started:.1f} s")

    def summary(rows, blocks):
        out = {}
        clients = sorted({row["client"] for row in rows})
        for name in ARMS:
            exact = sum(1 for row in rows if row["arms"][name])
            if name == "stage":
                values = [row["stage_displacement"] for row in rows]
            elif name == "margin":
                values = [row["chosen_displacement"] for row in rows]
            elif name == "displacement":
                values = [row["nearest_displacement"] for row in rows]
            else:
                values = [0.0 for _ in rows]
            out[name] = {"exact_boards": exact, "boards": len(rows),
                         "exact_rate": round(exact / len(rows), 6),
                         "error": round(channel.error_rate(channel.pool(blocks[name])), 6),
                         "mean_displacement": round(float(np.mean(values)), 6)}
            if name in ("stage", "margin", "granted"):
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
            sum(1 for row in census_rows if row["margin_choice"] == row["displacement_choice"])
            / len(census_rows), 6),
        "chosen_is_exact_choice": round(
            sum(1 for row in census_rows if row["arms"]["margin"]) / len(census_rows), 6),
        "chosen_identity": sum(1 for row in census_rows if row["margin_choice"] == 0),
        "boards_with_two_or_more_exact": sum(1 for row in census_rows if row["exact_count"] > 1),
        "candidate_count": len(vectors),
    }
    if len(census_ceiling) == CONTROL_BOARDS and set_ceiling < TRUTH_CHOSEN:
        raise SystemExit(f"the alphabet's own ceiling {set_ceiling} is below EXP-096's truth-chosen "
                         f"{TRUTH_CHOSEN}; the cached alphabet changed and nothing is scored")

    reproduced = (census["stage"]["exact_boards"] == CONTROL_STAGE
                  and census["granted"]["exact_boards"] == CONTROL_GRANTED
                  and len(census_rows) == CONTROL_BOARDS)
    total = census["margin"]["exact_boards"]
    reaches_oracle = (total >= ORACLE_TOTAL and split["near"]["margin"] >= CARRY_NEAR
                      and split["far"]["margin"] >= CARRY_FAR)
    carries = (total >= CARRY_TOTAL and split["near"]["margin"] >= CARRY_NEAR
               and split["far"]["margin"] >= CARRY_FAR)
    if not reproduced:
        verdict = "control-diverges"
    elif reaches_oracle:
        verdict = "margin-oracle"
    elif carries:
        verdict = "margin-carries"
    elif total >= PARTIAL_TOTAL:
        verdict = "margin-partial"
    else:
        verdict = "margin-refused"

    report = {
        "instrument": "exp099-rowset-margin", "card": "EXP-099", "card_commit": card_commit,
        "replaces": "EXP-098", "seed": channel.SEED, "space": read.SPACE,
        "declared": {"candidates": len(vectors), "census_groups": census_groups,
                     "warm_groups": warm_groups, "near_cells": NEAR_CELLS,
                     "statistic": "mean |logit| over the board's known cells",
                     "tie_break": "lower candidate index, identity first",
                     "carry": {"total": CARRY_TOTAL, "near": CARRY_NEAR, "far": CARRY_FAR},
                     "partial_total": PARTIAL_TOTAL, "oracle_total": ORACLE_TOTAL,
                     "headroom": HEADROOM, "truth_chosen": TRUTH_CHOSEN,
                     "candidate_source": "every row of EXP-096's 1,536-row alphabet, identity first"},
        "candidates": candidate_meta,
        "emitter_agreement": agreement,
        "readout_agreement": readout_check,
        "margin_stats": margin_stats,
        "read": {"refit_seconds": refit_seconds,
                 "features": str((POPULATION / "read.npz").relative_to(ROOT)).replace("\\", "/")},
        "staged": {"execution": "one scoring pass, no fit; cached population and reader",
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
                     "far_share": round(split["far"]["margin"] / max(1, split["far"]["granted"]), 6),
                     "bar": {"total": CARRY_TOTAL, "near": CARRY_NEAR, "far": CARRY_FAR,
                             "partial": PARTIAL_TOTAL, "oracle": ORACLE_TOTAL,
                             "headroom": HEADROOM, "stage": STAGE,
                             "narrow_ceiling": NARROW_CEILING, "truth_chosen": TRUTH_CHOSEN}},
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
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "exp099" / "report-r1.json")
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
