"""EXP-098: the reader's confidence as the decision over EXP-096's full 64-class alphabet.

EXP-097 read the stage's lattice plus the seven most frequent classes and took `55` of `446` exact
boards - a `+21` over the stage - with every board of the gain on the near population, because only one
of the `195` far boards had an exact candidate among those eight. Its own record priced this card: the
same statistic over all `64` classes of EXP-096's alphabet, where the identity class is row `0` and the
remaining `63` rows are k-medoids of the training population's own lattices.

The statistic is still the reader's mean `|logit|` over a board's known cells - a distance from the
read's own decision boundary, not the response it predicts. No candidate's predicted state is compared
with another's and no truth lattice enters the decision; the truth scores the arms and measures the
candidate set's own ceiling, which is reported beside the verdict.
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

CANDIDATES = 64
NEAR_CELLS = 0.25
CENSUS_GROUPS = 200
WARM_GROUPS = 64
CONTROL_STAGE = 34
CONTROL_GRANTED = 301
CONTROL_BOARDS = 446
# Bars, all from committed numbers: stage `34`; EXP-097's measured eight-candidate total `55` and its
# measured set ceiling `69` (a lower bound on this alphabet's, since those eight rows are inside it).
STAGE = 34
NARROW_TOTAL = 55
SET_CEILING_LOWER_BOUND = 69
HEADROOM = SET_CEILING_LOWER_BOUND - STAGE          # 35
CARRY_TOTAL = STAGE + int(np.ceil(0.75 * HEADROOM))  # 61: three quarters of the measured headroom
CARRY_NEAR = 34
CARRY_FAR = 10
PARTIAL_TOTAL = NARROW_TOTAL + 1                     # 56: strictly above the narrower set's total
ORACLE_TOTAL = SET_CEILING_LOWER_BOUND               # 69: the committed ceiling lower bound
POPULATION = ROOT / "runs" / "exp094" / "cache"
ALPHABET = ROOT / "runs" / "exp096" / "cache" / "alphabet.npz"
ARMS = ("stage", "margin", "granted", "displacement")
SMOKE = {"census": 1, "warm": 1}


def say(message):
    print(message, flush=True)


def exact_from_counts(block):
    return block["false_positive"] == 0 and block["false_negative"] == 0


def alphabet_vectors(count=CANDIDATES):
    """Every row of EXP-096's alphabet; row `0` is the identity, the rest are its k-medoids."""
    with np.load(ALPHABET) as data:
        classes = np.asarray(data["classes_64"], dtype=np.float64)
        labels = np.asarray(data["labels"])
    assert len(classes) == count, (len(classes), count)
    assert np.allclose(classes[0], 0.0), "row 0 must be the identity"
    counts = np.bincount(labels, minlength=len(classes))
    assert len(counts) == count, (len(counts), count)
    meta = {"class_index": list(range(count)), "class_counts": [int(value) for value in counts],
            "alphabet_size": int(len(classes)),
            "identity_class": 0,
            "source": str(ALPHABET.relative_to(ROOT)).replace("\\", "/")}
    return classes.copy(), meta


def emitter_agreement(vectors):
    """The vectorised emitter must agree with EXP-094's scalar reference before anything is scored."""
    with np.load(POPULATION / "population.npz") as data:
        stages, truths = data["stage_fields"], data["truth_fields"]
    vectorised, scalar = [], []
    for board in range(0, len(stages), 97):
        stage = channel.Lattice(stages[board][0:2], stages[board][2:4], stages[board][4:6])
        truth = channel.Lattice(truths[board][0:2], truths[board][2:4], truths[board][4:6])
        unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
        vectorised.append(grid.class_displacements(stage, truth, vectors))
        for vector in vectors:
            scalar.append(base.displacement(grid.class_lattice(stage, vector), truth, unit))
    difference = np.max(np.abs(np.concatenate(vectorised) - np.asarray(scalar)))
    return {"pairs": int(len(scalar)), "max_abs_difference": float(difference),
            "agrees": bool(difference < 1e-9)}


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
    vectors, candidate_meta = alphabet_vectors()
    agreement = emitter_agreement(vectors)
    say(f"emitter agreement: {agreement['pairs']} pairs, max |difference| "
        f"{agreement['max_abs_difference']:.3e}")
    if not agreement["agrees"]:
        raise SystemExit("the vectorised emitter disagrees with the scalar reference; nothing is scored")
    say(f"candidates: {candidate_meta['alphabet_size']} alphabet rows, identity class "
        f"{candidate_meta['identity_class']}")

    unavailable = 0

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
        nonlocal unavailable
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
            lattices = [grid.class_lattice(stage, vector) for vector in vectors]
            blocks_for = {}
            margins, distances, exact = [], [], []
            for index, lattice in enumerate(lattices):
                logits = channel.apply_mlp(model, channel.rich_features(pixels, lattice))
                block = channel.counts(logits, labels, known)
                blocks_for[index] = block
                margins.append(float(np.abs(logits[known]).mean()))
                distances.append(base.displacement(lattice, truth, unit))
                exact.append(bool(exact_from_counts(block)))
            choice = int(np.argmax(margins))
            nearest = int(np.argmin(distances))
            blocks["stage"].append(channel.counts(
                channel.apply_mlp(model, channel.rich_features(pixels, stage)), labels, known))
            blocks["granted"].append(channel.counts(
                channel.apply_mlp(model, channel.rich_features(pixels, truth)), labels, known))
            blocks["margin"].append(blocks_for[choice])
            blocks["displacement"].append(blocks_for[nearest])
            row = {"client": case.record.get("client"),
                   "case": case.record.get("sample_id") or case.record.get("name"),
                   "stage_displacement": round(base.displacement(stage, truth, unit), 6),
                   "rotation_deg": round(base.rotation_degrees(stage, truth), 6),
                   "margins": [round(value, 6) for value in margins],
                   "candidate_displacements": [round(value, 6) for value in distances],
                   "candidate_exact": exact, "margin_choice": choice,
                   "displacement_choice": nearest,
                   "exact_choices": [index for index, flag in enumerate(exact) if flag],
                   "arms": {"stage": bool(exact_from_counts(blocks["stage"][-1])),
                            "granted": bool(exact_from_counts(blocks["granted"][-1])),
                            "margin": exact[choice], "displacement": exact[nearest]}}
            ceiling.append(bool(row["exact_choices"]))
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
            elif name == "margin":
                values = [row["candidate_displacements"][row["margin_choice"]] for row in rows]
            elif name == "displacement":
                values = [row["candidate_displacements"][row["displacement_choice"]] for row in rows]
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
            sum(1 for row in census_rows if row["margin_choice"] in row["exact_choices"])
            / len(census_rows), 6),
        "chosen_identity": sum(1 for row in census_rows if row["margin_choice"] == 0),
        "boards_with_two_or_more_exact": sum(1 for row in census_rows if len(row["exact_choices"]) > 1),
        "candidate_count": len(vectors),
    }
    # EXP-097's eight rows are inside this alphabet, so the census set cannot see fewer exact boards.
    # Only the full census can test that; a smoke slice is a path check and carries no such claim.
    if len(census_ceiling) == CONTROL_BOARDS and set_ceiling < SET_CEILING_LOWER_BOUND:
        raise SystemExit(f"the alphabet's own ceiling {set_ceiling} is below EXP-097's "
                         f"{SET_CEILING_LOWER_BOUND}; the cached alphabet changed and nothing is scored")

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
        "instrument": "exp098-alphabet-margin", "card": "EXP-098", "card_commit": card_commit,
        "replaces": "EXP-097", "seed": channel.SEED, "space": read.SPACE,
        "declared": {"candidates": CANDIDATES, "census_groups": census_groups,
                     "warm_groups": warm_groups, "near_cells": NEAR_CELLS,
                     "statistic": "mean |logit| over the board's known cells",
                     "tie_break": "lower candidate index, identity first",
                     "carry": {"total": CARRY_TOTAL, "near": CARRY_NEAR, "far": CARRY_FAR},
                     "partial_total": PARTIAL_TOTAL, "oracle_total": ORACLE_TOTAL,
                     "candidate_source": "every row of EXP-096's 64-class alphabet, identity first"},
        "candidates": candidate_meta,
        "emitter_agreement": agreement,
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
                             "narrow_total": NARROW_TOTAL}},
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
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "exp098" / "report-r1.json")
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
