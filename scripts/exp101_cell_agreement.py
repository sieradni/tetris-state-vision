"""EXP-101: decide among candidate lattices by the board's own pixels at each candidate's own cells.

Both output-ranked signals are refused at this reach. This instrument adds evidence the candidate's own
output does not contain: for every candidate it samples the board's grey levels inside that candidate's
cells, measures how unlike the board's typical cell each cell looks, and asks whether the read's
thresholded prediction puts its occupied cells where those pixels show occupancy. The reader's logits are
used once, through their sign at zero; no magnitude, no prior, and no second prediction enters.

Five admissions are proven before a board is scored: the control arms, the vectorised emitter against
EXP-094's scalar reference on `400` pairs, the cached read-out against the committed `apply_mlp`, the
sampling's own translation equivalence, and the alphabet's measured ceiling against EXP-096's `195`.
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
STAGE = 34
TRUTH_CHOSEN = 195
HEADROOM = TRUTH_CHOSEN - STAGE
CARRY_TOTAL = STAGE + int(np.ceil(0.5 * HEADROOM))
ORACLE_TOTAL = STAGE + int(np.ceil(0.75 * HEADROOM))
CARRY_NEAR = 34
CARRY_FAR = 10
PARTIAL_TOTAL = 70
EMITTER_PAIRS = 400
EMITTER_BOARDS = 50
EMITTER_ROWS = 8
GRID = channel._grid(0.2, 0.8, 0.2, 0.8, 3, 3)
TRANSLATION_SHARE = 0.90
POPULATION = ROOT / "runs" / "exp094" / "cache"
ALPHABET = ROOT / "runs" / "exp096" / "cache" / "alphabet.npz"
ARMS = ("stage", "pixel", "granted", "displacement")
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


def image_stats(pixels):
    """The board's own grey centre and spread: measured once per board, never per candidate."""
    grey = np.asarray(pixels, dtype=np.float64).mean(axis=2).reshape(-1)
    centre = float(np.median(grey))
    return centre, float(np.median(np.abs(grey - centre)))


def cell_evidence(pixels, lattice, stats):
    """Per-cell `|z|` of the interior grey against the board's own centre and spread: no label, no fit."""
    centre, spread = stats
    interior = channel._grey(channel._sample(pixels, lattice, GRID)).mean(axis=1)
    return np.abs(interior - centre) / (spread + 1e-9)


def agreement(predicted, evidence):
    """Separation between predicted-occupied and predicted-empty known cells; `-inf` if degenerate."""
    occupied = evidence[predicted]
    empty = evidence[~predicted]
    if occupied.size == 0 or empty.size == 0:
        return -np.inf
    return float(occupied.mean() - empty.mean())


def emitter_agreement(vectors):
    """The vectorised displacement emitter against EXP-094's scalar reference on `400` pairs."""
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


def sampling_check(pixels, lattice, stats):
    """Shifting the lattice by one `u` must reproduce the original evidence on the non-border cells."""
    original = cell_evidence(pixels, lattice, stats).reshape(channel.ROWS, channel.COLUMNS)
    shifted = cell_evidence(pixels, channel.displaced(lattice, du=1.0), stats).reshape(channel.ROWS,
                                                                                       channel.COLUMNS)
    left, right = shifted[:, :-1].reshape(-1), original[:, 1:].reshape(-1)
    difference = np.abs(left - right)
    share = float(np.mean(difference == 0.0))
    return {"cells": int(difference.size), "share_identical": share,
            "median_abs_difference": float(np.median(difference)),
            "agrees": bool(share >= TRANSLATION_SHARE and float(np.median(difference)) < 1e-9)}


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


def pixel_score(card_commit, output, census_groups, warm_groups):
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
    vectors, candidate_meta = row_vectors()
    agreement_check = emitter_agreement(vectors)
    say(f"emitter agreement: {agreement_check['pairs']} pairs, max |difference| "
        f"{agreement_check['max_abs_difference']:.3e}")
    if not agreement_check["agrees"]:
        raise SystemExit("the vectorised emitter disagrees with the scalar reference; nothing is scored")
    readout = cached_readout(torch, model)

    unavailable = 0
    state = {"readout": {"pairs": 0, "max_abs_difference": None, "agrees": False},
             "sampling": None}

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
            logits_stage = channel.apply_mlp(model, channel.rich_features(pixels, stage))
            logits_granted = channel.apply_mlp(model, channel.rich_features(pixels, truth))
            if state["readout"]["max_abs_difference"] is None:
                difference = float(np.max(np.abs(readout(channel.rich_features(pixels, stage))
                                                 - logits_stage)))
                state["readout"] = {"pairs": int(channel.CELLS), "max_abs_difference": difference,
                                    "agrees": bool(difference < 1e-5)}
                stats = image_stats(pixels)
                state["sampling"] = sampling_check(pixels, stage, stats)
                say(f"read-out agreement: {state['readout']}")
                say(f"sampling translation check: {state['sampling']}")
                if not state["readout"]["agrees"] or not state["sampling"]["agrees"]:
                    raise SystemExit("an admission check failed on the first board; nothing is scored")
            stats = image_stats(pixels)
            agreements, distances, exact, counts = [], [], [], []
            for index in range(len(vectors)):
                lattice = grid.class_lattice(stage, vectors[index])
                features = channel.rich_features(pixels, lattice)
                logits = readout(features)
                block = channel.counts(logits, labels, known)
                predicted = logits[known] > 0.0
                agreements.append(agreement(predicted, cell_evidence(pixels, lattice, stats)[known]))
                distances.append(base.displacement(lattice, truth, unit))
                exact.append(bool(exact_from_counts(block)))
                counts.append(block)
            best = float(np.max(agreements))
            if not np.isfinite(best):
                raise SystemExit("every candidate had a degenerate prediction; nothing is scored")
            choice = int(np.argmax(agreements))
            nearest = int(np.argmin(distances))
            blocks["stage"].append(channel.counts(logits_stage, labels, known))
            blocks["granted"].append(channel.counts(logits_granted, labels, known))
            blocks["pixel"].append(counts[choice])
            blocks["displacement"].append(counts[nearest])
            exact_indices = [index for index, flag in enumerate(exact) if flag]
            predicted_known = counts[choice]["true_positive"] + counts[choice]["false_positive"]
            row = {"client": case.record.get("client"),
                   "case": case.record.get("sample_id") or case.record.get("name"),
                   "stage_displacement": round(base.displacement(stage, truth, unit), 6),
                   "rotation_deg": round(base.rotation_degrees(stage, truth), 6),
                   "pixel_choice": choice, "displacement_choice": nearest,
                   "chosen_agreement": round(agreements[choice], 6),
                   "best_agreement": round(best, 6),
                   "stage_agreement": round(agreements[0], 6),
                   "tied_at_best": int(sum(1 for value in agreements if abs(value - best) < 1e-12)),
                   "chosen_displacement": round(distances[choice], 6),
                   "nearest_displacement": round(distances[nearest], 6),
                   "chosen_predicted_fill": round(predicted_known / max(1, int(known.sum())), 6),
                   "truth_fill": round(float(labels[known].mean()), 6),
                   "exact_count": len(exact_indices),
                   "exact_choices_head": exact_indices[:8],
                   "arms": {"stage": bool(exact_from_counts(blocks["stage"][-1])),
                            "granted": bool(exact_from_counts(blocks["granted"][-1])),
                            "pixel": exact[choice], "displacement": exact[nearest]}}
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
            elif name == "pixel":
                values = [row["chosen_displacement"] for row in rows]
            elif name == "displacement":
                values = [row["nearest_displacement"] for row in rows]
            else:
                values = [0.0 for _ in rows]
            out[name] = {"exact_boards": exact, "boards": len(rows),
                         "exact_rate": round(exact / len(rows), 6),
                         "error": round(channel.error_rate(channel.pool(blocks[name])), 6),
                         "mean_displacement": round(float(np.mean(values)), 6)}
            if name in ("stage", "pixel", "granted"):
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
    if len(census_ceiling) == CONTROL_BOARDS and set_ceiling < TRUTH_CHOSEN:
        raise SystemExit(f"the alphabet's own ceiling {set_ceiling} is below EXP-096's truth-chosen "
                         f"{TRUTH_CHOSEN}; the cached alphabet changed and nothing is scored")
    choices = [row["pixel_choice"] for row in census_rows]
    ceiling = {
        "boards_with_an_exact_candidate": set_ceiling,
        "boards": len(census_ceiling),
        "share": round(set_ceiling / len(census_ceiling), 6),
        "chosen_is_displacement_choice": round(
            sum(1 for row in census_rows if row["pixel_choice"] == row["displacement_choice"])
            / len(census_rows), 6),
        "chosen_is_exact_choice": round(
            sum(1 for row in census_rows if row["arms"]["pixel"]) / len(census_rows), 6),
        "chosen_identity": sum(1 for row in census_rows if row["pixel_choice"] == 0),
        "distinct_choices": len(set(choices)),
        "most_frequent_choice": int(max(set(choices), key=choices.count)),
        "most_frequent_count": int(choices.count(max(set(choices), key=choices.count))),
        "boards_with_two_or_more_exact": sum(1 for row in census_rows if row["exact_count"] > 1),
        "candidate_count": len(vectors),
        "mean_tied_at_best": round(float(np.mean([row["tied_at_best"] for row in census_rows])), 3),
        "max_tied_at_best": max(row["tied_at_best"] for row in census_rows),
        "mean_predicted_fill": round(float(np.mean([row["chosen_predicted_fill"]
                                                    for row in census_rows])), 6),
        "mean_truth_fill": round(float(np.mean([row["truth_fill"] for row in census_rows])), 6),
        "mean_chosen_agreement": round(float(np.mean([row["chosen_agreement"]
                                                      for row in census_rows])), 6),
        "mean_stage_agreement": round(float(np.mean([row["stage_agreement"]
                                                     for row in census_rows])), 6),
    }

    reproduced = (census["stage"]["exact_boards"] == CONTROL_STAGE
                  and census["granted"]["exact_boards"] == CONTROL_GRANTED
                  and len(census_rows) == CONTROL_BOARDS)
    total = census["pixel"]["exact_boards"]
    reaches_oracle = (total >= ORACLE_TOTAL and split["near"]["pixel"] >= CARRY_NEAR
                      and split["far"]["pixel"] >= CARRY_FAR)
    carries = (total >= CARRY_TOTAL and split["near"]["pixel"] >= CARRY_NEAR
               and split["far"]["pixel"] >= CARRY_FAR)
    if not reproduced:
        verdict = "control-diverges"
    elif reaches_oracle:
        verdict = "pixel-oracle"
    elif carries:
        verdict = "pixel-carries"
    elif total >= PARTIAL_TOTAL:
        verdict = "pixel-partial"
    else:
        verdict = "pixel-refused"

    report = {
        "instrument": "exp101-cell-agreement", "card": "EXP-101", "card_commit": card_commit,
        "replaces": "EXP-100", "seed": channel.SEED, "space": read.SPACE,
        "declared": {"candidates": len(vectors), "census_groups": census_groups,
                     "warm_groups": warm_groups, "near_cells": NEAR_CELLS,
                     "statistic": "mean per-cell pixel evidence on predicted-occupied known cells minus "
                                  "the same mean on predicted-empty known cells, both sampled at the "
                                  "candidate's own cells",
                     "evidence": "|grey - centre| / (spread + 1e-9) per candidate cell, where centre and "
                                 "spread are the board raster's grey median and MAD, measured once per board",
                     "tie_break": "lower candidate index, identity first",
                     "carry": {"total": CARRY_TOTAL, "near": CARRY_NEAR, "far": CARRY_FAR},
                     "partial_total": PARTIAL_TOTAL, "oracle_total": ORACLE_TOTAL,
                     "headroom": HEADROOM, "truth_chosen": TRUTH_CHOSEN},
        "candidates": candidate_meta,
        "emitter_agreement": agreement_check,
        "readout_agreement": state["readout"],
        "sampling": state["sampling"],
        "read": {"refit_seconds": refit_seconds,
                 "features": str((POPULATION / "read.npz").relative_to(ROOT)).replace("\\", "/")},
        "staged": {"execution": "one scoring pass, no fit; cached population, reader and alphabet",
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
                     "far_share": round(split["far"]["pixel"] / max(1, split["far"]["granted"]), 6),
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
                    "split": split, "ceiling": ceiling, "control": report["control"],
                    "elapsed": report["elapsed_seconds"]}, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "exp101" / "report-r1.json")
    parser.add_argument("--card-commit", required=True)
    parser.add_argument("--smoke", action="store_true", help="a path check at tiny scale, not evidence")
    args = parser.parse_args(argv)
    require_bounded_job()
    census_groups, warm_groups = CENSUS_GROUPS, WARM_GROUPS
    if args.smoke:
        census_groups, warm_groups = SMOKE["census"], SMOKE["warm"]
    pixel_score(args.card_commit, args.output, census_groups, warm_groups)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
