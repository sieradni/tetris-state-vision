"""EXP-106: the frame-robust read - the read-out trained inside the admissible frame band.

Every frame arm from EXP-095 to EXP-101 tried to *estimate* the lattice and then read at it; all were
refused. This instrument changes the mechanism: the read-out is fitted on per-cell features drawn at
lattices perturbed inside the band the record has measured, so the read learns from misregistered
observations of the correct labels instead of assuming a perfect frame.

Declared band (both measured, neither fitted here): the origin moves at most `0.35` cell on each axis,
and the pitch at most `0.6%`. The band covers the stage's near population - the `251` boards within
`0.25` cells (EXP-090) sit under a stage pitch whose median is `0.65%` - and it stays sub-cell, so a
cell's label is never a neighbouring cell's occupancy. No label is re-derived, moved or dropped.

Arms, one fit each and no selection among them:
  C    the committed recipe: `158` features at the granted lattice, `channel.fit_mlp` unchanged.
  J    the same recipe on five declared lattice draws per board (identity plus the band's corners).
  C_M  `C` with test-time marginalisation: the mean logit over five offsets around the frame.
  J_M  `J` with the same marginalisation.

`C` is the control and must reproduce the committed `34` stage / `301` of `446` granted read; a
mismatch refuses the pass. The primary endpoint is the stage-frame exact-board count on the census,
which is the only frame a product may use.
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

FIT_GROUPS = 64
VIEWS = (0, 1, 2)
CENSUS_GROUPS = 200
CONTROL_STAGE = 34
CONTROL_GRANTED = 301
CONTROL_BOARDS = 446
GRANTED_ERROR = 0.003845
REPLAY = 12.0
NEAR_CELLS = 0.25
GATE_RATE = 0.95

# The declared band. Sub-cell by construction: at `0.35` cell the patch still reads the cell's own
# interior plus part of its neighbour, which is exactly what a `0.35`-cell frame error looks like.
BAND_ORIGIN = 0.35
BAND_PITCH = 0.006
DRAWS = ((0.0, 0.0, 0.0),
         (BAND_ORIGIN, BAND_ORIGIN, BAND_PITCH),
         (-BAND_ORIGIN, -BAND_ORIGIN, -BAND_PITCH),
         (BAND_ORIGIN, -BAND_ORIGIN, 0.0),
         (-BAND_ORIGIN, BAND_ORIGIN, 0.0))

FRAMES = (("stage", 0.0, 0.0), ("stage+0.25u", 0.25, 0.0), ("stage-0.25u", -0.25, 0.0),
          ("stage+0.25v", 0.0, 0.25), ("stage-0.25v", 0.0, -0.25), ("stage+0.5u", 0.5, 0.0),
          ("stage+0.5v", 0.0, 0.5), ("stage+1.0u", 1.0, 0.0), ("stage+1.0v", 0.0, 1.0))
ALL_FRAMES = ("granted",) + tuple(frame for frame, _, _ in FRAMES)
MARGINAL = ("stage", "stage+0.25u", "stage-0.25u", "stage+0.25v", "stage-0.25v")
ARMS = ("C", "J", "C_M", "J_M")
# Marginalisation is defined at the stage frame only, so those arms carry exactly one frame; every
# other arm carries the whole declared set. A frame an arm does not measure is absent, never empty.
FRAMES_BY_ARM = {"C": ALL_FRAMES, "J": ALL_FRAMES, "C_M": ("stage",), "J_M": ("stage",)}
DECODE = {"C": "c", "J": "j", "C_M": "cm", "J_M": "jm"}
EXACT_KEY = {"C": "c_exact", "J": "j_exact", "C_M": "cm_exact", "J_M": "jm_exact"}
SMOKE = {"census": 1, "fit": 2}

GATE_BOARDS = int(math.ceil(GATE_RATE * CONTROL_BOARDS))
GAP = GATE_BOARDS - CONTROL_STAGE
MOVE_BOARDS = CONTROL_STAGE + int(math.ceil(0.10 * GAP))
CARRY_BOARDS = CONTROL_STAGE + int(math.ceil(0.50 * GAP))
GRANTED_FLOOR = CONTROL_GRANTED - 15
GRANTED_ERROR_CEILING = round(GRANTED_ERROR * 1.15, 6)


def say(message):
    print(message, flush=True)


def band_lattice(lattice, du, dv, pitch):
    """The same board read under a declared perturbation of its basis; no label enters this."""
    return channel.Lattice(lattice.origin + du * lattice.u + dv * lattice.v,
                           lattice.u * (1.0 + pitch), lattice.v * (1.0 + pitch))


def jittered(lattice):
    """The declared draws for one board: identity first, then the band's corners."""
    return [band_lattice(lattice, du, dv, pitch) for du, dv, pitch in DRAWS]


def exact_from_counts(block):
    return block["false_positive"] == 0 and block["false_negative"] == 0


def wrong_of(block):
    return 1.0 - (block["true_positive"] + block["true_negative"]) / block["known_cells"]


def pooled(blocks):
    return round(channel.error_rate(channel.pool(blocks)), 6)


def fit_population(load, fit_groups=FIT_GROUPS):
    """The committed `192`-board fit, once at the granted lattice and once over the declared band."""
    identity, augmented, labels_identity, labels_band = [], [], [], []
    boards = 0
    for group in list(read._split_groups("training"))[:fit_groups]:
        for view in VIEWS:
            case, prepared, target = load(group, view, "training")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != channel.CELLS:
                continue
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            board_labels = target["occupied"].reshape(-1).numpy().astype(bool)[known]
            identity.append(channel.rich_features(pixels, truth)[known])
            for lattice in jittered(truth):
                augmented.append(channel.rich_features(pixels, lattice)[known])
            # The band stacks one feature row per draw per cell, so its labels repeat in that same
            # order: the label is the cell's own occupancy and no draw may change which cell it is.
            labels_identity.append(board_labels)
            labels_band.append(np.tile(board_labels, len(DRAWS)))
            boards += 1
    if not identity:
        raise SystemExit("the fit population is empty")
    return (np.vstack(identity), np.vstack(augmented), np.concatenate(labels_identity),
            np.concatenate(labels_band), boards)


def evaluate(card_commit, output, fit_groups, census_groups, declared_ceiling):
    import torch
    base.single_thread(torch)

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()

    def load(group_index, view, split):
        case = sample_case_v4(group_index, view, split, channel.SEED, space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        return case, prepared, targets_for(case.frame.state, prepared)

    identity, augmented, labels_identity, labels_band, fit_boards = fit_population(load, fit_groups)
    say(f"fit population: {fit_boards} boards at the granted lattice ({len(labels_identity)} cells), "
        f"{fit_boards * len(DRAWS)} under the declared band ({len(labels_band)} cells) at "
        f"{time.monotonic() - started:.1f} s")
    if len(identity) != len(labels_identity) or len(augmented) != len(labels_band):
        raise SystemExit("the fit features and labels disagree in length; nothing is fitted")
    fit_started = time.monotonic()
    control_model = channel.fit_mlp(identity, labels_identity)
    control_seconds = round(time.monotonic() - fit_started, 3)
    say(f"control read fitted in {control_seconds} s")
    fit_started = time.monotonic()
    robust_model = channel.fit_mlp(augmented, labels_band)
    robust_seconds = round(time.monotonic() - fit_started, 3)
    say(f"frame-robust read fitted in {robust_seconds} s")
    del identity, augmented, labels_identity, labels_band

    cases = []
    for group in list(read._split_groups("development"))[:census_groups]:
        for view in VIEWS:
            case, prepared, target = load(group, view, "development")
            if int(target["known"].reshape(-1).numpy().astype(bool).sum()) == channel.CELLS:
                cases.append((case, prepared, target))
    say(f"census population {len(cases)} boards at {time.monotonic() - started:.1f} s")

    counts = {arm: {frame: [] for frame in FRAMES_BY_ARM[arm]} for arm in ARMS}
    flags = {arm: {frame: [] for frame in FRAMES_BY_ARM[arm]} for arm in ARMS}
    rows, unsupported, replay_failures = [], 0, 0
    for case, prepared, target in cases:
        pixels = raster(case.frame.image)
        truth = channel.granted_lattice(case.frame.state)
        stage = base.stage_or_none(pixels)
        if stage is None:
            raise SystemExit("the stage refused a census board; the control cannot reproduce")
        unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
        known = target["known"].reshape(-1).numpy().astype(bool)
        truth_labels = target["occupied"].reshape(-1).numpy().astype(bool)
        supported = bool(price.supported(list(truth_labels)))
        unsupported += int(not supported)
        truth_margin = [REPLAY if (cell and label) else (-REPLAY if cell else 0.0)
                        for cell, label in zip(known, truth_labels)]
        _, replay_board, _, _ = decode_exact(truth_margin)
        replay_exact = bool(np.array_equal(np.asarray(replay_board, dtype=bool) & known,
                                           truth_labels & known))
        replay_failures += int(not replay_exact)
        logits = {arm: {} for arm in ARMS}
        for frame, du, dv in FRAMES:
            features = channel.rich_features(pixels, band_lattice(stage, du, dv, 0.0))
            logits["C"][frame] = channel.apply_mlp(control_model, features)
            logits["J"][frame] = channel.apply_mlp(robust_model, features)
        features = channel.rich_features(pixels, truth)
        logits["C"]["granted"] = channel.apply_mlp(control_model, features)
        logits["J"]["granted"] = channel.apply_mlp(robust_model, features)
        logits["C_M"]["stage"] = np.mean([logits["C"][frame] for frame in MARGINAL], axis=0)
        logits["J_M"]["stage"] = np.mean([logits["J"][frame] for frame in MARGINAL], axis=0)
        for arm in ARMS:
            for frame, values in logits[arm].items():
                block = channel.counts(values, truth_labels, known)
                counts[arm][frame].append(block)
                flags[arm][frame].append(exact_from_counts(block))
        row = {"client": case.record.get("client"),
               "case": case.record.get("sample_id") or case.record.get("name"),
               "stage_displacement": round(base.displacement(stage, truth, unit), 6),
               "truth_supported": supported, "replay_exact": replay_exact,
               "c_stage_error": round(wrong_of(counts["C"]["stage"][-1]), 6),
               "j_stage_error": round(wrong_of(counts["J"]["stage"][-1]), 6),
               "c_granted_exact": flags["C"]["granted"][-1],
               "j_granted_exact": flags["J"]["granted"][-1],
               "c_granted_error": round(wrong_of(counts["C"]["granted"][-1]), 6),
               "j_granted_error": round(wrong_of(counts["J"]["granted"][-1]), 6)}
        for arm in ARMS:
            row[EXACT_KEY[arm]] = flags[arm]["stage"][-1]
            row[f"{DECODE[arm]}_error"] = round(wrong_of(counts[arm]["stage"][-1]), 6)
            margin = [float(value) if cell else 0.0 for cell, value in zip(known, logits[arm]["stage"])]
            _, board, _, _ = decode_exact(margin)
            board = np.asarray(board, dtype=bool)
            row[f"{DECODE[arm]}_decoded_exact"] = exact_from_counts(
                channel.counts(board.astype(np.float64), truth_labels, known))
            row[f"{DECODE[arm]}_decoded_wrong"] = int(np.sum((board != truth_labels) & known))
        rows.append(row)
        if len(rows) % 100 == 0:
            say(f"census {len(rows)}/{len(cases)} boards at {time.monotonic() - started:.1f} s")

    for arm in ARMS:
        for frame, values in counts[arm].items():
            if len(values) != len(rows):
                raise SystemExit(f"arm {arm} frame {frame} holds {len(values)} blocks for {len(rows)} "
                                 "boards; nothing is summarised")
    selected = [index for index, row in enumerate(rows) if row["truth_supported"]]
    scored = [rows[index] for index in selected]
    counts = {arm: {frame: [blocks[index] for index in selected]
                    for frame, blocks in counts[arm].items()} for arm in ARMS}
    flags = {arm: {frame: [values[index] for index in selected]
                   for frame, values in flags[arm].items()} for arm in ARMS}

    control_stage = sum(1 for row in rows if row["c_exact"])
    control_granted = sum(1 for row in rows if row["c_granted_exact"])
    control = {"boards": len(rows), "stage_exact": control_stage, "required_stage": CONTROL_STAGE,
               "granted_exact": control_granted, "required_granted": CONTROL_GRANTED,
               "passed": bool(len(rows) == CONTROL_BOARDS and control_stage == CONTROL_STAGE
                              and control_granted == CONTROL_GRANTED)}
    say(f"control: stage {control_stage}/{len(rows)} (required {CONTROL_STAGE}), granted "
        f"{control_granted}/{len(rows)} (required {CONTROL_GRANTED}) -> "
        f"{'passed' if control['passed'] else 'REFUSED'}")

    near = [row for row in scored if row["stage_displacement"] <= NEAR_CELLS]
    far = [row for row in scored if row["stage_displacement"] > NEAR_CELLS]

    def by_client(exact):
        return {client: {"boards": sum(1 for row in scored if row["client"] == client),
                         "exact_boards": sum(1 for row, flag in zip(scored, exact)
                                             if row["client"] == client and flag)}
                for client in sorted({row["client"] for row in scored})}

    endpoints = {}
    for arm in ARMS:
        exact = flags[arm]["stage"]
        paired = list(zip(scored, exact))
        endpoints[arm] = {"exact_boards": sum(exact), "boards": len(scored),
                          "exact_rate": round(sum(exact) / max(1, len(scored)), 6),
                          "error": pooled(counts[arm]["stage"]),
                          "near": sum(1 for row, flag in paired
                                      if row["stage_displacement"] <= NEAR_CELLS and flag),
                          "far": sum(1 for row, flag in paired
                                     if row["stage_displacement"] > NEAR_CELLS and flag),
                          "decoded_exact": sum(1 for row in scored
                                               if row[f"{DECODE[arm]}_decoded_exact"]),
                          "decoded_wrong_cells": sum(row[f"{DECODE[arm]}_decoded_wrong"]
                                                     for row in scored),
                          "by_client": by_client(exact)}
    granted = {arm: {"exact_boards": sum(flags[arm]["granted"]), "boards": len(scored),
                     "exact_rate": round(sum(flags[arm]["granted"]) / max(1, len(scored)), 6),
                     "error": pooled(counts[arm]["granted"])}
               for arm in ("C", "J")}
    curve = {arm: {frame: {"error": pooled(counts[arm][frame]),
                           "exact_boards": sum(flags[arm][frame])}
                   for frame in ALL_FRAMES} for arm in ("C", "J")}

    j_gain = endpoints["J"]["exact_boards"] - endpoints["C"]["exact_boards"]
    m_gain = endpoints["J_M"]["exact_boards"] - endpoints["C"]["exact_boards"]
    c_m_gain = endpoints["C_M"]["exact_boards"] - endpoints["C"]["exact_boards"]
    no_loss = bool(granted["J"]["exact_boards"] >= GRANTED_FLOOR
                   and granted["J"]["error"] <= GRANTED_ERROR_CEILING)
    if not control["passed"]:
        verdict = "frame-robust-refusal"
    elif endpoints["J"]["exact_boards"] >= CARRY_BOARDS:
        verdict = "frame-robust-carries"
    elif endpoints["J"]["exact_boards"] >= MOVE_BOARDS and no_loss:
        verdict = "frame-robust-moves"
    elif endpoints["J"]["exact_boards"] >= MOVE_BOARDS:
        verdict = "frame-robust-trades-read"
    else:
        verdict = "frame-robust-inert"
    secondary = ("marginalisation-moves" if m_gain >= MOVE_BOARDS - CONTROL_STAGE
                 else "marginalisation-inert")

    report = {
        "instrument": "exp106-frame-robust", "card": "EXP-106", "card_commit": card_commit,
        "seed": channel.SEED, "space": read.SPACE,
        "declared": {"band_origin_cells": BAND_ORIGIN, "band_pitch": BAND_PITCH,
                     "draws": [list(draw) for draw in DRAWS], "arms": list(ARMS),
                     "fit_groups": fit_groups, "fit_boards": fit_boards,
                     "fit_cells_identity": fit_boards * channel.CELLS,
                     "fit_cells_band": fit_boards * len(DRAWS) * channel.CELLS,
                     "census_groups": census_groups, "census_boards": len(cases),
                     "frames": [list(frame) for frame in FRAMES], "marginal": list(MARGINAL),
                     "near_cells": NEAR_CELLS, "gate_boards": GATE_BOARDS, "gap": GAP,
                     "move_boards": MOVE_BOARDS, "carry_boards": CARRY_BOARDS,
                     "control_stage": CONTROL_STAGE, "control_granted": CONTROL_GRANTED,
                     "granted_floor": GRANTED_FLOOR,
                     "granted_error_ceiling": GRANTED_ERROR_CEILING,
                     "replay_margin": REPLAY,
                     "decoder": "EXP-082's committed exact support decode, imported unchanged"},
        "control": control,
        "fit": {"control_seconds": control_seconds, "robust_seconds": robust_seconds},
        "census": {"boards": len(rows), "reachable": len(scored),
                   "unsupported_truths": unsupported, "replay_failures": replay_failures},
        "endpoints": endpoints, "granted": granted,
        "split": {"near": {"boards": len(near), "C": endpoints["C"]["near"],
                           "J": endpoints["J"]["near"]},
                  "far": {"boards": len(far), "C": endpoints["C"]["far"],
                          "J": endpoints["J"]["far"]}},
        "curve": curve,
        "status": "scored" if control["passed"] else "void",
        "decision": {"verdict": verdict, "secondary": secondary,
                     "result_admissible": bool(control["passed"]),
                     "stage_gain_boards": j_gain,
                     "stage_gain_marginalisation_only": c_m_gain,
                     "stage_gain_with_marginalisation": m_gain,
                     "no_loss": no_loss,
                     "bars": {"move": MOVE_BOARDS, "carry": CARRY_BOARDS,
                              "granted_floor": GRANTED_FLOOR}},
        "boards": rows,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= declared_ceiling),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"verdict {verdict}: stage {endpoints['J']['exact_boards']} of {len(scored)} against the "
        f"control's {endpoints['C']['exact_boards']} (moves at {MOVE_BOARDS}, carries at "
        f"{CARRY_BOARDS}); granted {granted['J']['exact_boards']} against "
        f"{granted['C']['exact_boards']}; secondary {secondary}")
    if not control["passed"]:
        say("REFUSED: the control did not reproduce, so every arm number above is a diagnostic "
            "and not a result")
    say(f"report {path.as_posix()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--card-commit", default="")
    parser.add_argument("--fit-groups", type=int, default=FIT_GROUPS)
    parser.add_argument("--census-groups", type=int, default=CENSUS_GROUPS)
    parser.add_argument("--declared-ceiling", type=int, default=2400)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    require_bounded_job()
    fit_groups, census_groups = args.fit_groups, args.census_groups
    if args.smoke:
        fit_groups, census_groups = SMOKE["fit"], SMOKE["census"]
    evaluate(args.card_commit, args.output, fit_groups, census_groups, args.declared_ceiling)


if __name__ == "__main__":
    main()
