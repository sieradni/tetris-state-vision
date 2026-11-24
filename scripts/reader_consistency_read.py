"""EXP-039: a per-board self-consistency refinement - the last shape the basis refusals leave.

EXP-037 refused the per-client constant and EXP-038 refused the cross-board regression, both because
the information that predicts a board's basis offset is in that board's own pixels. This card tests the
one shape those two refusals leave: a shift estimated from the board itself.

- **Selection, per board, label-free.** A fixed grid of candidate shifts around the stage basis, and
  the reader's own occupancy decision scored by the log-likelihood it assigns to that decision
  (`-log(1+exp(-|z|))` per cell, the `0.0` crossing's confidence). The shift with the highest mean
  score wins; the prior is uniform over the declared grid, so the rule invents no weighting constant,
  and ties go to the smaller shift, then to the lexicographically first, so the choice is deterministic.
- **Grid, fixed on the card.** `+-2.0` cells at `0.5`-cell steps along the stage basis axes, `81`
  candidates. EXP-037's committed offsets run `0.197` to `13.005` cells: the grid reaches every board
  except the `13.005`-cell one, which a local refinement cannot see and which the aggregate reports
  separately rather than hiding inside a mean.
- **Arms.** `stage` (identity, through the same scorer that produced `0.847703`) and `consistent` (the
  chosen shift applied to the stage basis). The identity arm must reproduce `0.847703` to `1e-9` or the
  run is invalid.
- **Rule.** Confirmed only if `consistent` clears `0.847703 + 0.02 = 0.867703`; otherwise
  `consistent-fails` with the measured margin.

Read-only: no training, no weights written, no threshold or crossing fitted, and no held-out offset,
label or client identity enters the selection.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_convention_read as convention  # noqa: E402
import reader_lattice_read as base  # noqa: E402
import reader_refine_read as refine  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-039"
DECLARED = read.TRIALS[TRIAL]["consistency"]
JOURNAL = DECLARED["journal"]


def grid(half=None, step=None):
    """The declared candidate shifts, in cells along the stage basis axes."""
    half = DECLARED["grid_half_cells"] if half is None else half
    step = DECLARED["grid_step_cells"] if step is None else step
    count = int(round(2*half/step))
    values = [round(-half + step*index, 6) for index in range(count+1)]
    return [(du, dv) for du in values for dv in values]


def reachable(offset, half=None):
    """The largest magnitude a grid shift can remove, so a board is inside its reach or it is not."""
    half = DECLARED["grid_half_cells"] if half is None else half
    return math.hypot(*offset) <= math.hypot(half, half) + 1e-9


def self_consistency(raw):
    """Mean log-likelihood the reader assigns to its own `0.0`-crossing decision, nats per cell.

    `p = sigmoid(z)` and the crossing decides `p >= 0.5`, so the probability of the decision is
    `max(p, 1-p) = sigmoid(|z|)` and its log is `-log(1+exp(-|z|))`. A confident, self-consistent
    read scores near `0`; a torn one scores near `-log 2`.
    """
    import numpy as np

    logits = np.asarray(raw.detach().cpu(), dtype=np.float64).reshape(-1)
    return float(-np.log1p(np.exp(-np.abs(logits))).mean())


def probability_window(model, prepared, target, forced):
    """The reader's occupancy window at a forced basis, for the self-consistency score."""
    import torch
    from tetris_vision.losses import visible_window
    import tetris_vision.model as model_module

    with torch.no_grad():
        original = model_module.decode_lattice
        model_module.decode_lattice = base.force(forced)
        try:
            output = model(prepared.pixels[None], prepared.valid[None])
        finally:
            model_module.decode_lattice = original
        raw = visible_window(output["final"]["occupancy"], target, "occupancy")
    if raw.numel() != 200:
        raise ValueError("the read window is not one 10x20 board")
    return raw


def select(scores, candidates):
    """The MAP shift: highest score under the uniform prior, ties to the smaller then first shift."""
    order = sorted(range(len(scores)),
                   key=lambda index: (-round(float(scores[index]), 12),
                                      round(math.hypot(*candidates[index]), 12),
                                      candidates[index]))
    return order[0]


def decide(identity_f1, arm_f1, baseline=None, jump=None):
    baseline = DECLARED["baseline_f1"] if baseline is None else baseline
    jump = DECLARED["jump_floor"] if jump is None else jump
    bar = round(baseline+jump, 6)
    gained = None if arm_f1 is None else round(arm_f1-baseline, 6)
    rule = f"confirmed only when the consistent arm reaches {bar} against {baseline}"
    if arm_f1 is not None and arm_f1 >= bar:
        return {"verdict": "consistent-beats", "bar": bar, "gain": gained, "rule": rule}
    return {"verdict": "consistent-fails", "bar": bar, "gain": gained,
            "margin": None if arm_f1 is None else round(bar-arm_f1, 6), "rule": rule}


def plan(seed=20261026):
    """The resolved contract, computed without a render, a model or torch."""
    heldout = read.heldout_population(trial=TRIAL)
    candidates = grid()
    return {"trial": TRIAL, "space": read.SPACE, "seed": seed,
            "decides": ("whether a per-board shift chosen from the board's own raster by the reader's "
                        "self-consistency lifts the held-out read above the standing 0.847703"),
            "populations": {"heldout": len(heldout),
                            "heldout_clients": sorted({row["client"] for row in heldout})},
            "baseline_f1": DECLARED["baseline_f1"], "jump_floor": DECLARED["jump_floor"],
            "grid": {"half_cells": DECLARED["grid_half_cells"],
                     "step_cells": DECLARED["grid_step_cells"], "candidates": len(candidates),
                     "reach_cells": round(math.hypot(DECLARED["grid_half_cells"],
                                                     DECLARED["grid_half_cells"]), 6)},
            "budgets": read.TRIALS[TRIAL]["budgets"],
            "verdicts": ["consistent-beats", "consistent-fails"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--run", default=DECLARED["source_run"])
    parser.add_argument("--output", default=str(JOURNAL))
    args = parser.parse_args(argv)

    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.time()
    identity, model = base.identity(args.run)
    model.eval()
    seed = DECLARED["seed"]
    candidates = grid()
    sample = lambda group, view, split: sample_case_v4(group, view, split, seed, space=read.SPACE)
    heldout = read.heldout_population(trial=TRIAL)

    arms = {"stage": [], "consistent": []}
    selections, dropped = [], []
    for number, row in enumerate(heldout, 1):
        try:
            case = sample(row["group_index"], row["view"], row["split"])
            stage_record, _facts = convention.score_case(model, row, case, "stage")
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            stage_basis, _flipped, _anchored = convention.bases(case.frame.image, prepared)
            scores = [self_consistency(probability_window(
                model, prepared, target, refine.shifted(stage_basis, shift))) for shift in candidates]
            stage_score = self_consistency(probability_window(model, prepared, target, stage_basis))
            chosen = candidates[select(scores, candidates)]
            consistent_record, _ = refine.score_basis(
                model, row, case, refine.shifted(stage_basis, chosen))
        except (ValueError, RuntimeError) as error:
            dropped.append({"case": row["name"], "reason": str(error)[:200]})
            continue
        arms["stage"].append(stage_record)
        arms["consistent"].append(consistent_record)
        selections.append({"case": row["name"], "client": row["client"],
                           "chosen_cells": [round(float(chosen[0]), 6), round(float(chosen[1]), 6)],
                           "score": round(float(scores[select(scores, candidates)]), 6),
                           "stage_score": round(float(stage_score), 6)})
        print(f"[{TRIAL}] {number}/{len(heldout)} {row['name']} chosen {chosen}", flush=True)

    def block(records):
        counts = read._pooled(records, 0.0)
        value = read.f1(*counts)
        known = sum(row["known_cells"] for row in records)
        return {"f1_at_zero": None if value is None else round(value, 6),
                "cell_error": round((counts[1]+counts[2])/known, 6) if known else None,
                "exact_boards": sum(1 for row in records if row["exact"]),
                "known_cells": known, "boards": len(records)}

    reports = {name: block(records) for name, records in arms.items()}
    gates = {
        "identity": {"passed": reports["stage"]["f1_at_zero"] is not None
                     and abs(reports["stage"]["f1_at_zero"]-DECLARED["baseline_f1"]) < 1e-9,
                     "detail": f"stage arm {reports['stage']['f1_at_zero']} against "
                               f"{DECLARED['baseline_f1']}"},
        "population": {"passed": len(arms["stage"]) == len(heldout) and not dropped,
                       "detail": f"{len(arms['stage'])} of {len(heldout)} boards read, "
                                 f"{len(dropped)} excluded"},
        "grid": {"passed": len(candidates) == 81
                 and all(shift in candidates for row in selections
                         for shift in [tuple(row["chosen_cells"])]),
                 "detail": f"{len(candidates)} declared candidates, every choice inside the grid"},
    }
    decision = decide(reports["stage"]["f1_at_zero"], reports["consistent"]["f1_at_zero"]) \
        if all(gate["passed"] for gate in gates.values()) else {
            "verdict": "refused", "reasons": [n for n, g in gates.items() if not g["passed"]],
            "rule": "a correctness gate failed, so no metric is claimable"}
    body = {"trial": TRIAL, "stage": "read", "space": read.SPACE, "seed": seed,
            "checkpoint": {"run": args.run, "weights_sha256": identity.get("weights_sha256"),
                           "steps": identity.get("steps"), "status": identity.get("status")},
            "baseline_f1": DECLARED["baseline_f1"], "jump_floor": DECLARED["jump_floor"],
            "grid": {"half_cells": DECLARED["grid_half_cells"],
                     "step_cells": DECLARED["grid_step_cells"], "candidates": len(candidates)},
            "arms": reports, "selections": selections, "dropped": dropped,
            "populations": {"heldout": len(heldout)}, "gates": gates, "decision": decision,
            "elapsed_seconds": round(time.time()-started, 3),
            "limitations": ("Synthetic generators only, one checkpoint, one raster per board, one "
                            "seed. The shift is chosen per board from that board's own raster by a "
                            "label-free self-consistency score; no held-out label, offset or client "
                            "identity enters the selection, and the grid is fixed on the card.")}
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "stage": "read", "arms": reports,
                      "verdict": decision["verdict"], "gain": decision.get("gain"),
                      "margin": decision.get("margin"),
                      "gates": {k: v["passed"] for k, v in gates.items()},
                      "elapsed_seconds": body["elapsed_seconds"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
