#!/usr/bin/env python
"""EXP-053 (plan step 0c, re-issue): the fit-health audit, on the fit's own committed evaluations.

Replaces EXP-051 (V-286). The read was sound; the *trajectory* was not. EXP-051 took its trend from
`curve.jsonl`, which records one training board's loss per step, so every window mean was dominated by
which boards landed in it - its own decile table wanders by a factor of nine inside one decade, and it
branched a verdict on the sign of that. Each run already commits something better: `evaluations.jsonl`
holds an actual evaluation every `128` steps over `24` development images and the training branch,
with a cell accuracy over all their known cells. That is a generalization trajectory with a measured
standard error, which is what this audit wanted in the first place.

Everything else is EXP-051's, unedited: the mix-versus-held-out read (`36` training cases and `15`
held-out boards per fit, one own-lattice forward each, blind), the reliability table, and the pricing
of the held-out error against EXP-049's requirement `0.000870657`.

The verdict is a declared four-band rule over the evaluation trajectory and the mix/held-out contrast,
so the answer says whether more steps, a better fit, or the held-out corpus is the constraint.

Read-only: no training, no weights written, no fit, no checkpoint produced, no threshold set from a
label.

    .venv/Scripts/python.exe scripts/exp053_fit_health.py --plan
    .venv/Scripts/python.exe scripts/exp053_fit_health.py --output runs/exp053-health.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import numpy as np  # noqa: E402

import reader_structured_decode as sdec  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-053"
# The admitted read population is the preceding card trial's rule: three clients of five boards each.
POPULATION_TRIAL = "EXP-046"
ROWS, COLUMNS = 20, 10
CELLS = ROWS*COLUMNS

REQUIREMENT = 0.000870657
REQUIREMENT_INTERVAL = [0.000721040, 0.001087281]

DECLARED = {
    "trial": TRIAL,
    "replaces": "EXP-051",
    "space": read.SPACE,
    "seed": 20261026,
    "max_side": read.MAX_SIDE,
    "requirement": REQUIREMENT,
    "requirement_interval": REQUIREMENT_INTERVAL,
    "mix_cases": 36,
    "heldout_cases": 15,
    "declared_board_reads": 102,          # (36 + 15) x 2 fits, one own-lattice forward each
    "bins": 10,
    "checkpoints": [
        {"name": "incumbent-m2-192-1024", "run": "runs/exp026-fit", "sha_prefix": "a9fcba2c124b",
         "role": "the standing reader: M2, trunk 192, 1,024 steps, v4m corpus"},
        {"name": "d240-1024", "run": "runs/exp044-d240-fit", "sha_prefix": "f2c7bbd16546",
         "role": "trunk 240 at 1,024 steps, the measured stage-lattice baseline"},
    ],
    # The trajectory is the run's own committed evaluation record, not its per-step loss series.
    "evaluation_file": "evaluations.jsonl",
    "trajectory": {"cells_per_image": 200, "peak_drop": 0.02, "last_delta": 0.01},
    "verdict_bands": {
        "overfitting": "the last development accuracy sits more than `peak_drop` below the run's own "
                       "peak - the budget moved the fit away from its best generalization",
        "budget-limited": "the last evaluation gains at least `last_delta` over the one before it - "
                          "steps are still buying generalization",
        "fit-limited": "the trajectory is flat and the mix per-cell error exceeds half the held-out "
                       "error - the fit cannot reproduce what it was shown",
        "corpus-limited": "the trajectory is flat and the fit reproduces its mix well below the "
                          "held-out error - the wall is the held-out corpus",
    },
}


def plan():
    """Everything the run will claim, before it reads a board or an evaluation record."""
    return {"trial": TRIAL, "replaces": DECLARED["replaces"],
            "checkpoints": [c["name"] for c in DECLARED["checkpoints"]],
            "mix_cases": DECLARED["mix_cases"], "heldout_cases": DECLARED["heldout_cases"],
            "declared_board_reads": DECLARED["declared_board_reads"],
            "requirement": REQUIREMENT, "requirement_interval": REQUIREMENT_INTERVAL,
            "bins": DECLARED["bins"], "trajectory_source": DECLARED["evaluation_file"],
            "trajectory": DECLARED["trajectory"], "verdict_rule": DECLARED["verdict_bands"],
            "no_fit": True, "no_checkpoint_produced": True}


def log_loss(probabilities, labels, known):
    """Mean binary cross-entropy over known cells, at the natural logarithm (nats per cell)."""
    p = np.clip(np.asarray(probabilities, np.float64)[known], 1e-6, 1-1e-6)
    y = np.asarray(labels, np.float64)[known]
    return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))) if y.size else None


def calibration(probabilities, labels, known, bins=DECLARED["bins"]):
    """Reliability in equal-width bins: what the head promises against what the board holds."""
    p = np.asarray(probabilities, np.float64)[known]
    y = np.asarray(labels, np.float64)[known].astype(bool)
    edges = np.linspace(0.0, 1.0, bins+1)
    rows, error = [], 0.0
    for index in range(bins):
        low, high = edges[index], edges[index+1]
        mask = (p >= low) & (p < high) if index < bins-1 else (p >= low) & (p <= high)
        count = int(mask.sum())
        if not count:
            rows.append({"low": round(float(low), 3), "high": round(float(high), 3),
                         "count": 0, "mean_probability": None, "observed_rate": None})
            continue
        mean_p = float(p[mask].mean())
        observed = float(y[mask].mean())
        error += count/max(p.size, 1)*abs(mean_p-observed)
        rows.append({"low": round(float(low), 3), "high": round(float(high), 3), "count": count,
                     "mean_probability": round(mean_p, 6),
                     "observed_rate": round(observed, 6)})
    return {"bins": rows, "count": int(p.size),
            "base_rate": round(float(y.mean()), 6) if y.size else None,
            "expected_calibration_error": round(error, 6)}


def trajectory(run):
    """The run's committed evaluation record: what its generalization did across its own budget.

    Each point is an evaluation over the declared development probe images and the training branch,
    with a cell accuracy. `standard_error` is the binomial error of the last development point over
    `images x cells_per_image` cells - an upper bound on the cell count, so a lower bound on the error,
    which is the honest direction for a claim about significance.
    """
    path = Path(run)/DECLARED["evaluation_file"]
    if not path.is_file():
        return {"present": False, "points": 0, "reason": f"{path} is missing"}
    points = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        development = row.get("development") or {}
        training = row.get("training") or {}
        if development.get("cell_accuracy") is None:
            continue
        points.append({"step": int(row["step"]),
                       "development": float(development["cell_accuracy"]),
                       "training": (float(training["cell_accuracy"])
                                    if training.get("cell_accuracy") is not None else None),
                       "development_images": development.get("images"),
                       "development_loss": development.get("loss")})
    if len(points) < 3:
        return {"present": False, "points": len(points),
                "reason": f"{path} carries fewer than three evaluations"}
    series = [point["development"] for point in points]
    peak_index = max(range(len(series)), key=lambda index: series[index])
    last, previous = series[-1], series[-2]
    cells = (points[-1]["development_images"] or 0)*DECLARED["trajectory"]["cells_per_image"]
    standard_error = math.sqrt(max(last*(1-last), 0.0)/cells) if cells else None
    delta = last-previous
    return {"present": True, "points": len(points),
            "first_step": points[0]["step"], "last_step": points[-1]["step"],
            "series": [{"step": point["step"], "development": round(point["development"], 6),
                        "training": (None if point["training"] is None
                                     else round(point["training"], 6))} for point in points],
            "first": round(series[0], 6), "last": round(last, 6),
            "peak": round(series[peak_index], 6), "peak_step": points[peak_index]["step"],
            "delta_from_peak": round(series[-1]-series[peak_index], 6),
            "last_delta": round(delta, 6),
            "cells": cells, "standard_error": None if standard_error is None
            else round(standard_error, 6),
            "last_z": None if not standard_error else round(delta/standard_error, 4),
            "descending": bool(series[-1] <= series[peak_index]-DECLARED["trajectory"]["peak_drop"])}


def read_cases(entry, rows, split):
    """One own-lattice forward per board; the model's own learned lattice, no labels in the path."""
    from tetris_vision.losses import targets_for, visible_window
    from tetris_vision.preprocess import prepare_image
    from m2_stream_v4 import sample_case_v4
    import torch

    identity, model = sdec.base.identity(entry["run"])
    model.eval()
    records, excluded = [], []
    for row in rows:
        case = sample_case_v4(row["group_index"], row["view"], split, DECLARED["seed"],
                              space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=DECLARED["max_side"])
        target = targets_for(case.frame.state, prepared)
        try:
            with torch.no_grad():
                occupancy = model(prepared.pixels[None], prepared.valid[None])["final"]["occupancy"]
            window = visible_window(occupancy, target, "occupancy")
        except (ValueError, RuntimeError) as error:
            excluded.append({"case": row["name"], "reason": str(error)[:200]})
            continue
        if window.numel() != CELLS:
            excluded.append({"case": row["name"], "reason": "the read window is not one 10x20 board"})
            continue
        logits = window.reshape(ROWS, COLUMNS).detach().numpy().astype(np.float64)
        labels = target["occupied"].reshape(ROWS, COLUMNS).numpy().astype(bool)
        known = target["known"].reshape(ROWS, COLUMNS).numpy().astype(bool)
        if not known.any():
            excluded.append({"case": row["name"], "reason": "no known cell at the reader's scale"})
            continue
        board = logits >= 0.0
        tp = int((board & labels & known).sum())
        fp = int((board & ~labels & known).sum())
        fn = int((~board & labels & known).sum())
        records.append({"case": row["name"], "logits": logits, "labels": labels, "known": known,
                        "true_positive": tp, "false_positive": fp, "false_negative": fn,
                        "cells_wrong": int(((board != labels) & known).sum()),
                        "known_cells": int(known.sum()),
                        "exact_board": bool(((board == labels) | ~known).all())})
    return identity, records, excluded


def summarise(records):
    cells_wrong = sum(row["cells_wrong"] for row in records)
    known_cells = sum(row["known_cells"] for row in records)
    tp = sum(row["true_positive"] for row in records)
    fp = sum(row["false_positive"] for row in records)
    fn = sum(row["false_negative"] for row in records)
    denominator = 2*tp+fp+fn
    losses = [log_loss(1.0/(1.0+np.exp(-row["logits"])), row["labels"], row["known"])
              for row in records]
    return {
        "cases": len(records), "known_cells": known_cells, "cells_wrong": cells_wrong,
        "per_cell_error": round(cells_wrong/known_cells, 9) if known_cells else None,
        "exact_boards": sum(1 for row in records if row["exact_board"]),
        "f1_at_zero": 0.0 if not denominator else round(2*tp/denominator, 6),
        "log_loss": round(float(np.mean([value for value in losses if value is not None])), 6)
                    if losses else None,
    }


def calibrate(records, bins=DECLARED["bins"]):
    """Pool every board's known cells into one reliability table (the curve's nominal error)."""
    probabilities = np.concatenate([(1.0/(1.0+np.exp(-row["logits"])))[row["known"]]
                                    for row in records])
    labels = np.concatenate([row["labels"][row["known"]] for row in records])
    return calibration(probabilities.reshape(-1, 1), labels.reshape(-1, 1),
                       np.ones((labels.size, 1), bool), bins=bins)


def decide(health):
    """The pre-registered four-band rule over the evaluation trajectory and the mix/held-out read."""
    mix, heldout = health["mix"]["per_cell_error"], health["heldout"]["per_cell_error"]
    trajectory = health["trajectory"]
    gap = round(heldout/mix, 6) if mix else None
    if trajectory["descending"]:
        verdict = "overfitting"
    elif trajectory["last_delta"] >= DECLARED["trajectory"]["last_delta"]:
        verdict = "budget-limited"
    elif mix is not None and mix > 0.5*heldout:
        verdict = "fit-limited"
    else:
        verdict = "corpus-limited"
    return {"verdict": verdict, "mix_per_cell_error": mix, "heldout_per_cell_error": heldout,
            "gap_ratio": gap, "delta_from_peak": trajectory["delta_from_peak"],
            "last_delta": trajectory["last_delta"], "peak": trajectory["peak"],
            "last": trajectory["last"], "standard_error": trajectory["standard_error"],
            "expected_calibration_error":
                health["heldout_calibration"]["expected_calibration_error"],
            "ratio_to_requirement": round(heldout/REQUIREMENT, 6) if heldout else None,
            "rule": ("`overfitting` iff the last development accuracy is at least "
                     f"{DECLARED['trajectory']['peak_drop']} below the run's peak; else "
                     "`budget-limited` iff the last evaluation gains at least "
                     f"{DECLARED['trajectory']['last_delta']} over the previous one; else "
                     "`fit-limited` iff the mix per-cell error exceeds half the held-out error; else "
                     "`corpus-limited`")}


def gates(healths, excluded, reads):
    blocks = {}
    blocks["population"] = {
        "passed": bool(reads == DECLARED["declared_board_reads"] and not excluded
                       and all(h["mix"]["cases"] == DECLARED["mix_cases"]
                               and h["heldout"]["cases"] == DECLARED["heldout_cases"]
                               for h in healths)),
        "detail": (f"{reads} board reads (declared {DECLARED['declared_board_reads']}), "
                   f"{len(excluded)} exclusions, mix/held-out "
                   f"{[(h['mix']['cases'], h['heldout']['cases']) for h in healths]}")}
    blocks["identity"] = {
        "passed": all(h["identity"]["sha_prefix_ok"] for h in healths),
        "detail": "; ".join(f"{h['name']} {h['identity']['weights_sha256'][:12]}"
                            f"{'' if h['identity']['sha_prefix_ok'] else ' MISMATCH'}" for h in healths)}
    blocks["trajectory_present"] = {
        "passed": all(h["trajectory"]["present"] and h["trajectory"]["points"] >= 3
                      and h["trajectory"]["last_step"] == h["identity"]["steps"]
                      for h in healths),
        "detail": "; ".join(f"{h['name']} {h['trajectory']['points']} evaluations to step "
                            f"{h['trajectory']['last_step']} vs {h['identity']['steps']} trained"
                            for h in healths)}
    blocks["trend_resolved"] = {
        "passed": all(h["trajectory"]["standard_error"] is not None
                      and h["trajectory"]["cells"] > 0 for h in healths),
        "detail": "; ".join(f"{h['name']} last delta {h['trajectory']['last_delta']} against a "
                            f"standard error of {h['trajectory']['standard_error']} over "
                            f"{h['trajectory']['cells']} cells" for h in healths)}
    closing = []
    for h in healths:
        for label, block in (("mix", h["mix"]), ("heldout", h["heldout"])):
            if block["per_cell_error"] is None:
                closing.append(f"{h['name']}/{label}/null-error")
            if block["exact_boards"] and block["cells_wrong"]:
                closing.append(f"{h['name']}/{label}/exact-with-errors")
        for label in ("mix_calibration", "heldout_calibration"):
            table = h[label]
            if sum(row["count"] for row in table["bins"]) != table["count"]:
                closing.append(f"{h['name']}/{label}/bins-do-not-close")
            if not 0.0 <= table["expected_calibration_error"] <= 1.0:
                closing.append(f"{h['name']}/{label}/ece-out-of-range")
    blocks["accounting"] = {
        "passed": not closing,
        "detail": f"{len(closing)} accounting failures"+(f": {closing[:3]}" if closing else "")}
    populated = []
    for h in healths:
        decision = h["decision"]
        for key in ("verdict", "mix_per_cell_error", "heldout_per_cell_error", "gap_ratio",
                    "delta_from_peak", "last_delta", "standard_error",
                    "expected_calibration_error", "ratio_to_requirement"):
            if decision.get(key) is None:
                populated.append(f"{h['name']}/{key}")
    blocks["verdict_populated"] = {
        "passed": not populated,
        "detail": "every headline quantity is measured"+(f"; null: {populated[:4]}"
                                                         if populated else "")}
    arithmetic = all(h["decision"]["ratio_to_requirement"]
                     == round(h["heldout"]["per_cell_error"]/REQUIREMENT, 6) for h in healths)
    blocks["requirement_priced"] = {
        "passed": bool(arithmetic and all(h["requirement"] == REQUIREMENT for h in healths)),
        "detail": f"held-out error priced against {REQUIREMENT}, arithmetic "
                  f"{'consistent' if arithmetic else 'inconsistent'}"}
    return blocks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--output", default="runs/exp053-health.json")
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    started = time.time()
    heldout = read.heldout_population(trial=POPULATION_TRIAL)
    mix = read.training_population()
    mix_rows = [{"group_index": row["group_index"], "view": row["view"],
                 "name": row["name"]} for row in mix]
    healths, excluded, reads = [], [], 0
    for entry in DECLARED["checkpoints"]:
        identity, mix_records, mix_skipped = read_cases(entry, mix_rows, "training")
        _, heldout_records, heldout_skipped = read_cases(entry, heldout, heldout[0]["split"])
        excluded += mix_skipped+heldout_skipped
        reads += len(mix_records)+len(heldout_records)
        record = {
            "name": entry["name"], "run": entry["run"], "role": entry["role"],
            "requirement": REQUIREMENT,
            "identity": {"weights_sha256": identity["weights_sha256"],
                         "architecture": identity["architecture"], "steps": identity["steps"],
                         "status": identity["status"],
                         "sha_prefix_ok": identity["weights_sha256"].startswith(entry["sha_prefix"])},
            "mix": summarise(mix_records), "heldout": summarise(heldout_records),
            "mix_calibration": calibrate(mix_records),
            "heldout_calibration": calibrate(heldout_records),
            "trajectory": trajectory(entry["run"]),
        }
        record["decision"] = decide(record)
        record["head_structure"] = {
            "boards_with_errors": sum(1 for row in heldout_records if row["cells_wrong"]),
            "errors_per_errored_board": round(
                sum(row["cells_wrong"] for row in heldout_records)
                /max(sum(1 for row in heldout_records if row["cells_wrong"]), 1), 6),
            "worst_board_errors": max((row["cells_wrong"] for row in heldout_records), default=0),
        }
        healths.append(record)
    blocks = gates(healths, excluded, reads)
    green = all(block["passed"] for block in blocks.values())
    lines = [f"{h['name']}: mix {h['mix']['per_cell_error']} vs held-out "
             f"{h['heldout']['per_cell_error']} ({h['decision']['ratio_to_requirement']}x the "
             f"requirement), development accuracy {h['trajectory']['first']} -> "
             f"{h['trajectory']['last']} with a peak of {h['trajectory']['peak']} at step "
             f"{h['trajectory']['peak_step']}, ECE "
             f"{h['decision']['expected_calibration_error']} -> {h['decision']['verdict']}"
             for h in healths]
    body = {
        "trial": TRIAL,
        "step": "0c fit-health audit (re-issue of EXP-051)",
        "question": ("Is each committed fit's residual the budget's, the fit's, or the held-out "
                     "corpus's - measured in the per-cell error, the committed evaluation "
                     "trajectory, and the calibration the price curve consumes?"),
        "answer": "; ".join(lines),
        "requirement": REQUIREMENT,
        "requirement_interval": REQUIREMENT_INTERVAL,
        "fits": healths,
        "excluded": excluded,
        "work": {"board_reads": reads, "declared_board_reads": DECLARED["declared_board_reads"],
                 "mix_cases": len(mix_rows), "heldout_cases": len(heldout)},
        "gates": blocks,
        "gate_green": green,
        "elapsed_seconds": round(time.time()-started, 3),
        "plan": plan(),
        "limits": [
            "one forward per board at the model's own lattice; no stage read and no constraint",
            "the mix is the declared training population (12 groups x 3 views), not the exact "
            "per-step draw sequence, so 'mix error' evaluates the corpus, not the steps",
            "the trajectory is the run's committed evaluation record over its declared probe images, "
            "which is not the same population as the 15 held-out boards",
            "the standard error treats images x 200 as the cell count, an upper bound, so it is a "
            "lower bound on the true error of a development point",
            "no fit is run and no checkpoint is produced; this instrument reads committed artifacts",
        ],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": args.output, "answer": body["answer"], "gate_green": green,
                      "gates": {name: block["passed"] for name, block in blocks.items()},
                      "elapsed_seconds": body["elapsed_seconds"]}, indent=2))
    return 0 if green else 1


if __name__ == "__main__":
    raise SystemExit(main())
