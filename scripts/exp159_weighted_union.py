"""EXP-159: does a declared weight on the same-kind cells hold its clients and keep the corpus's gain?

EXP-158 fitted one head on both populations at once and measured the trade: the corpus's `fourwide` gain came with
`fourtris` and `blueprint` below their same-kind levels, because the same-kind block was only `7.6%` of the fitted
cells. This card moves that balance and nothing else: one head, the same `1,418,400` visible cells, and a declared
weight `w` on the same-kind cells taken from a ladder fixed before the run.

The fit is the line's own standardised penalised-Newton step. `w` multiplies a cell's likelihood contribution and
the L2 penalty is scaled by the design's mean weight, so regularisation per effective cell is constant and `w = 1`
is bit-identical to EXP-158's objective. That case is the card's control rung, and the gate checks it against
EXP-158's recorded number before any claim.

Nothing is added to the read: the fit, the decision pass and the gate are imported from EXP-156, and the corpus
read from EXP-157, so the baseline and the reproduced refit are the same objects those cards banked.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
from power_check import measure  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.holdout_v4 import split_groups  # noqa: E402
from exp135_head_at_frame import f1  # noqa: E402
from exp139_surface_distillation import LAMBDA, TOLERANCE, ITERATIONS, Features  # noqa: E402
from exp156_fit_scale import (BOARDS, REPRO_BOARDS, REPRO_SEED, REPRO_STRIDE,  # noqa: E402
                              cell_rows, fit_head, median, predict, read_fit_block, score)
from exp157_corpus_kind import (CORPUS_SEED, GROUPS, VIEWS, read_corpus_block)  # noqa: E402

DECISION_BOARDS = 3*BOARDS      # the card's widened deciding population, per held-out client
WEIGHTS = (4, 16, 64)           # the declared ladder, fixed in the card before the run
CONTROL = 1                     # the bit-identical control rung, not a claim
MARGIN = 0.050                  # pooled and `fourwide` bar, above `0.039942` and `0.032613`
HOLD = 0.020                    # the two held clients' non-inferiority margin
EXP158_UNION_POOLED = 0.5676362609432364   # EXP-158's `union_7452` on the line's 120 boards
BAR = {
    "frame": "own",
    "record_fit_boards": 540,
    "record_pooled_f1": 0.5400303927057506,
    "record_board_median": 0.616516,
    "record_client_median": {"realmatch_fourtris": 0.708277,
                             "realmatch_fourwide": 0.401248,
                             "realmatch_blueprint": 0.687293},
    "baseline_pooled_f1": 0.4556379977009091,
    "margin": MARGIN,
    "hold": HOLD,
    "deciding_boards": DECISION_BOARDS,
    "gate_boards": BOARDS,
    "weights": list(WEIGHTS),
    "control_weight": CONTROL,
    "selection_rule": ("the smallest weight whose rung meets all four components; if none does, the claim is"
                       " refused and no weight is claimed"),
    "corpus_cases": GROUPS*len(VIEWS),
    "resolvable": {"unit": "case", "gate_cases": BOARDS*3, "gate_mde": 0.039942,
                   "gate_sd": 0.219968, "cases": DECISION_BOARDS*3,
                   "mde": 0.032613,  # 0.219968/sqrt(360) x 2.813067, worst-case prior spread
                   "note": ("EXP-158's arm resolved `0.039942` on `240` boards from a spread of `0.219968`;"
                            " this card widens the deciding population to `360` boards (`0.032613`) and"
                            " writes every bar above `0.039942`")},
    "note": ("every bar is read on the card's `360`-board population against this run's own reproduced"
             " same-kind refit on the same boards; the gate proves that object is the record's read"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def union_design(same, corpus):
    """The union's standardised design, its targets, and which rows are the same-kind block.

    The same-kind block is every training client's own block, so it enters once per client - the defect EXP-158's
    second attempt hit and fixed. The corpus contributes every case it read, because every rung fits the same
    `1,418,400` cells and only their weights differ.
    """
    rows, targets, marks = [], [], []
    for block in same.values():
        features = cell_rows(block["features"]).astype(np.float64)[block["visible"].ravel()]
        rows.append(features)
        targets.append(block["truth"][block["visible"]].astype(np.float64))
        marks.append(np.ones(features.shape[0], dtype=bool))
    case = corpus["v4b"]
    features = cell_rows(case["features"]).astype(np.float64)[case["visible"].ravel()]
    rows.append(features)
    targets.append(case["truth"][case["visible"]].astype(np.float64))
    marks.append(np.zeros(features.shape[0], dtype=bool))
    design = np.concatenate(rows)
    del rows
    target = np.concatenate(targets)
    mask = np.concatenate(marks)
    mean, deviation = design.mean(0), design.std(0)+1e-9
    design -= mean
    design /= deviation
    return design, target, mask, mean, deviation


def fit_weighted(design, target, mask, weight, lam=LAMBDA, iterations=ITERATIONS, tolerance=TOLERANCE):
    """`fit_logistic` with a declared per-cell weight and a penalty scaled by the design's mean weight.

    At `weight = 1` every operation reduces to the line's own unweighted fit: the penalty is `lam`, the residual is
    `probabilities - target`, and the curvature is `probabilities*(1-probabilities) + 1e-9`.
    """
    cell_weight = np.where(mask, float(weight), 1.0)
    scale = float(cell_weight.mean())
    augmented = np.concatenate((design, np.ones((design.shape[0], 1))), axis=1)
    penalty = np.full(augmented.shape[1], lam*scale)
    penalty[-1] = 1e-9
    parameters = np.zeros(augmented.shape[1])
    step = 0
    for step in range(iterations):
        scores = augmented @ parameters
        probabilities = 1.0/(1.0+np.exp(-scores))
        gradient = augmented.T @ (cell_weight*(probabilities-target))+penalty*parameters
        curvature = cell_weight*probabilities*(1.0-probabilities)+1e-9
        hessian = (augmented*curvature[:, None]).T @ augmented+np.diag(penalty)
        update = np.linalg.solve(hessian, gradient)
        parameters = parameters-update
        if float(np.max(np.abs(update))) < tolerance:
            break
    del augmented
    return parameters[:-1], float(parameters[-1]), step+1, int(cell_weight.shape[0]), scale


def head_from(design, target, mask, weight, mean, deviation):
    coefficients, bias, steps, cells, scale = fit_weighted(design, target, mask, weight)
    predictions = design @ coefficients+bias > 0
    return {"mean": mean, "deviation": deviation, "weight": coefficients, "bias": bias,
            "iterations": steps, "cells": cells, "weight_scale": scale,
            "train_f1": float(f1(target > 0.5, predictions))}


def totals_for(rows, base_pooled, pooled, names, heads):
    clients = sorted({row["client"] for row in rows})
    out = {"deployed": {"pooled_f1": base_pooled,
                        "board_median": median([row["f1_base"] for row in rows]),
                        "client_median": {client: median([row["f1_base"] for row in rows
                                                         if row["client"] == client])
                                          for client in clients}}}
    for name in names:
        out[name] = {"pooled_f1": pooled[name],
                     "board_median": median([row["f1"][name] for row in rows]),
                     "client_median": {client: median([row["f1"][name] for row in rows
                                                       if row["client"] == client])
                                      for client in clients},
                     "weight": heads[name]["weight_value"],
                     "iterations": heads[name]["iterations"],
                     "cells": heads[name]["cells"],
                     "penalty_scale": heads[name]["weight_scale"],
                     "train_f1": heads[name]["train_f1"]}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--groups", type=int, default=GROUPS)
    parser.add_argument("--weights", default=",".join(str(weight) for weight in WEIGHTS))
    parser.add_argument("--seed", type=int, default=CORPUS_SEED)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp159-weighted-union.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    weights = sorted({int(value) for value in arguments.weights.split(",") if value.strip()})

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    capture = Features(read.model)
    started = time.perf_counter()

    same = read_fit_block(capture, read, REPRO_SEED, REPRO_STRIDE, REPRO_BOARDS)
    repro_name = f"repro_{REPRO_BOARDS*len(same)}"
    heads = {repro_name: fit_head(same, REPRO_BOARDS)}
    heads[repro_name]["weight_value"] = None
    heads[repro_name]["weight_scale"] = 1.0
    ladder, control, coverage, cell_counts = [], {}, {}, {}
    if not arguments.gate_only:
        groups = list(split_groups("training"))[:arguments.groups]
        corpus, case_names = read_corpus_block(capture, read, groups, arguments.seed)
        for name in case_names:
            coverage[name] = coverage.get(name, 0)+1
        design, target, mask, mean, deviation = union_design(same, corpus)
        del corpus
        cell_counts = {"total": int(design.shape[0]), "same_kind": int(mask.sum()),
                       "corpus": int((~mask).sum())}
        print(f"  design cells {cell_counts['total']} same-kind {cell_counts['same_kind']} "
              f"corpus {cell_counts['corpus']}", flush=True)
        for weight in [CONTROL]+weights:
            name = "control_w1" if weight == CONTROL else f"w{weight}"
            heads[name] = head_from(design, target, mask, weight, mean, deviation)
            heads[name]["weight_value"] = weight
            print(f"  fit {name}: weight {weight} cells {heads[name]['cells']} "
                  f"iterations {heads[name]['iterations']} train_f1 {heads[name]['train_f1']:.6f} "
                  f"penalty_scale {heads[name]['weight_scale']:.6f}", flush=True)
            if weight == CONTROL:
                control = {"name": name}
            else:
                ladder.append(name)
        del design, target, mask
    for name, head in heads.items():
        if head.get("weight_value") is None:
            print(f"  fit {name}: boards {head['fit_boards']} cells {head['cells']} "
                  f"iterations {head['iterations']} train_f1 {head['train_f1']:.6f}", flush=True)

    names = [repro_name]+([control["name"]] if control else [])+ladder
    rows_gate, base_gate, pooled_gate = score(heads, BOARDS, read, capture)
    rows, base_pooled, pooled = score(heads, DECISION_BOARDS, read, capture)
    capture.close()

    gate = totals_for(rows_gate, base_gate, pooled_gate, names, heads)
    claim = totals_for(rows, base_pooled, pooled, names, heads)

    gates = {
        "population_is_the_declared_block": bool(len(rows_gate) == BOARDS*3 and len(rows) == DECISION_BOARDS*3),
        "baseline_reproduced": bool(abs(base_gate-BAR["baseline_pooled_f1"]) <= 1e-12),
        "record_refit_reproduced": bool(abs(gate[repro_name]["pooled_f1"]-BAR["record_pooled_f1"]) <= 1e-6),
        "record_board_median_reproduced": bool(abs(gate[repro_name]["board_median"]
                                                   - BAR["record_board_median"]) <= 1e-6),
        "record_client_medians_reproduced": bool(all(
            abs(gate[repro_name]["client_median"][client]-value) <= 1e-6
            for client, value in BAR["record_client_median"].items())),
    }
    if control:
        gates["weighted_path_reproduces_exp158"] = bool(
            abs(gate[control["name"]]["pooled_f1"]-EXP158_UNION_POOLED) <= 1e-6)
    gate_failed = not all(gates.values())
    report = {"experiment": "EXP-159", "git": git_state(),
              "question": ("does a declared weight on the same-kind cells hold the same-kind clients' medians,"
                           " keep the corpus's `fourwide` gain and clear the record by the programme's margin?"),
              "bar": BAR, "gates": gates, "gate_only": bool(arguments.gate_only),
              "gate_population": {"boards_per_client": BOARDS, "boards": len(rows_gate), "totals": gate},
              "population": {"boards_per_client": DECISION_BOARDS, "boards": len(rows),
                             "totals": claim},
              "boards": rows, "seconds": round(time.perf_counter()-started, 3)}

    if arguments.gate_only:
        report.update({"verdict": "void" if gate_failed else "gate-passed",
                       "claims": {}, "determination": None})
    else:
        base = claim[repro_name]
        rungs = {}
        for name in ladder:
            rung = claim[name]
            checks = {"pooled": rung["pooled_f1"], "base_pooled": base["pooled_f1"],
                      "pooled_min": base["pooled_f1"]+MARGIN,
                      "pooled_clears": bool(rung["pooled_f1"] >= base["pooled_f1"]+MARGIN),
                      "client_holds": {}, "client_holds_clear": True, "fourwide_gain": None}
            for client, value in base["client_median"].items():
                floor = value-HOLD if client != "realmatch_fourwide" else value+MARGIN
                holds = bool(rung["client_median"][client] >= floor)
                checks["client_holds"][client] = {"value": rung["client_median"][client], "base": value,
                                                 "floor": floor, "clears": holds}
                if client == "realmatch_fourwide":
                    checks["fourwide_gain"] = rung["client_median"][client]-value
                else:
                    checks["client_holds_clear"] = bool(checks["client_holds_clear"] and holds)
            checks["met"] = bool(checks["pooled_clears"] and checks["client_holds_clear"]
                                 and checks["client_holds"]["realmatch_fourwide"]["clears"])
            rungs[name] = {"weight": rung["weight"], "checks": checks, "met": checks["met"],
                           "pooled_f1": rung["pooled_f1"], "board_median": rung["board_median"],
                           "client_median": rung["client_median"], "iterations": rung["iterations"],
                           "train_f1": rung["train_f1"]}
        selected = next((name for name in ladder if rungs[name]["met"]), None)
        passed = bool(selected)
        curve = [rungs[name]["pooled_f1"] for name in ladder]
        monotone = bool(all(curve[index] <= curve[index+1] for index in range(len(curve)-1)))
        chosen = selected or ladder[-1]
        deltas = [row["f1"][chosen]-row["f1"][repro_name] for row in rows]
        observed = measure(deltas)
        cap = [name for name in ladder if claim[name]["iterations"] >= 25]
        separability = {}
        for client in base["client_median"]:
            client_deltas = [row["f1"][chosen]-row["f1"][repro_name] for row in rows
                             if row["client"] == client]
            client_measure = measure(client_deltas)
            separability[client] = {"mean": client_measure["mean"], "sd": client_measure.get("sd"),
                                    "mde": client_measure["mde"], "cases": len(client_deltas),
                                    "separable": bool(abs(client_measure["mean"]) > client_measure["mde"])}
        if cap:
            determination = {"kind": "fit-budget-artifact", "detail": cap}
        elif abs(observed["mean"]) <= observed["mde"]:
            determination = {"kind": "statistical-artifact", "detail": observed}
        else:
            determination = {"kind": "weighting-effect",
                             "detail": {"mean": observed["mean"], "mde": observed["mde"]}}
        report.update({
            "verdict": "void" if gate_failed else "weighted-union-scored",
            "void": bool(gate_failed),
            "weights": {"ladder": weights, "control": CONTROL, "names": ladder,
                        "control_name": control["name"] if control else None,
                        "selection_rule": BAR["selection_rule"], "selected": selected,
                        "selected_weight": rungs[selected]["weight"] if selected else None},
            "rungs": rungs,
            "control": {"pooled_f1": claim[control["name"]]["pooled_f1"],
                        "exp158_pooled_on_gate": EXP158_UNION_POOLED,
                        "gate_pooled_f1": gate[control["name"]]["pooled_f1"]},
            "corpus_coverage": {"cases": sum(coverage.values()), "configurations": len(coverage),
                                "cases_per_configuration": coverage},
            "cells": cell_counts,
            "curve": {"pooled_f1": curve, "monotone": monotone,
                      "delta_vs_record": [value-BAR["record_pooled_f1"] for value in curve]},
            "claims": {
                "weighted_union_holds_both": {
                    "claim": ("the selected weight clears the reproduced same-kind refit by `0.050` pooled,"
                              " holds `fourtris` and `blueprint` within `0.020` and keeps at least `0.050` of"
                              " `fourwide`'s corpus gain"),
                    "verdict": "void" if gate_failed else ("met" if passed else "refused"),
                    "checks": rungs[chosen]["checks"], "by_weight": {name: rungs[name]["checks"]
                                                                    for name in ladder}},
                "weighted_union_is_orderly": {
                    "claim": "pooled F1 does not fall as the declared weight grows",
                    "verdict": "met" if monotone else "refused", "curve": curve}},
            "resolution": {"observed": observed, "cases": len(deltas), "chosen": chosen,
                           "chosen_weight": rungs[chosen]["weight"],
                           "pre_registered_mde": BAR["resolvable"]["mde"],
                           "per_client": separability},
            "determination": determination,
            "deployable": False})
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        try:
            written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        except json.JSONDecodeError:
            written = None
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    summary = {"gates": gates, "verdict": report["verdict"],
               "claims": {name: entry["verdict"] for name, entry in report.get("claims", {}).items()},
               "selected_weight": report.get("weights", {}).get("selected_weight"),
               "determination": report.get("determination", {}).get("kind") if report.get("determination")
               else None, "seconds": report["seconds"]}
    if "curve" in report:
        summary["curve"] = report["curve"]["pooled_f1"]
        summary["record"] = BAR["record_pooled_f1"]
    print(json.dumps(summary, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
