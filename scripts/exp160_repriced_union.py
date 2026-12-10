"""EXP-160: is the union's pooled gain decidable at a re-priced bar on 720 boards?

EXP-159 walked the declared weight across the trade curve: `fourtris` and `blueprint` recover as the same-kind block
gains weight, `fourwide` decays, and the best pooled rung (`0.578066`) sits `0.005579` below a `+0.050` bar on `360`
boards. That arm resolved `0.032613`, so the bar, not the lever, was the binding term. This card doubles the deciding
population to `720` boards, which resolves `0.023062` at the same spread, and re-prices the pooled bar to `+0.030`.

Nothing else changes: the same `1,490,400` cells, the same declared weight on the same-kind cells (added once per
client), the same fit and the same decision pass. The arm, its weight ladder and the gate are imported from EXP-159 and
EXP-156, so the control rung and the reproduced record read are the objects those cards banked.
"""
from __future__ import annotations

import argparse
import json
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
from exp139_surface_distillation import Features  # noqa: E402
from exp156_fit_scale import (BOARDS, REPRO_BOARDS, REPRO_SEED, REPRO_STRIDE,  # noqa: E402
                              fit_head, median, read_fit_block, score)
from exp157_corpus_kind import (CORPUS_SEED, GROUPS, VIEWS, read_corpus_block)  # noqa: E402
from exp159_weighted_union import (CONTROL, EXP158_UNION_POOLED, git_state,  # noqa: E402
                                   head_from, totals_for, union_design)

DECISION_BOARDS = 6*BOARDS      # the card's deciding population, per held-out client (240 -> 720 boards)
WEIGHTS = (8, 16, 32)           # the declared ladder, fixed in the card before the run
MARGIN = 0.030                  # pooled and `fourwide` bar, above the `0.023062` resolution
HOLD = 0.020                    # the two held clients' non-inferiority margin
BAR = {
    "frame": "own",
    "replaces": "EXP-159's pooled +0.050 bar at 360 boards",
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
    "control_pooled_f1": EXP158_UNION_POOLED,
    "selection_rule": ("the smallest weight whose rung meets all four components; if none does, the claim is"
                       " refused and no weight is claimed"),
    "corpus_cases": GROUPS*len(VIEWS),
    "resolvable": {"unit": "case", "gate_cases": BOARDS*3, "gate_mde": 0.039942,
                   "replaced_mde": 0.032613, "replaced_margin": 0.050,
                   "sd": 0.219968, "w16_sd": 0.200932, "cases": DECISION_BOARDS*3,
                   "mde": 0.023062,  # 0.219968/sqrt(720) x 2.813067, worst-case prior spread
                   "w16_mde": 0.021064,
                   "note": ("EXP-159's arm resolved `0.032613` on `360` boards from a spread of `0.219968`;"
                            " this card doubles the deciding population to `720` boards, which resolves"
                            " `0.023062` at that spread, and writes the pooled bar at `+0.030`, above it and"
                            " `0.020` below the `+0.050` bar it replaces")},
    "fourwide_note": ("`fourwide`'s own resolution at `240` boards is about `0.0527`, so its `+0.030` component"
                      " is a direction check and never an effect claim"),
    "note": ("every bar is read on the card's `720`-board population against this run's own reproduced"
             " same-kind refit on the same boards; the gate proves that object is the record's read"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--groups", type=int, default=GROUPS)
    parser.add_argument("--weights", default=",".join(str(weight) for weight in WEIGHTS))
    parser.add_argument("--seed", type=int, default=CORPUS_SEED)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp160-repriced-union.json")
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
        gates["weighted_path_reproduces_exp159_control"] = bool(
            abs(gate[control["name"]]["pooled_f1"]-BAR["control_pooled_f1"]) <= 1e-6)
    gate_failed = not all(gates.values())
    report = {"experiment": "EXP-160", "git": git_state(),
              "question": ("is the union's pooled gain over the same-kind refit decidable at a `+0.030` bar on"
                           " `720` boards, with both same-kind clients held and `fourwide` still ahead?"),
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
            determination = {"kind": "repriced-effect",
                             "detail": {"mean": observed["mean"], "mde": observed["mde"]}}
        report.update({
            "verdict": "void" if gate_failed else "repriced-union-scored",
            "void": bool(gate_failed),
            "weights": {"ladder": weights, "control": CONTROL, "names": ladder,
                        "control_name": control["name"] if control else None,
                        "selection_rule": BAR["selection_rule"], "selected": selected,
                        "selected_weight": rungs[selected]["weight"] if selected else None},
            "rungs": rungs,
            "control": {"pooled_f1": claim[control["name"]]["pooled_f1"],
                        "exp159_pooled_on_gate": EXP158_UNION_POOLED,
                        "gate_pooled_f1": gate[control["name"]]["pooled_f1"]},
            "corpus_coverage": {"cases": sum(coverage.values()), "configurations": len(coverage),
                                "cases_per_configuration": coverage},
            "cells": cell_counts,
            "curve": {"pooled_f1": curve, "monotone": monotone,
                      "delta_vs_record": [value-BAR["record_pooled_f1"] for value in curve]},
            "claims": {
                "repriced_union_decides": {
                    "claim": ("the selected weight clears the reproduced same-kind refit by `0.030` pooled,"
                              " holds `fourtris` and `blueprint` within `0.020` and keeps `fourwide` `0.030`"
                              " ahead on the `720`-board population"),
                    "verdict": "void" if gate_failed else ("met" if passed else "refused"),
                    "checks": rungs[chosen]["checks"], "by_weight": {name: rungs[name]["checks"]
                                                                    for name in ladder}},
                "repriced_union_is_orderly": {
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
