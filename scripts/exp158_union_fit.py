"""EXP-158: does the union of the two fit populations hold both of their readings? (PLAN step 1b, next lever)

EXP-156 closed the fit population's *size* (one population, flat then down) and EXP-157 closed its *kind* (the
`v4b` corpus, monotone and above the record, refused at its bar, with `fourwide` bought by the other two clients).
Both of those fitted on one population at a time. This card fits the published `Linear(64, 1)` occupancy head on
the **union**: the same three clients' `540` real-match boards *and* the corpus's training cases, in one design.

Nothing is added to the read. The instrument imports the fit, the decision pass and the gate from EXP-156 and the
corpus read from EXP-157, so the baseline and the reproduced refit are byte-identical to the cards they came from.
It refuses to report a claim unless the deployed read and the record's same-kind refit both reproduce first, on the
line's own `120` boards. The claim itself is read on the card's declared, widened `240`-board population, because
the `120`-board arm resolves `0.059250` and no union of these two populations is expected to reach that.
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
from exp139_surface_distillation import Features  # noqa: E402
from exp156_fit_scale import (BOARDS, REPRO_BOARDS, REPRO_SEED, REPRO_STRIDE,  # noqa: E402
                              fit_head, median, read_fit_block, score)
from exp157_corpus_kind import (CORPUS_SEED, CORPUS_SPACE, GROUPS, VIEWS,  # noqa: E402
                                read_corpus_block)

DECISION_BOARDS = 2*BOARDS      # the card's widened deciding population, per held-out client
CORPUS_RUNGS = (720, GROUPS)    # corpus training groups in the union, nested prefixes
MARGIN = 0.050                  # pooled and `fourwide` bar, above the `0.041909` worst-case resolution
HOLD = 0.020                    # the two held clients' non-inferiority margin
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
    "resolvable": {"unit": "case", "gate_cases": BOARDS*3, "gate_sd": 0.229771,
                   "gate_mde": 0.059250, "cases": DECISION_BOARDS*3,
                   "mde": 0.041909,  # 0.229771/sqrt(240) x 2.824752, worst-case prior spread
                   "note": ("EXP-157 measured the same-kind-versus-corpus arm resolving `0.059250` on `120`"
                            " boards; this card widens the deciding population to `240` boards, which resolves"
                            " `0.041909` at that spread, and writes its bars above that number")},
    "note": ("every bar is read on the card's `240`-board population against this run's own reproduced"
             " same-kind refit on the same boards; the gate proves that object is the record's read"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def union_block(same, corpus, corpus_cases):
    """One block: the same-kind boards followed by a nested prefix of the corpus's cases."""
    parts = [block for block in same.values()]
    if corpus_cases:
        parts.append({"features": corpus["v4b"]["features"][:corpus_cases],
                      "visible": corpus["v4b"]["visible"][:corpus_cases],
                      "truth": corpus["v4b"]["truth"][:corpus_cases]})
    return {"union": {"features": np.concatenate([part["features"] for part in parts]),
                      "visible": np.concatenate([part["visible"] for part in parts]),
                      "truth": np.concatenate([part["truth"] for part in parts])}}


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
                     "fit_boards": heads[name]["fit_boards"],
                     "iterations": heads[name]["iterations"],
                     "cells": heads[name]["cells"],
                     "train_f1": heads[name]["train_f1"]}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--groups", type=int, default=CORPUS_RUNGS[-1])
    parser.add_argument("--rungs", default=",".join(str(rung) for rung in CORPUS_RUNGS))
    parser.add_argument("--seed", type=int, default=CORPUS_SEED)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp158-union-fit.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    rungs = sorted({int(value) for value in arguments.rungs.split(",") if value.strip()}
                   | {arguments.groups})

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    capture = Features(read.model)
    started = time.perf_counter()

    same = read_fit_block(capture, read, REPRO_SEED, REPRO_STRIDE, REPRO_BOARDS)
    repro_name = f"repro_{REPRO_BOARDS*len(same)}"
    heads = {repro_name: fit_head(same, REPRO_BOARDS)}
    ladder, corpus, coverage = [], {}, {}
    if not arguments.gate_only:
        groups = list(split_groups("training"))[:arguments.groups]
        corpus, names = read_corpus_block(capture, read, groups, arguments.seed)
        for name in names:
            coverage[name] = coverage.get(name, 0)+1
        same_boards = REPRO_BOARDS*len(same)
        for rung in rungs:
            name = f"union_{same_boards+rung*len(VIEWS)}"
            merged = union_block(same, corpus, rung*len(VIEWS))
            heads[name] = fit_head(merged, same_boards+rung*len(VIEWS))
            heads[name]["corpus_cases"] = rung*len(VIEWS)
            del merged
            ladder.append(name)
    for name, head in heads.items():
        print(f"  fit {name}: boards {head['fit_boards']} cells {head['cells']} "
              f"iterations {head['iterations']} train_f1 {head['train_f1']:.6f}", flush=True)

    names = [repro_name]+ladder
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
    gate_failed = not all(gates.values())
    report = {"experiment": "EXP-158", "git": git_state(),
              "question": ("does one head fitted on both the same-kind boards and the `v4b` corpus hold the"
                           " same-kind clients' medians, keep the corpus's `fourwide` gain and clear the"
                           " record by the programme's margin?"),
              "bar": BAR, "gates": gates, "gate_only": bool(arguments.gate_only),
              "gate_population": {"boards_per_client": BOARDS, "boards": len(rows_gate), "totals": gate},
              "population": {"boards_per_client": DECISION_BOARDS, "boards": len(rows),
                             "totals": claim},
              "boards": rows, "seconds": round(time.perf_counter()-started, 3)}

    if arguments.gate_only:
        report.update({"verdict": "void" if gate_failed else "gate-passed",
                       "claims": {}, "determination": None})
    else:
        largest, base = claim[ladder[-1]], claim[repro_name]
        checks = {"pooled": largest["pooled_f1"], "base_pooled": base["pooled_f1"],
                  "pooled_min": base["pooled_f1"]+MARGIN,
                  "pooled_clears": bool(largest["pooled_f1"] >= base["pooled_f1"]+MARGIN),
                  "client_holds": {}, "client_holds_clear": True,
                  "fourwide_gain": None}
        for client, value in base["client_median"].items():
            client_floor = value-HOLD if client != "realmatch_fourwide" else value+MARGIN
            holds = bool(largest["client_median"][client] >= client_floor)
            checks["client_holds"][client] = {"value": largest["client_median"][client], "base": value,
                                              "floor": client_floor, "clears": holds}
            if client == "realmatch_fourwide":
                checks["fourwide_gain"] = largest["client_median"][client]-value
            else:
                checks["client_holds_clear"] = bool(checks["client_holds_clear"] and holds)
        checks["met"] = bool(checks["pooled_clears"] and checks["client_holds_clear"]
                             and checks["client_holds"]["realmatch_fourwide"]["clears"])
        curve = [claim[name]["pooled_f1"] for name in ladder]
        monotone = bool(all(curve[index] <= curve[index+1] for index in range(len(curve)-1)))
        deltas = [row["f1"][ladder[-1]]-row["f1"][repro_name] for row in rows]
        observed = measure(deltas)
        cap = [name for name in ladder if claim[name]["iterations"] >= 25]
        separability = {}
        for client in base["client_median"]:
            client_deltas = [row["f1"][ladder[-1]]-row["f1"][repro_name] for row in rows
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
            determination = {"kind": "union-effect",
                             "detail": {"mean": observed["mean"], "mde": observed["mde"]}}
        report.update({
            "verdict": "void" if gate_failed else "union-scored",
            "void": bool(gate_failed),
            "rungs": {"corpus_groups": rungs, "fitted_boards": [claim[name]["fit_boards"] for name in ladder],
                      "rung_names": ladder, "views": list(VIEWS), "seed": arguments.seed},
            "corpus_coverage": {"cases": sum(coverage.values()),
                                "configurations": len(coverage), "cases_per_configuration": coverage},
            "curve": {"pooled_f1": curve, "monotone": monotone,
                      "delta_vs_record": [value-BAR["record_pooled_f1"] for value in curve]},
            "claims": {
                "union_holds_both": {
                    "claim": ("the union clears the reproduced same-kind refit by `0.050` pooled, holds"
                              " `fourtris` and `blueprint` within `0.020` and keeps at least `0.050` of"
                              " `fourwide`'s corpus gain"),
                    "verdict": "void" if gate_failed else ("met" if checks["met"] else "refused"),
                    "checks": checks},
                "union_is_orderly": {
                    "claim": "pooled F1 does not fall as the corpus share of the union grows",
                    "verdict": "met" if monotone else "refused", "curve": curve}},
            "resolution": {"observed": observed, "cases": len(deltas),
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
               "determination": report.get("determination", {}).get("kind") if report.get("determination")
               else None, "seconds": report["seconds"]}
    if "curve" in report:
        summary["curve"] = report["curve"]["pooled_f1"]
        summary["record"] = BAR["record_pooled_f1"]
    print(json.dumps(summary, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
