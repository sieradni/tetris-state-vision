"""EXP-157: does the corpus's *kind* move the read where its size did not? (PLAN step 1b, remainder)

EXP-156 closed the fit population's size: six times the same three clients' boards read flat and then down.
The object it left is a different *kind* of population, and PLAN step 1b declared one - the `v4b` corpus, with
`20` training configurations, the continuous appearance axes and a resolution band held outside training's.

This instrument fits the published `Linear(64, 1)` occupancy head on that corpus's training split and reads the
same `120` held-out real-match boards every card in the line uses. Nothing is added to the read: same features,
same standardised penalised-Newton fit, same un-standardising install, same plain `logit > 0`. The instrument
imports the gate and decision passes from EXP-156 so the baseline is byte-identical rather than re-implemented,
and it refuses to report a claim unless that baseline reproduces first.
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
from m2_stream_v4 import sample_case_v4  # noqa: E402
from exp135_head_at_frame import truth_grid  # noqa: E402
from exp139_surface_distillation import Features  # noqa: E402
from exp156_fit_scale import (BOARDS, REPRO_BOARDS, REPRO_SEED, REPRO_STRIDE,  # noqa: E402
                              fit_head, median, read_fit_block, score)

COLUMNS = 10
ROWS = 20
VIEWS = (0, 1, 2)
CORPUS_SEED = 20261119
CORPUS_SPACE = "v4b"
GROUPS = 2304
RUNGS = (180, 720, 2304)
BAR = {
    "frame": "own",
    "record_pooled_f1": 0.5400303927057506,
    "record_board_median": 0.616516,
    "record_client_median": {"realmatch_fourtris": 0.708277,
                             "realmatch_fourwide": 0.401248,
                             "realmatch_blueprint": 0.687293},
    "margin": 0.050,
    "baseline_pooled_f1": 0.4556379977009091,
    "pooled_min": 0.590030,
    "board_median_min": 0.666516,
    "client_median_min": {"realmatch_fourtris": 0.758277,
                          "realmatch_fourwide": 0.451248,
                          "realmatch_blueprint": 0.737293},
    "resolvable": {"unit": "case", "cases": 120, "sd": 0.179208, "mde": 0.046211,
                   "clustered_mde": 0.308496, "clients": 3,
                   "note": ("the paired per-board difference on prior record (EXP-142's own"
                            " per-board `f1_truth - f1_base`); clustered on the three clients the same"
                            " deltas resolve only `0.308496`, so the claim is written about the pooled"
                            " board figure and no client-level claim of this size is made")},
    "corpus": {"space": CORPUS_SPACE, "seed": CORPUS_SEED, "split": "training", "views": list(VIEWS),
               "declared_cases": 20736, "read_cases": None,
               "note": ("the declared population is `20,736` cases; this card reads the first"
                        " `2,304` training groups at all `3` views at the declared resolution and"
                        " appearance axes, one third of it, and claims nothing about the rest")},
    "note": ("every bar is EXP-143 (a)'s published figure plus the card's declared `0.050`, which"
             " sits above the `0.046211` this population resolves on the board unit"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def read_corpus_block(capture, read, groups, seed):
    """One read pass over the corpus: features, visibility and generator truth for every case."""
    cases = len(groups)*len(VIEWS)
    features = np.empty((cases, ROWS, COLUMNS, capture.dimension), dtype=np.float32)
    visible = np.empty((cases, ROWS, COLUMNS), dtype=bool)
    truth = np.empty((cases, ROWS, COLUMNS), dtype=bool)
    names, index = [], 0
    for position, group in enumerate(groups):
        for view in VIEWS:
            case = sample_case_v4(group, view, "training", seed, space=CORPUS_SPACE)
            cells, captured = capture.read(read, case.frame.image, None)
            features[index] = captured
            visible[index] = cells["visible"].numpy()
            truth[index] = truth_grid(case.frame.state)
            names.append(case.record["client"])
            index += 1
        if position % 200 == 0 or position == len(groups)-1:
            print(f"  corpus {CORPUS_SPACE} groups {position+1}/{len(groups)}", flush=True)
    return {"v4b": {"features": features, "visible": visible, "truth": truth}}, names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--groups", type=int, default=GROUPS)
    parser.add_argument("--rungs", default=",".join(str(rung) for rung in RUNGS))
    parser.add_argument("--seed", type=int, default=CORPUS_SEED)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp157-corpus-kind.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    rungs = sorted({int(value) for value in arguments.rungs.split(",") if value.strip()}
                   | {arguments.groups})

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    capture = Features(read.model)
    started = time.perf_counter()

    reproduction = read_fit_block(capture, read, REPRO_SEED, REPRO_STRIDE, REPRO_BOARDS)
    repro_name = f"repro_{REPRO_BOARDS*len(reproduction)}"
    heads = {repro_name: fit_head(reproduction, REPRO_BOARDS)}
    ladder, corpus, names = [], {}, []
    if not arguments.gate_only:
        groups = list(split_groups("training"))[:arguments.groups]
        corpus, names = read_corpus_block(capture, read, groups, arguments.seed)
        ladder = [f"v4b_{rung*len(VIEWS)}" for rung in rungs]
        for rung, name in zip(rungs, ladder):
            heads[name] = fit_head(corpus, rung*len(VIEWS))
    for name, head in heads.items():
        print(f"  fit {name}: boards {head['fit_boards']} cells {head['cells']} "
              f"iterations {head['iterations']} train_f1 {head['train_f1']:.6f}", flush=True)

    rows, base_pooled, pooled = score(heads, BOARDS, read, capture)
    capture.close()

    clients = sorted({row["client"] for row in rows})
    totals = {"baseline": {"fit_boards": 0, "pooled_f1": base_pooled,
                           "board_median": median([row["f1_base"] for row in rows]),
                           "client_median": {client: median([row["f1_base"] for row in rows
                                                            if row["client"] == client])
                                             for client in clients}}}
    for name in ladder+[repro_name]:
        totals[name] = {"fit_boards": heads[name]["fit_boards"],
                        "pooled_f1": pooled[name],
                        "board_median": median([row["f1"][name] for row in rows]),
                        "client_median": {client: median([row["f1"][name] for row in rows
                                                          if row["client"] == client])
                                          for client in clients},
                        "train_f1": heads[name]["train_f1"],
                        "iterations": heads[name]["iterations"],
                        "cells": heads[name]["cells"]}

    gates = {
        "population_is_the_declared_block": bool(len(rows) == BOARDS*len(clients) and len(clients) == 3),
        "baseline_reproduced": bool(abs(base_pooled-BAR["baseline_pooled_f1"]) <= 1e-12),
        "record_refit_reproduced": bool(abs(totals[repro_name]["pooled_f1"]
                                           - BAR["record_pooled_f1"]) <= 1e-6),
        "record_board_median_reproduced": bool(abs(totals[repro_name]["board_median"]
                                                  - BAR["record_board_median"]) <= 1e-6),
        "record_client_medians_reproduced": bool(all(
            abs(totals[repro_name]["client_median"][client]-value) <= 1e-6
            for client, value in BAR["record_client_median"].items())),
    }
    gate_failed = not all(gates.values())
    report = {"experiment": "EXP-157", "git": git_state(),
              "question": ("does a fit population of a different kind - the declared `v4b` corpus - read"
                           " the held-out real-match clients better than the record's same-kind refit?"),
              "bar": BAR, "gates": gates, "gate_only": bool(arguments.gate_only),
              "totals": totals, "boards": rows,
              "seconds": round(time.perf_counter()-started, 3)}

    if arguments.gate_only:
        report.update({"verdict": "void" if gate_failed else "gate-passed",
                       "claims": {}, "determination": None})
    else:
        largest = totals[ladder[-1]]
        checks = {"pooled": largest["pooled_f1"], "pooled_min": BAR["pooled_min"],
                  "pooled_clears": bool(largest["pooled_f1"] >= BAR["pooled_min"]),
                  "board_median": largest["board_median"],
                  "board_median_min": BAR["board_median_min"],
                  "board_median_clears": bool(largest["board_median"] >= BAR["board_median_min"]),
                  "client_median": largest["client_median"],
                  "client_median_min": BAR["client_median_min"],
                  "client_medians_clear": bool(all(largest["client_median"][client] >= value
                                                  for client, value in BAR["client_median_min"].items()))}
        checks["met"] = bool(checks["pooled_clears"] and checks["board_median_clears"]
                             and checks["client_medians_clear"])
        curve = [totals[name]["pooled_f1"] for name in ladder]
        monotone = bool(all(curve[index] <= curve[index+1] for index in range(len(curve)-1)))
        deltas = [row["f1"][ladder[-1]]-row["f1"][repro_name] for row in rows]
        observed = measure(deltas)
        cap = [name for name in ladder if totals[name]["iterations"] >= 25]
        if cap:
            determination = {"kind": "fit-budget-artifact", "detail": cap}
        elif abs(observed["mean"]) <= observed["mde"]:
            determination = {"kind": "statistical-artifact", "detail": observed}
        else:
            determination = {"kind": "corpus-kind-effect",
                             "detail": {"mean": observed["mean"], "mde": observed["mde"]}}
        coverage = {}
        for name in names:
            coverage[name] = coverage.get(name, 0)+1
        report.update({
            "verdict": "void" if gate_failed else "corpus-kind-scored",
            "void": bool(gate_failed),
            "rungs": {"groups": rungs, "rung_cases": [totals[name]["fit_boards"] for name in ladder],
                      "rung_names": ladder, "views": list(VIEWS), "seed": arguments.seed},
            "corpus_coverage": {"cases": len(names), "configurations": len(coverage),
                                "cases_per_configuration": coverage},
            "curve": {"pooled_f1": curve, "monotone": monotone,
                      "delta_vs_record": [value-BAR["record_pooled_f1"] for value in curve]},
            "claims": {
                "corpus_kind_compounds": {
                    "claim": ("the largest corpus rung clears the record refit's `0.540030` by the"
                              " card's `0.050` on pooled F1, the board median and every client's median"),
                    "verdict": "void" if gate_failed else ("met" if checks["met"] else "refused"),
                    "checks": checks},
                "corpus_kind_is_orderly": {
                    "claim": "pooled F1 does not fall across the nested rungs",
                    "verdict": "met" if monotone else "refused", "curve": curve}},
            "resolution": {"observed": observed, "cases": len(deltas),
                           "pre_registered_mde": BAR["resolvable"]["mde"]},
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
