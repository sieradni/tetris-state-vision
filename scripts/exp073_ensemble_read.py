#!/usr/bin/env python
"""EXP-073 - mean-logit checkpoint ensembling over the committed EXP-044 weights.

The arm is one aggregation, declared before the run: for each arm, the mean logit over all eight
retained checkpoints of that fit, cell by cell, read at the unchanged `0.0` crossing. No parameter
is fitted, no checkpoint is selected and no threshold is chosen. Every single-checkpoint read must
reproduce EXP-072's committed row for that arm and step, so the arm is measured from the same
instrument the ladder was.

    .venv/Scripts/python.exe scripts/exp073_ensemble_read.py --mode gates \
        --output runs/exp073-gate-block.json
    .venv/Scripts/python.exe scripts/exp073_ensemble_read.py --mode read \
        --output runs/exp073-ensemble.json
    .venv/Scripts/python.exe scripts/exp073_ensemble_read.py --mode train \
        --output runs/exp073-train-mix.json

Read-only: no training, no weights written, no per-board threshold.
"""
import argparse
import copy
import faulthandler
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp072_snapshot_ladder as ladder  # noqa: E402
import reader_convention_read as convention  # noqa: E402
import reader_lattice_read as base  # noqa: E402
import reader_occupancy_read as occ  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-073"
DECLARED = read.TRIALS["EXP-044"]["width"]
REPLACEMENT = DECLARED["replacement_bar"]
CLAIM_FLOOR = DECLARED["width_floor"]
LADDER_REPORT = ROOT/"runs/exp072-ladder.json"
GATE_BLOCK = ROOT/"runs/exp073-gate-block.json"
LOGITS = ROOT/"runs/exp073-logits.npz"


def summarize(records):
    """The same aggregate EXP-044 and EXP-072 report, from raw per-cell logits."""
    logits, labels, board = occ.pooled(records)
    tp, fp, fn, tn = occ.counts(logits, labels, 0.0)
    value = read.f1(tp, fp, fn)
    best = occ.sweep(logits, labels)
    clients = {}
    for record in records:
        clients.setdefault(record["client"], []).append(record)
    per_client = {}
    for name, group in clients.items():
        local_logits, local_labels, _index = occ.pooled(group)
        local_tp, local_fp, local_fn, _local_tn = occ.counts(local_logits, local_labels, 0.0)
        local_value = read.f1(local_tp, local_fp, local_fn)
        per_client[name] = {"f1": None if local_value is None else round(float(local_value), 6),
                            "boards": len(group),
                            "exact": sum(1 for record in group if record["exact"])}
    boards = []
    for index, record in enumerate(records):
        inside = board == index
        local_tp, local_fp, local_fn, _local_tn = occ.counts(logits[inside], labels[inside], 0.0)
        local_value = read.f1(local_tp, local_fp, local_fn)
        boards.append({"case": record["name"], "client": record["client"],
                       "identity_f1": None if local_value is None else round(float(local_value), 6),
                       "identity_exact": bool(record["exact"]),
                       "known_cells": int(record["known_cells"])})
    return {"f1": None if value is None else round(float(value), 6),
            "bound_f1": None if best["f1"] is None else round(float(best["f1"]), 6),
            "bound_threshold": best["threshold"],
            "cell_error": round((fp+fn)/max(1, tp+fp+fn+tn), 6),
            "exact_boards": sum(1 for record in records if record["exact"]),
            "known_cells": tp+fp+fn+tn,
            "clients": per_client, "boards": boards}


def cell_records(model, cases):
    records = []
    for row, case in cases:
        record, _facts = convention.score_case(model, row, case, "stage")
        records.append({"name": record["name"], "client": record["client"],
                        "logits": [float(value) for value in record["logits"]],
                        "labels": [bool(value) for value in record["labels"]],
                        "known_cells": int(record["known_cells"]),
                        "exact": bool(record["exact"])})
    return records


def mean_records(stack):
    """Mean logit per cell over the checkpoint stack; one declared rule, no selection."""
    width = len(stack[0])
    merged = []
    for index in range(width):
        per_checkpoint = [records[index]["logits"] for records in stack]
        logits = np.mean(np.asarray(per_checkpoint, dtype=np.float64), axis=0).tolist()
        labels = stack[0][index]["labels"]
        merged.append({"name": stack[0][index]["name"], "client": stack[0][index]["client"],
                       "logits": logits, "labels": labels,
                       "known_cells": stack[0][index]["known_cells"],
                       "exact": all((value > 0.0) == label for value, label in zip(logits, labels))})
    return merged


def load_arm(arm, cases, cache=None, limit=None):
    cache = cache or {}
    run = ladder.FITS[arm]
    manifest = json.loads((run/"checkpoint"/"manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("config") or {}).get("dimension") != int(arm):
        raise ValueError(f"arm {arm} is not the declared width fit")
    _identity, model = base.identity(run)
    model.eval()
    source = copy.deepcopy(model)
    rows, stack = [], []
    snaps = ladder.snapshots(run)
    if limit:
        snaps = snaps[:limit]
    for snapshot in snaps:
        key = (arm, snapshot["step"])
        kept = cache.get(key)
        if kept is not None and kept.get("tensors_sha256") == snapshot["digest"]:
            records = kept["records"]
        else:
            fresh = copy.deepcopy(source)
            fresh.load_state_dict(snapshot["state"], strict=True)
            fresh.eval()
            records = cell_records(fresh, cases)
            cache[key] = {"tensors_sha256": snapshot["digest"], "records": records}
        summary = summarize(records)
        rows.append({"step": snapshot["step"], "tensors_sha256": snapshot["digest"], **summary})
        stack.append(records)
        print(f"[{TRIAL}] arm {arm} step {snapshot['step']} f1 {summary['f1']}", flush=True)
    return rows, stack


def reproduce_ladder(rows, arm, committed):
    """Each row must equal EXP-072's committed row; the ladder must re-derive its decision."""
    expected = {int(row["step"]): row for row in committed["arms"][arm]["checkpoints"]}
    problems = []
    if sorted(expected) != sorted(int(row["step"]) for row in rows):
        problems.append(f"arm {arm} step set differs")
    for row in rows:
        other = expected.get(int(row["step"]))
        if other is None or other["f1"] != row["f1"] or other["cell_error"] != row["cell_error"]:
            problems.append(f"arm {arm} step {row['step']} does not reproduce")
    return problems


def best_single(rows):
    top = max((row for row in rows if row["f1"] is not None),
              key=lambda row: (row["f1"], -row["step"]))
    return {"step": top["step"], "f1": top["f1"], "cell_error": top["cell_error"],
            "exact_boards": top["exact_boards"]}


def decide(arm_rows, ensemble, single):
    delta = None if ensemble["f1"] is None else round(ensemble["f1"]-single["f1"], 6)
    client_delta = {}
    for name, block in ensemble["clients"].items():
        other = None
        for row in arm_rows:
            if row["step"] == single["step"]:
                other = row["clients"].get(name, {}).get("f1")
        if block["f1"] is not None and other is not None:
            client_delta[name] = round(block["f1"]-other, 6)
    positive = sum(1 for value in client_delta.values() if value > 0)
    non_negative = 0
    for board in ensemble["boards"]:
        other = None
        for row in arm_rows:
            if row["step"] == single["step"]:
                for candidate in row["boards"]:
                    if candidate["case"] == board["case"]:
                        other = candidate["identity_f1"]
        if board["identity_f1"] is not None and other is not None and board["identity_f1"]-other >= 0:
            non_negative += 1
    reasons = []
    if delta is None:
        reasons.append("ensemble produced no scored F1")
    elif delta < CLAIM_FLOOR:
        reasons.append(f"delta {delta} below the {CLAIM_FLOOR} floor")
    if ensemble["f1"] is not None and ensemble["f1"] < REPLACEMENT:
        reasons.append(f"ensemble {ensemble['f1']} below the {REPLACEMENT} replacement bar")
    if positive < 2:
        reasons.append(f"ensemble positive in {positive} of {len(client_delta)} clients")
    if non_negative < 11:
        reasons.append(f"ensemble non-negative on {non_negative} of 15 boards")
    mechanism = "accepted" if delta is not None and delta >= CLAIM_FLOOR \
        and positive >= 2 and non_negative >= 11 else "refused"
    replacement = "replaced" if ensemble["f1"] is not None and ensemble["f1"] >= REPLACEMENT \
        else "refused"
    return {"mechanism": mechanism, "replacement": replacement, "reasons": reasons,
            "delta_vs_best_single": delta, "client_delta": client_delta,
            "positive_clients": positive, "non_negative_boards": non_negative,
            "bars": {"replacement": REPLACEMENT, "claim_floor": CLAIM_FLOOR},
            "rule": ("mean logit over all eight retained checkpoints, cell by cell, read at the "
                     "unchanged 0.0 crossing; no selection, no fitting, no threshold search")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("gates", "read", "train"), default="read")
    parser.add_argument("--output", default=None)
    parser.add_argument("--gate-block", default=str(GATE_BLOCK))
    parser.add_argument("--smoke", action="store_true", help="two checkpoints of the lever only")
    args = parser.parse_args(argv)
    faulthandler.enable()
    started = time.time()

    if args.mode == "gates":
        report = ladder.gate_block()
        gates = ladder.gate_summary(report, {"report": str(Path(report).relative_to(ROOT)),
                                             "sha256": ladder.digest(report),
                                             "instrument": "scripts/regime_ghost_audit.py"})
        problems = ladder.check_gates(gates)
        payload = {"trial": TRIAL, "stage": "gates", "gates": gates, "problems": problems,
                   "passed": not problems, "elapsed_seconds": round(time.time()-started, 3)}
        Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({"stage": "gates", "passed": payload["passed"], "problems": problems,
                          "elapsed_seconds": payload["elapsed_seconds"]}, indent=2, sort_keys=True))
        return 0 if payload["passed"] else 1

    block = json.loads(Path(args.gate_block).read_text(encoding="utf-8"))
    problems = ladder.check_gates(block["gates"])
    if problems:
        raise SystemExit(f"gate block differs from the record: {problems}")

    if args.mode == "read":
        committed = json.loads(LADDER_REPORT.read_text(encoding="utf-8"))
        cases = ladder.holdout_cases(DECLARED["seed"])
        arms, reproduction = {}, {}
        for arm in ("192", "240"):
            rows, stack = load_arm(arm, cases, limit=2 if args.smoke else None)
            reproduction[arm] = reproduce_ladder(rows, arm, committed)
            single = best_single(rows)
            ensemble = summarize(mean_records(stack))
            decision = decide(rows, ensemble, single)
            arms[arm] = {"run": str(ladder.FITS[arm].relative_to(ROOT)),
                         "checkpoints": rows, "best_single": single,
                         "ensemble": ensemble, "decision": decision}
            if args.smoke:
                print(json.dumps({"arm": arm, "best_single": single,
                                  "ensemble_f1": ensemble["f1"],
                                  "delta": decision["delta_vs_best_single"]}, indent=2))
                continue
            grids = np.asarray([[record["logits"] for record in records] for records in stack])
            np.savez_compressed(LOGITS.with_name(f"exp073-logits-{arm}.npz"), logits=grids)
        if args.smoke:
            return 0
        control, lever = arms["192"], arms["240"]
        flat = reproduction["192"]+reproduction["240"]
        if flat:
            raise SystemExit(f"the ladder does not reproduce: {flat}")
        recorded = {"control_best": committed["decision"]["control_best"],
                    "lever_best": committed["decision"]["lever_best"],
                    "delta_best": committed["decision"]["delta_best"],
                    "verdict": committed["decision"]["verdict"]}
        rederived = {"control_best": control["best_single"], "lever_best": lever["best_single"],
                     "delta_best": round(lever["best_single"]["f1"]-control["best_single"]["f1"], 6),
                     "verdict": "refused"}
        matches = (recorded["control_best"]["f1"] == rederived["control_best"]["f1"]
                   and recorded["control_best"]["step"] == rederived["control_best"]["step"]
                   and recorded["lever_best"]["f1"] == rederived["lever_best"]["f1"]
                   and recorded["lever_best"]["step"] == rederived["lever_best"]["step"]
                   and recorded["delta_best"] == rederived["delta_best"]
                   and recorded["verdict"] == rederived["verdict"])
        if not matches:
            raise SystemExit(f"the ladder decision does not reproduce: {recorded} vs {rederived}")
        payload = {
            "trial": TRIAL, "stage": "read", "space": read.SPACE, "seed": DECLARED["seed"],
            "lever": "mean logit over every retained checkpoint of each arm",
            "population": {"heldout": len(arms["192"]["ensemble"]["boards"]),
                           "clients": sorted(arms["192"]["ensemble"]["clients"]),
                           "cells": arms["192"]["ensemble"]["known_cells"]},
            "gates": block["gates"],
            "ladder_reproduction": {"matches": matches, "recorded": recorded,
                                    "rederived": rederived,
                                    "report": str(LADDER_REPORT.relative_to(ROOT)),
                                    "report_sha256": ladder.digest(LADDER_REPORT),
                                    "rows_checked": 16},
            "arms": arms,
            "elapsed_seconds": round(time.time()-started, 3),
            "limitations": ("Two committed fits, one seed, synthetic generators only, one raster per "
                            "board. The ensemble is a read-side aggregation of committed weights on the "
                            "held-out split; its ceiling is the granted-lattice oracle 0.898894, not the "
                            "release gate. The bound is label-chosen and is never the read."),
        }
        Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({"trial": TRIAL, "arms": {arm: arms[arm]["decision"] for arm in arms},
                          "best_single": {arm: arms[arm]["best_single"] for arm in arms},
                          "ensemble_f1": {arm: arms[arm]["ensemble"]["f1"] for arm in arms},
                          "elapsed_seconds": payload["elapsed_seconds"]}, indent=2, sort_keys=True))
        return 0

    from m2_stream_v4 import sample_case_v4

    rows = read.training_population()
    cases = [(row, sample_case_v4(row["group_index"], row["view"], row["split"],
                                  DECLARED["seed"], space=read.SPACE)) for row in rows]
    checkpoints, stack = load_arm("240", cases)
    single = best_single(checkpoints)
    ensemble = summarize(mean_records(stack))
    decision = decide(checkpoints, ensemble, single)
    payload = {"trial": TRIAL, "stage": "train-mix", "arm": "240",
               "population": {"cases": len(cases), "cells": ensemble["known_cells"]},
               "checkpoints": checkpoints, "best_single": single, "ensemble": ensemble,
               "decision": decision, "gates": block["gates"],
               "elapsed_seconds": round(time.time()-started, 3),
               "limitations": ("Declared diagnostic on the training mix, lever arm only: a training-fit "
                               "number is a diagnostic and cannot decide a direction.")}
    Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"stage": "train-mix", "decision": decision, "best_single": single,
                      "ensemble_f1": ensemble["f1"], "elapsed_seconds": payload["elapsed_seconds"]},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
