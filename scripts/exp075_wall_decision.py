#!/usr/bin/env python
"""EXP-075 - the wall decision, re-issued on EXP-074's retained measurement.

EXP-074 measured the cells every committed lever checkpoint misclassifies at the granted lattice
and then decided with an invalid clause: its union bound F1 is an oracle that no pointwise rule can
attain (V-310). This card keeps the measurement byte for byte, re-derives the union from the
committed logit caches, and decides with the only falsifiable term - the union's per-cell error
against EXP-049's measured exactness requirement.

    .venv/Scripts/python.exe scripts/exp075_wall_decision.py --mode gates \
        --output runs/exp075-gate-block.json
    .venv/Scripts/python.exe scripts/exp075_wall_decision.py --mode decide \
        --output runs/exp075-wall.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp072_snapshot_ladder as ladder  # noqa: E402
import exp074_readout_ceiling as ceiling  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-075"
REQUIREMENT_SUPPORT = ceiling.REQUIREMENT_SUPPORT
REQUIREMENT_IDENTITY = ceiling.REQUIREMENT_IDENTITY
REPLACEMENT = ladder.DECLARED["replacement_bar"]
GRANTED = ROOT/"runs/exp074-granted-logits.npz"
STAGE = ROOT/"runs/exp073-logits-240.npz"
EXPERIMENT_074 = ROOT/"runs/exp074-ceiling.json"
GATE_BLOCK = ROOT/"runs/exp075-gate-block.json"


def stack_from(arrays, labels):
    """Per-checkpoint records the shared summarisers already understand."""
    stack = []
    for index in range(arrays.shape[0]):
        records = []
        for position in range(arrays.shape[1]):
            records.append({"logits": arrays[index][position].tolist(),
                            "labels": labels[position].tolist()})
        stack.append(records)
    return stack


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("gates", "decide"), default="decide")
    parser.add_argument("--output", default=None)
    parser.add_argument("--gate-block", default=str(GATE_BLOCK))
    args = parser.parse_args(argv)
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

    committed = json.loads(EXPERIMENT_074.read_text(encoding="utf-8"))
    granted = np.load(GRANTED)
    stage = np.load(STAGE)["logits"]
    logits, labels = granted["logits"], granted["labels"]
    if logits.shape != (8, 15, 200) or labels.shape != (8, 15, 200):
        raise SystemExit(f"the granted logit cache is not the committed shape: {logits.shape}")
    labels_flat = labels[0]
    if not np.array_equal(labels, np.repeat(labels_flat[None, :, :], labels.shape[0], axis=0)):
        raise SystemExit("the checkpoints disagree on the labels of the same boards")

    arms = []
    for row in committed["checkpoints"]:
        index = [entry["step"] for entry in committed["checkpoints"]].index(row["step"])
        truth = labels_flat.astype(bool)
        cell = logits[index]
        tp = int(((cell > 0) & truth).sum())
        fp = int(((cell > 0) & ~truth).sum())
        fn = int(((cell <= 0) & truth).sum())
        value = read.f1(tp, fp, fn)
        arms.append({"step": int(row["step"]),
                     "recomputed_f1": None if value is None else round(float(value), 6),
                     "committed_f1": row["f1"],
                     "recomputed_cell_error": round((fp+fn)/int(truth.size), 6),
                     "committed_cell_error": row["cell_error"]})
    bad = [row for row in arms
           if row["recomputed_f1"] is None or abs(row["recomputed_f1"]-row["committed_f1"]) > 1e-6
           or abs(row["recomputed_cell_error"]-row["committed_cell_error"]) > 1e-6]
    if bad or abs((arms[-1]["recomputed_f1"] or 0.0) - ceiling.EXP045_ORACLE) > 1e-6:
        raise SystemExit(f"the granted reads do not reproduce: {bad}")

    names = [row["case"] for row in committed["granted_union"]["boards"]]
    clients = [row["client"] for row in committed["granted_union"]["boards"]]
    granted_union = ceiling.union_metrics(ceiling.correct_matrix(stack_from(logits, labels_flat)),
                                          names, clients, labels_flat)
    stage_union = ceiling.union_metrics(ceiling.correct_matrix(stack_from(stage, labels_flat)),
                                        names, clients, labels_flat)

    if granted_union != committed["granted_union"]:
        raise SystemExit("the union does not reproduce EXP-074's measurement")
    if stage_union["errors"] != committed["stage_union"]["errors"]:
        raise SystemExit("the stage union does not reproduce EXP-074's measurement")

    ladder_check = ceiling.verify_ladder(stage, labels_flat, names)
    ensemble_check = ceiling.verify_ensemble()
    if ladder_check["problems"] or ensemble_check["problems"]:
        raise SystemExit(f"the refused arms do not reproduce: {ladder_check['problems']} "
                         f"{ensemble_check['problems']}")

    error = granted_union["union_error"]
    refused = error <= REQUIREMENT_SUPPORT
    payload = {
        "trial": TRIAL, "stage": "decide", "space": read.SPACE,
        "population": {"heldout": len(names), "clients": sorted(set(clients)),
                       "cells": granted_union["cells"]},
        "gates": {**block["gates"],
                  "exp072_ladder": ladder_check,
                  "exp073_ensemble": ensemble_check,
                  "exp074_measurement": {"reproduced": True, "rows": arms,
                                         "granted_sha256": ladder.digest(GRANTED),
                                         "stage_sha256": ladder.digest(STAGE)}},
        "granted_union": granted_union,
        "stage_union": stage_union,
        "criterion_check": {
            "decision_inputs": ["granted_union.union_error"],
            "threshold": REQUIREMENT_SUPPORT,
            "excluded": {"union_bound_f1": granted_union["union_bound_f1"],
                         "reason": ("an oracle told which cells are in the union is not a read any "
                                    "pointwise rule can attain; EXP-074 fired on it (V-310)")},
            "ignored_by_decision": True},
        "decision": {"wall": "refused" if refused else "accepted",
                     "rule": ("refused if and only if the union per-cell error is at or below "
                              "0.000870657; accepted otherwise"),
                     "factor_support": granted_union["ratio_support"],
                     "factor_identity": granted_union["ratio_identity"],
                     "implied_exact_probability": granted_union["implied_exact_probability"]},
        "requirements": {"support_95": REQUIREMENT_SUPPORT, "identity_95": REQUIREMENT_IDENTITY,
                         "replacement_bar": REPLACEMENT, "source": "EXP-049 exactness price"},
        "elapsed_seconds": round(time.time()-started, 3),
        "limitations": ("The wall binds pointwise read-out rules over these committed weights at "
                        "perfect geometry on the fifteen held-out boards. Constrained decoding is "
                        "bounded separately by EXP-049 (3.55x) and EXP-055 (3.37x) against the 6.2x "
                        "gap. The granted lattice is an instrument, never a product claim."),
    }
    Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "decision": payload["decision"],
                      "union": {key: granted_union[key] for key in
                                ("cells", "errors", "union_error", "ratio_support",
                                 "ratio_identity", "implied_exact_probability",
                                 "union_bound_f1", "boards_above_requirement",
                                 "clients_above_requirement")},
                      "elapsed_seconds": payload["elapsed_seconds"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
