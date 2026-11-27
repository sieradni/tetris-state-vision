#!/usr/bin/env python
"""EXP-074 - the pointwise read-out ceiling at the granted lattice.

Every read-out rule in the record is a pointwise function of committed per-cell logits (or a
selection among them), so the cells that every committed checkpoint of the lever arm misclassifies
at the granted lattice bound all of them. This instrument measures that union once, prices it
against EXP-049's measured exactness requirements, and decides the section 5 wall on the card's
registered kill criterion.

    .venv/Scripts/python.exe scripts/exp074_readout_ceiling.py --mode gates \
        --output runs/exp074-gate-block.json
    .venv/Scripts/python.exe scripts/exp074_readout_ceiling.py --mode read \
        --output runs/exp074-ceiling.json

Read-only: no training, no weights written, the target lattice is an instrument ceiling only.
"""
import argparse
import copy
import faulthandler
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp072_snapshot_ladder as ladder  # noqa: E402
import exp073_ensemble_read as ensemble  # noqa: E402
import reader_convention_read as convention  # noqa: E402
import reader_lattice_read as base  # noqa: E402
import reader_occupancy_read as occ  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-074"
DECLARED = read.TRIALS["EXP-044"]["width"]
REPLACEMENT = DECLARED["replacement_bar"]
REQUIREMENT_SUPPORT = 0.000870657        # EXP-049, 95% exact crossing under the support rule
REQUIREMENT_IDENTITY = 0.000244949       # EXP-049, 95% exact crossing without structure
EXP045_ORACLE = 0.797222                 # EXP-045, step 1,024 granted-lattice read
STAGE_LOGITS = ROOT/"runs/exp073-logits-240.npz"
LADDER_REPORT = ROOT/"runs/exp072-ladder.json"
ENSEMBLE_REPORT = ROOT/"runs/exp073-ensemble.json"
GATE_BLOCK = ROOT/"runs/exp074-gate-block.json"
GRANTED = ROOT/"runs/exp074-granted-logits.npz"


def granted_records(model, cases):
    records = []
    for row, case in cases:
        record, _facts = convention.score_case(model, row, case, "oracle")
        records.append({"name": record["name"], "client": record["client"],
                        "logits": [float(value) for value in record["logits"]],
                        "labels": [bool(value) for value in record["labels"]],
                        "known_cells": int(record["known_cells"]),
                        "exact": bool(record["exact"])})
    return records


def granted_arm(cases):
    run = ladder.FITS["240"]
    manifest = json.loads((run/"checkpoint"/"manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("config") or {}).get("dimension") != 240:
        raise ValueError("the lever fit is not the declared width fit")
    _identity, model = base.identity(run)
    model.eval()
    source = copy.deepcopy(model)
    rows, stack = [], []
    for snapshot in ladder.snapshots(run):
        fresh = copy.deepcopy(source)
        fresh.load_state_dict(snapshot["state"], strict=True)
        fresh.eval()
        records = granted_records(fresh, cases)
        summary = ensemble.summarize(records)
        rows.append({"step": snapshot["step"], "tensors_sha256": snapshot["digest"], **summary})
        stack.append(records)
        print(f"[{TRIAL}] granted arm 240 step {snapshot['step']} f1 {summary['f1']}", flush=True)
    return rows, stack


def correct_matrix(stack):
    """Boolean [checkpoint, case, cell]: was this cell classified correctly?"""
    shape = (len(stack), len(stack[0]), len(stack[0][0]["logits"]))
    grid = np.zeros(shape, dtype=bool)
    for c, records in enumerate(stack):
        for i, record in enumerate(records):
            logits = np.asarray(record["logits"], dtype=np.float64)
            labels = np.asarray(record["labels"], dtype=bool)
            grid[c, i, :] = (logits > 0.0) == labels
    return grid


def union_metrics(grid, names, clients, labels):
    """Cells no checkpoint classifies correctly, and the F1 a perfect-outside bound implies."""
    missed = ~grid.any(axis=0)                       # [case, cell]
    cells = int(missed.size)
    errors = int(missed.sum())
    per_board = []
    for i, name in enumerate(names):
        per_board.append({"case": name, "client": clients[i],
                          "cells": int(missed[i].size), "errors": int(missed[i].sum()),
                          "union_error": round(float(missed[i].mean()), 6)})
    per_client = {}
    for client in sorted(set(clients)):
        index = [i for i, name in enumerate(clients) if name == client]
        block = missed[index]
        per_client[client] = {"boards": len(index), "cells": int(block.size),
                              "errors": int(block.sum()),
                              "union_error": round(float(block.mean()), 6)}
    # Upper bound on any pointwise rule: correct everywhere outside the union, wrong inside.
    truth = np.asarray(labels, dtype=bool)
    best = (~missed & truth) | (missed & ~truth)
    tp = int((best & truth).sum())
    fp = int((best & ~truth).sum())
    fn = int((~best & truth).sum())
    bound = read.f1(tp, fp, fn)
    error = errors/cells
    return {"cells": cells, "errors": errors, "union_error": round(float(error), 8),
            "ratio_support": round(float(error/REQUIREMENT_SUPPORT), 3),
            "ratio_identity": round(float(error/REQUIREMENT_IDENTITY), 3),
            "implied_exact_probability": round(float((1-error)**200), 8),
            "union_bound_f1": None if bound is None else round(float(bound), 6),
            "boards": per_board, "clients": per_client,
            "boards_above_requirement": sum(1 for row in per_board
                                            if row["union_error"] > REQUIREMENT_SUPPORT),
            "clients_above_requirement": sum(1 for row in per_client.values()
                                             if row["union_error"] > REQUIREMENT_SUPPORT)}


def verify_ladder(stage_logits, labels, names):
    """EXP-072's eight lever rows, recomputed from the committed stage-lattice logits."""
    committed = json.loads(LADDER_REPORT.read_text(encoding="utf-8"))
    expected = committed["arms"]["240"]["checkpoints"]
    if len(expected) != stage_logits.shape[0]:
        raise SystemExit("the committed stage logits do not match the ladder's checkpoint count")
    truth = np.asarray(labels, dtype=bool)
    rows, problems = [], []
    for index, row in enumerate(expected):
        logits = stage_logits[index]
        tp = int(((logits > 0) & truth).sum())
        fp = int(((logits > 0) & ~truth).sum())
        fn = int(((logits <= 0) & truth).sum())
        value = read.f1(tp, fp, fn)
        rows.append({"step": int(row["step"]), "recomputed_f1": None if value is None else round(float(value), 6),
                     "committed_f1": row["f1"]})
        if value is None or abs(float(value)-float(row["f1"])) > 1e-6:
            problems.append(f"step {row['step']} does not reproduce")
    decision = committed["decision"]
    return {"rows": rows, "problems": problems,
            "decision": {"control_best": decision["control_best"], "lever_best": decision["lever_best"],
                         "delta_best": decision["delta_best"], "verdict": decision["verdict"]},
            "report_sha256": ladder.digest(LADDER_REPORT)}


def verify_ensemble():
    report = json.loads(ENSEMBLE_REPORT.read_text(encoding="utf-8"))
    measured = {arm: {"ensemble_f1": report["arms"][arm]["ensemble"]["f1"],
                      "delta": report["arms"][arm]["decision"]["delta_vs_best_single"],
                      "mechanism": report["arms"][arm]["decision"]["mechanism"],
                      "replacement": report["arms"][arm]["decision"]["replacement"]}
                for arm in ("192", "240")}
    expected = {"192": {"ensemble_f1": 0.703611, "delta": -0.034026, "mechanism": "refused",
                        "replacement": "refused"},
                "240": {"ensemble_f1": 0.766714, "delta": 0.009994, "mechanism": "refused",
                        "replacement": "refused"}}
    problems = [arm for arm in expected if measured[arm] != expected[arm]]
    return {"measured": measured, "problems": problems,
            "report_sha256": ladder.digest(ENSEMBLE_REPORT)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("gates", "read"), default="read")
    parser.add_argument("--output", default=None)
    parser.add_argument("--gate-block", default=str(GATE_BLOCK))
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

    cases = ladder.holdout_cases(DECLARED["seed"])
    names = [row["name"] for row, _case in cases]
    clients = [row["client"] for row, _case in cases]
    rows, stack = granted_arm(cases)
    labels = [record["labels"] for record in stack[0]]
    grid = correct_matrix(stack)

    if abs((rows[-1]["f1"] or 0.0)-EXP045_ORACLE) > 1e-6:
        raise SystemExit(f"the granted-lattice source identity does not reproduce EXP-045: "
                         f"{rows[-1]['f1']} against {EXP045_ORACLE}")

    stage = np.load(STAGE_LOGITS)["logits"]
    ladder_check = verify_ladder(stage, labels, names)
    ensemble_check = verify_ensemble()
    if ladder_check["problems"] or ensemble_check["problems"]:
        raise SystemExit(f"the refused arms do not reproduce: {ladder_check['problems']} "
                         f"{ensemble_check['problems']}")

    granted_union = union_metrics(grid, names, clients, labels)
    stage_stack = []
    for index in range(stage.shape[0]):
        stage_stack.append([{"logits": stage[index][i].tolist(), "labels": labels[i]}
                            for i in range(stage.shape[1])])
    stage_union = union_metrics(correct_matrix(stage_stack), names, clients, labels)

    refused = (granted_union["union_error"] <= REQUIREMENT_SUPPORT
               or (granted_union["union_bound_f1"] or 0.0) >= REPLACEMENT)
    payload = {
        "trial": TRIAL, "stage": "read", "space": read.SPACE, "seed": DECLARED["seed"],
        "lever": "the pointwise read-out ceiling at the granted lattice",
        "population": {"heldout": len(names), "clients": sorted(set(clients)),
                       "cells": granted_union["cells"]},
        "gates": {**block["gates"], "exp072_ladder": ladder_check, "exp073_ensemble": ensemble_check,
                  "exp045_source_identity": {"measured": rows[-1]["f1"],
                                             "committed": EXP045_ORACLE}},
        "checkpoints": rows,
        "granted_union": granted_union,
        "stage_union": stage_union,
        "requirements": {"support_95": REQUIREMENT_SUPPORT,
                         "identity_95": REQUIREMENT_IDENTITY,
                         "replacement_bar": REPLACEMENT,
                         "source": "EXP-049 exactness price, EXP-049 narrative"},
        "decision": {"wall": "refused" if refused else "accepted",
                     "rule": ("refused if the union per-cell error is at or below 0.000870657 or its "
                              "bound F1 reaches 0.862637; accepted otherwise"),
                     "factors": {"support": granted_union["ratio_support"],
                                 "identity": granted_union["ratio_identity"]}},
        "elapsed_seconds": round(time.time()-started, 3),
        "limitations": ("The ceiling bounds pointwise read-out rules over these committed weights at "
                        "perfect geometry; a constrained decoder is bounded separately by EXP-049's "
                        "measured 3.55x structure ceiling and EXP-055's 3.37x validity prior. The "
                        "granted lattice is an instrument, never a product claim."),
    }
    np.savez_compressed(GRANTED, logits=np.asarray([[record["logits"] for record in records]
                                                    for records in stack]),
                        labels=np.asarray([[record["labels"] for record in records]
                                           for records in stack]))
    Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "decision": payload["decision"],
                      "granted_union": {key: granted_union[key] for key in
                                        ("cells", "errors", "union_error", "ratio_support",
                                         "implied_exact_probability", "union_bound_f1",
                                         "boards_above_requirement", "clients_above_requirement")},
                      "stage_union_e": stage_union["union_error"],
                      "elapsed_seconds": payload["elapsed_seconds"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
