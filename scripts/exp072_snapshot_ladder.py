#!/usr/bin/env python
"""EXP-072 - read every retained EXP-044 checkpoint on the held-out split.

EXP-053 measured that the final step is not the best development point of either EXP-044 fit, and
both fits kept every checkpoint. This instrument re-derives the width ladder from those committed
weights: it runs the EXP-071 gate block once, then reads each checkpoint at the stage lattice on the
same fifteen held-out boards and compares the arms at their best points.

Two declared selection rules. `dev_peak` is the admissible one: the snapshot with the highest
committed `development.cell_accuracy`, ties to the earlier step. `best` is the label-chosen oracle
over checkpoints: it is a bound on what the fit reached and is never the verdict.

    .venv/Scripts/python.exe scripts/exp072_snapshot_ladder.py --output runs/exp072-ladder.json

Read-only: no training, no weights written, no threshold is chosen per board.
"""
import argparse
import copy
import faulthandler
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_convention_read as convention  # noqa: E402
import reader_occupancy_read as occ  # noqa: E402
import reader_lattice_read as base  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-072"
DECLARED = read.TRIALS["EXP-044"]["width"]
REPLACEMENT = DECLARED["replacement_bar"]
CLAIM_FLOOR = DECLARED["width_floor"]
DEV_FIELD = "development.cell_accuracy"
# The published trial block names `runs/exp044-base`/`runs/exp044-d240`, but the committed fits on
# this workspace are the `-fit` directories; each is admitted only after its own identity gate.
FITS = {"192": ROOT/"runs/exp044-base-fit", "240": ROOT/"runs/exp044-d240-fit"}
PUBLISHED_FINAL = {"192": 0.631462, "240": 0.756720}
GATE_REPORT = ROOT/"runs/exp072-gates.json"
ROWS = ROOT/"runs/exp072-ladder-rows.jsonl"
COMMITTED_GATE = ROOT/"runs/regime-ghost-r28.json"


def digest(path):
    stream = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            stream.update(block)
    return stream.hexdigest()


def snapshots(run):
    """Every committed checkpoint of one fit, ordered by step, verified against its manifest."""
    import torch

    rows = []
    for folder in sorted((run/"training-snapshots").iterdir()):
        manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "tetris-vision-training-snapshot" or manifest.get("version") != 1:
            raise ValueError(f"unsupported snapshot at {folder}")
        tensors = folder/"tensors.pt"
        if digest(tensors) != manifest.get("tensors_sha256"):
            raise ValueError(f"snapshot tensor identity changed at {folder}")
        payload = torch.load(tensors, map_location="cpu", weights_only=True)
        shapes = {name: [list(value.shape), str(value.dtype)]
                  for name, value in payload["model"].items()}
        if shapes != manifest["signature"]["tensors"]:
            raise ValueError(f"snapshot tensor signature differs at {folder}")
        rows.append({"step": int(manifest["step"]), "folder": folder,
                     "digest": manifest["tensors_sha256"], "state": payload["model"]})
    return sorted(rows, key=lambda row: row["step"])


def dev_curve(run):
    curve = {}
    for line in (run/"evaluations.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        accuracy = (record.get("development") or {}).get("cell_accuracy")
        if accuracy is not None:
            curve[int(record["step"])] = float(accuracy)
    return curve


def gate_block():
    """Run the EXP-071 gate instrument once and leave its report on disk."""
    import regime_ghost_audit

    kept = sys.argv
    sys.argv = ["regime_ghost_audit.py", "--output", str(GATE_REPORT)]
    try:
        regime_ghost_audit.main()
    finally:
        sys.argv = kept
    return GATE_REPORT


def gate_summary(report, provenance):
    """The record's own gate numbers, plus the whole-report comparison to r28."""
    fresh = json.loads(Path(report).read_text(encoding="utf-8"))
    committed = json.loads(COMMITTED_GATE.read_text(encoding="utf-8"))
    fresh.pop("elapsed_seconds", None)
    committed.pop("elapsed_seconds", None)
    strata = fresh["stratum"]["strata"]
    aggregate = fresh["stratum"]["aggregate"]
    summary = fresh["registration"]["summary"]
    return {
        "source": provenance,
        "identical_to_r28": fresh == committed,
        "r4": {"fixed_errors": fresh["candidate"]["fixed_errors"],
               "fixed_exact": fresh["candidate"]["fixed_exact"]},
        "exp068": {"accepted": bool(fresh["mirror"]["accepted"]),
                   "mirror_errors": fresh["mirror"]["mirror_read"]["errors"],
                   "mirror_exact": fresh["mirror"]["mirror_read"]["exact"]},
        "exp069": {"combined_errors": fresh["mirror"]["combined_read"]["errors"],
                   "combined_exact": fresh["mirror"]["combined_read"]["exact"]},
        "exp070": {"accepted": bool(fresh["stratum"]["accepted"]),
                   "aggregate_errors": aggregate["errors"],
                   "aggregate_exact": aggregate["exact"],
                   "aggregate_cells": aggregate["fixed_cells"],
                   "ghost": {"boards": strata["ghost"]["boards"],
                             "locked": strata["ghost"]["locked"],
                             "errors": strata["ghost"]["errors"]},
                   "ghost_free": {"boards": strata["ghost_free"]["boards"],
                                  "locked": strata["ghost_free"]["locked"],
                                  "errors": strata["ghost_free"]["errors"]}},
        "exp071": {"accepted": bool(fresh["registration"]["accepted"]),
                   "recovered_mean": summary["recovered_mean"],
                   "stage_mean": summary["stage_mean"],
                   "control_mean": summary["control_mean"],
                   "read_errors": fresh["registration"]["read"]["errors"],
                   "features_match": fresh["reproduction"]["features_match"],
                   "logit_difference": fresh["reproduction"]["fixed_logit_max_abs_difference"]},
    }


def holdout_cases(seed):
    from m2_stream_v4 import sample_case_v4

    rows = read.heldout_population(trial="EXP-044")
    cases = []
    for row in rows:
        cases.append((row, sample_case_v4(row["group_index"], row["view"], row["split"],
                                          seed, space=read.SPACE)))
    return cases


def score_model(model, cases):
    records = []
    for row, case in cases:
        record, _facts = convention.score_case(model, row, case, "stage")
        records.append(record)
    logits, labels, board = occ.pooled(records)
    tp, fp, fn, tn = occ.counts(logits, labels, 0.0)
    value = read.f1(tp, fp, fn)
    best = occ.sweep(logits, labels)
    clients = {}
    for record in records:
        clients.setdefault(record["client"], []).append(record)
    per_client = {}
    for name, group in clients.items():
        local_logits, local_labels, _local_board = occ.pooled(group)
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


def load_rows():
    """Every checkpoint row already committed to the ledger, keyed by arm and step."""
    rows = {}
    if ROWS.exists():
        for line in ROWS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                rows[(item["arm"], item["step"])] = item["row"]
    return rows


def append_row(arm, step, row):
    """One durable row per checkpoint: a killed job resumes here instead of restarting."""
    payload = json.dumps({"arm": arm, "step": step, "row": row}, sort_keys=True)
    with ROWS.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(payload + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_arm(arm, cache=None):
    cache = cache or {}
    run = FITS[arm]
    manifest = json.loads((run/"checkpoint"/"manifest.json").read_text(encoding="utf-8"))
    expected = "TetrisStateNet-M3" if arm == "192" else "TetrisStateNet-M3-W48x96x192x256-D240"
    if (manifest.get("architecture") != expected
            or (manifest.get("config") or {}).get("dimension") != int(arm)
            or (manifest.get("metadata") or {}).get("trained_steps") != 1024):
        raise ValueError(f"arm {arm} is not the declared width fit: {manifest.get('architecture')}, "
                         f"dimension {(manifest.get('config') or {}).get('dimension')}")
    identity, model = base.identity(run)
    model.eval()
    curve = dev_curve(run)
    cases = holdout_cases(DECLARED["seed"])
    rows = []
    source = copy.deepcopy(model)
    for snapshot in snapshots(run):
        kept = cache.get((arm, snapshot["step"]))
        if kept is not None and kept.get("tensors_sha256") == snapshot["digest"]:
            rows.append(kept)
            print(f"[{TRIAL}] arm {arm} step {snapshot['step']} f1 {kept['f1']} (ledger)", flush=True)
            continue
        fresh = copy.deepcopy(source)
        fresh.load_state_dict(snapshot["state"], strict=True)
        fresh.eval()
        scored = score_model(fresh, cases)
        row = {"step": snapshot["step"], "tensors_sha256": snapshot["digest"],
               "dev_accuracy": curve.get(snapshot["step"]), **scored}
        append_row(arm, snapshot["step"], row)
        rows.append(row)
        print(f"[{TRIAL}] arm {arm} step {snapshot['step']} f1 {scored['f1']}", flush=True)
    final_identity, final_model = base.identity(run)
    final_model.eval()
    kept = cache.get((arm, "final"))
    if kept is not None and kept.get("weights_sha256") == final_identity.get("weights_sha256"):
        final = kept
        print(f"[{TRIAL}] arm {arm} final f1 {kept['f1']} (ledger)", flush=True)
    else:
        final = {"steps": final_identity.get("steps"),
                 "weights_sha256": final_identity.get("weights_sha256"),
                 **score_model(final_model, cases)}
        append_row(arm, "final", final)
    if abs((final["f1"] or 0.0)-PUBLISHED_FINAL[arm]) > 1e-6:
        raise ValueError(f"arm {arm} final read {final['f1']} does not reproduce "
                         f"{PUBLISHED_FINAL[arm]}")
    return {"run": str(run.relative_to(ROOT)), "architecture": manifest.get("architecture"),
            "trunk_dimension": manifest["config"]["dimension"],
            "checkpoints": rows, "final": final}


def select(rows, key):
    """Highest value of one column, ties to the earlier step; None never wins."""
    scored = [row for row in rows if row[key] is not None]
    if not scored:
        return None
    top = max(scored, key=lambda row: (row[key], -row["step"]))
    return {"step": top["step"], key: top[key], "dev_accuracy": top["dev_accuracy"]}


def decide(ladder):
    control, lever = ladder["192"], ladder["240"]
    control_best = select(control["checkpoints"], "f1")
    lever_best = select(lever["checkpoints"], "f1")
    delta = None if lever_best is None or control_best is None else \
        round(lever_best["f1"]-control_best["f1"], 6)
    client_delta = {}
    if lever_best is not None and control_best is not None:
        lever_clients = level_clients(lever, lever_best["step"]) or {}
        for name, value in lever_clients.items():
            other = level_clients(control, control_best["step"], name)
            if value is not None and other is not None:
                client_delta[name] = round(value-other, 6)
    positive = sum(1 for value in client_delta.values() if value > 0)
    reasons = []
    if control_best is None or lever_best is None:
        reasons.append("a checkpoint produced no scored F1")
    if delta is not None and delta < CLAIM_FLOOR:
        reasons.append(f"delta {delta} below the {CLAIM_FLOOR} floor")
    if lever_best is not None and lever_best["f1"] < REPLACEMENT:
        reasons.append(f"lever best {lever_best['f1']} below the {REPLACEMENT} replacement bar")
    if positive < 2:
        reasons.append(f"lever best positive in {positive} of {len(client_delta)} clients")
    off_final = lever_best is not None and lever_best["step"] != 1024
    verdict = "refused" if reasons else ("capacity-point" if off_final else "refused")
    if verdict == "refused" and not reasons:
        reasons.append("the lever's best point is its final step, so the budget is still binding")
    return {"verdict": verdict, "reasons": reasons,
            "control_best": control_best, "lever_best": lever_best, "delta_best": delta,
            "client_delta_at_best": client_delta, "positive_clients": positive,
            "bars": {"replacement": REPLACEMENT, "claim_floor": CLAIM_FLOOR},
            "dev_peak": {arm: {key: level_dev(ladder[arm]["checkpoints"], key)
                              for key in ("step", "dev_accuracy", "f1")} for arm in ladder},
            "rules": {"dev_peak": "highest committed development.cell_accuracy, ties to the earlier step",
                      "best": "highest held-out F1 over checkpoints; a label-chosen bound, never the read"}}


def level_clients(arm, step, name=None):
    for row in arm["checkpoints"]:
        if row["step"] == step:
            if name is None:
                return {key: value["f1"] for key, value in row["clients"].items()}
            return row["clients"].get(name, {}).get("f1")
    return None


def peak_row(rows):
    """The development-selected checkpoint: highest committed accuracy, ties earlier."""
    scored = [row for row in rows if row["dev_accuracy"] is not None]
    if not scored:
        return None
    return max(scored, key=lambda row: (row["dev_accuracy"], -row["step"]))


def level_dev(rows, key):
    top = peak_row(rows)
    return None if top is None else top[key]


def predictions(ladder, decision):
    peaks = decision["dev_peak"]
    best = {arm: decision["control_best" if arm == "192" else "lever_best"] for arm in ("192", "240")}
    claimed = [
        {"claim": "control development peak is step 128", "predicted": 128,
         "measured": peaks["192"]["step"], "held": peaks["192"]["step"] == 128},
        {"claim": "control peak read is at or below 0.60", "predicted": 0.60,
         "measured": peaks["192"]["f1"], "held": (peaks["192"]["f1"] or 1.0) <= 0.60},
        {"claim": "lever development peak is step 512", "predicted": 512,
         "measured": peaks["240"]["step"], "held": peaks["240"]["step"] == 512},
        {"claim": "lever peak read is 0.75-0.82", "predicted": [0.75, 0.82],
         "measured": peaks["240"]["f1"],
         "held": 0.75 <= (peaks["240"]["f1"] or 0) <= 0.82},
        {"claim": "control best checkpoint read is 0.68-0.75", "predicted": [0.68, 0.75],
         "measured": best["192"]["f1"], "held": 0.68 <= (best["192"]["f1"] or 0) <= 0.75},
        {"claim": "lever best checkpoint read is 0.78-0.84", "predicted": [0.78, 0.84],
         "measured": best["240"]["f1"], "held": 0.78 <= (best["240"]["f1"] or 0) <= 0.84},
        {"claim": "delta at best is about +0.09 and at or above the 0.020 floor",
         "predicted": [0.02, 0.14], "measured": decision["delta_best"],
         "held": (decision["delta_best"] or 0) >= 0.02},
        {"claim": "the lever is refused", "predicted": "refused",
         "measured": decision["verdict"], "held": decision["verdict"] == "refused"},
        {"claim": "exact boards stay zero for both arms", "predicted": 0,
         "measured": {arm: ladder[arm]["final"]["exact_boards"] for arm in ladder},
         "held": all(ladder[arm]["final"]["exact_boards"] == 0 for arm in ladder)},
        {"claim": "lever best beats control best in at least two of three clients", "predicted": 2,
         "measured": decision["positive_clients"], "held": decision["positive_clients"] >= 2}]
    return claimed


def check_gates(gates):
    """The record's numbers, asserted one by one; a mismatch refuses the card."""
    problems = []
    if not gates["identical_to_r28"]:
        problems.append("report differs from r28")
    if (gates["r4"]["fixed_errors"], gates["r4"]["fixed_exact"]) != (3, 26):
        problems.append("r4")
    if not gates["exp068"]["accepted"] or gates["exp068"]["mirror_errors"] != 2:
        problems.append("exp068")
    if gates["exp069"]["combined_errors"] != 0 or gates["exp069"]["combined_exact"] != 28:
        problems.append("exp069")
    if (not gates["exp070"]["accepted"] or gates["exp070"]["aggregate_errors"] != 0
            or gates["exp070"]["aggregate_cells"] != 2986
            or gates["exp070"]["ghost"] != {"boards": 11, "locked": 194, "errors": 0}
            or gates["exp070"]["ghost_free"] != {"boards": 17, "locked": 115, "errors": 0}):
        problems.append("exp070")
    if (gates["exp071"]["accepted"] or abs(gates["exp071"]["recovered_mean"]-1.911356) > 1e-6
            or abs(gates["exp071"]["control_mean"]-1.216648) > 1e-6
            or gates["exp071"]["read_errors"] != 2 or gates["exp071"]["features_match"] != 28):
        problems.append("exp071")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(ROOT/"runs/exp072-ladder.json"))
    parser.add_argument("--gate-block", default=str(ROOT/"runs/exp072-gate-block.json"),
                        help="summary of the gate report, written by --gates-only")
    parser.add_argument("--gates-only", action="store_true",
                        help="run the EXP-071 gate instrument and stop; the reads are their own job")
    args = parser.parse_args(argv)

    faulthandler.enable()
    started = time.time()
    if args.gates_only:
        report = gate_block()
        gates = gate_summary(report, {"report": str(Path(report).relative_to(ROOT)),
                                      "sha256": digest(report),
                                      "instrument": "scripts/regime_ghost_audit.py"})
        problems = check_gates(gates)
        payload = {"trial": TRIAL, "stage": "gates", "gates": gates, "problems": problems,
                   "passed": not problems, "elapsed_seconds": round(time.time()-started, 3)}
        Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({"stage": "gates", "passed": payload["passed"], "problems": problems,
                          "identical_to_r28": gates["identical_to_r28"],
                          "elapsed_seconds": payload["elapsed_seconds"]}, indent=2, sort_keys=True))
        return 0 if payload["passed"] else 1

    block = json.loads(Path(args.gate_block).read_text(encoding="utf-8"))
    gates = block["gates"]
    problems = check_gates(gates)
    if problems:
        raise SystemExit(f"gate block differs from the record: {problems}")

    cache = load_rows()
    ladder = {arm: read_arm(arm, cache) for arm in ("192", "240")}
    decision = decide(ladder)
    payload = {
        "trial": TRIAL, "stage": "read", "space": read.SPACE, "seed": DECLARED["seed"],
        "lever": "trunk width at every retained checkpoint",
        "population": {"heldout": len(ladder["192"]["final"]["boards"]),
                       "clients": sorted(ladder["192"]["final"]["clients"])},
        "gates": gates,
        "arms": ladder,
        "decision": decision,
        "predictions": predictions(ladder, decision),
        "elapsed_seconds": round(time.time()-started, 3),
        "limitations": ("Two committed fits, one seed, synthetic generators only, one raster per board. "
                        "The best-over-checkpoints read is chosen with the held-out labels and is a bound, "
                        "never the verdict; only the development-selected point is admissible. Nothing here "
                        "touches the deterministic granted-frame read."),
    }
    Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "decision": decision, "gates": gates,
                      "elapsed_seconds": payload["elapsed_seconds"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
