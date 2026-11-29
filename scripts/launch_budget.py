"""Price a declared launch budget against what the same command already measured.

V-317: three launches in a row died on their own ceilings - a `768` MiB suite cap, a `900` s suite wall and a
`1,280` MiB scored pass - and every refusal was the declaration rather than a test or a model. V-318: the wall that
replaced it carried a priced total's margin, not the spread this machine actually shows. Both defects ask for the
same instrument: a pre-flight that reads the record, prices the declaration against it, and refuses with the
numbers that would have caught the mistake.

The record is the runner receipts and the instrument reports the command already wrote. From them this module
takes the largest measured peak commit and the measured length of the passing pass, and from the stage ledger it
takes the stages that account for that pass. A declaration is admitted only when

    declared memory >= MEMORY_MARGIN x the largest measured peak, and
    declared wall   >= WALL_MARGIN   x the measured passing pass,

which is the rule the record itself supports. `1,280` MiB and `3,300` s are refused here because a `1,282.7` MiB
census build raised `MemoryError` against that memory cap and the same `3,300` s wall expired with the fit
unfinished; `3,072` MiB and `5,400` s are admitted because the passing pass measured `2,069,757,952` B and
`2,862.492` s. A launch with no record is refused rather than admitted on a guess: the whole point of the defect is
that an unpriced declaration is what failed.

Usage, before a bounded launch:

    .venv/Scripts/python.exe scripts/launch_budget.py --memory-mib 3072 --wall-seconds 5400 \
        --record runs/<name>-job.json --report runs/<name>/report.json --stages docs/<stages>.json

Exit codes: 0 admitted, 1 refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MIB = 1024 ** 2
# A quarter over the measured peak is the smallest margin this record supports: the fit needed more than `2,520` s
# where the passing pass measured `2,015.682` s (`1.25x`), and the pass that died at a `1,280` MiB cap had `1,282.7`
# MiB in it, so a declaration at the measured peak is already a refusal.
MEMORY_MARGIN = 1.25
WALL_MARGIN = 1.25

ADMITTED = "launch-budget-admitted"
REFUSED = "launch-budget-refused"


def _relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _mib(value):
    return f"{value / MIB:,.1f}"


def _bytes(value):
    return f"{int(value):,}"


def _seconds(value):
    return f"{value:,.3f}"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def record(paths, stages=None):
    """What the record measured for this command: peaks, the passing pass, and the stages that account for it."""
    receipts, reports = {}, {}
    for path in paths:
        body = load(path)
        if "peak_job_commit_bytes" in body and ("supervisor_pid" in body or "job_name" in body):
            receipts[_relative(path)] = body
        elif "instrument" in body or "read" in body:
            reports[_relative(path)] = body
    peaks = {name: body["peak_job_commit_bytes"] for name, body in receipts.items()
             if body.get("peak_job_commit_bytes")}
    passed = {name: body for name, body in receipts.items()
              if body.get("status") == "passed" and body.get("elapsed_seconds")}
    chosen = max(passed.items(), key=lambda item: item[1]["elapsed_seconds"]) if passed else None
    fitted = None
    for body in reports.values():
        fitted = (body.get("read") or {}).get("fit_seconds", fitted)
    ledger = load(stages) if stages else {}
    return {"peaks": peaks,
            "peak_bytes": max(peaks.values()) if peaks else None,
            "pass": {"seconds": chosen[1]["elapsed_seconds"], "receipt": chosen[0]} if chosen else None,
            "stages": {"fit": fitted,
                       "secs": {entry["stage"]: entry["seconds"]
                                for entry in ledger.get("stages") or []}},
            "notes": dict(ledger.get("receipt_notes") or {}),
            "receipts": {name: {"status": body.get("status"),
                                "seconds": body.get("elapsed_seconds"),
                                "peak_bytes": body.get("peak_job_commit_bytes"),
                                "memory_bytes": body.get("memory_bytes")}
                         for name, body in receipts.items()}}


def _stage_itemisation(measured):
    entries = sorted(measured["stages"]["secs"].items(), key=lambda item: -item[1])
    if not entries:
        return ""
    return "; measured stages: " + ", ".join(f"{name} {_seconds(seconds)} s" for name, seconds in entries)


def _memory(declared_bytes, measured):
    largest = measured["peak_bytes"]
    required = int(largest * MEMORY_MARGIN)
    peak_receipt = max(measured["peaks"], key=measured["peaks"].get)
    if declared_bytes >= required:
        passing = measured["receipts"].get(measured["pass"]["receipt"]) or {}
        passing_peak = passing.get("peak_bytes") or largest
        return {"verdict": ADMITTED, "declared_bytes": declared_bytes, "required_bytes": required,
                "headroom_bytes": declared_bytes - required,
                "reason": (f"memory: {_mib(declared_bytes)} MiB ({_bytes(declared_bytes)} B) clears the "
                           f"{_mib(required)} MiB this record requires, with {_bytes(declared_bytes - required)} B "
                           f"spare over the {_mib(largest)} MiB peak ({_bytes(largest)} B at {peak_receipt}); the "
                           f"pass that was admitted peaked at {_bytes(passing_peak)} B ({_mib(passing_peak)} MiB, "
                           f"{measured['pass']['receipt']}).")}
    failures = []
    for name, body in measured["receipts"].items():
        if body["status"] == "passed" or not body.get("peak_bytes"):
            continue
        note = measured["notes"].get(name, "failed")
        cap = f" under a {_mib(body['memory_bytes'])} MiB declaration" if body.get("memory_bytes") else ""
        failures.append(f"the same command {note} at a {_mib(body['peak_bytes'])} MiB peak "
                        f"({_bytes(body['peak_bytes'])} B){cap} ({name})")
    because = ("; " + "; ".join(failures)) if failures else ""
    return {"verdict": REFUSED, "declared_bytes": declared_bytes, "required_bytes": required,
            "headroom_bytes": declared_bytes - required,
            "reason": (f"memory: {_mib(declared_bytes)} MiB ({_bytes(declared_bytes)} B) is below the "
                       f"{_mib(required)} MiB ({_bytes(required)} B) this record requires - {MEMORY_MARGIN}x the "
                       f"largest measured peak, {_mib(largest)} MiB at {peak_receipt}{because}.")}


def _wall(declared_seconds, measured):
    passing = measured["pass"]["seconds"]
    required = passing * WALL_MARGIN
    fit = measured["stages"]["fit"]
    fit_clause = f"; the fit alone measured {_seconds(fit)} s" if fit else ""
    if declared_seconds >= required:
        return {"verdict": ADMITTED, "required_seconds": required,
                "headroom_seconds": declared_seconds - required,
                "reason": (f"wall: {_seconds(declared_seconds)} s clears the {_seconds(required)} s this record "
                           f"requires - {WALL_MARGIN}x the {_seconds(passing)} s the passing pass took "
                           f"({measured['pass']['receipt']}) - with {_seconds(declared_seconds - required)} s spare"
                           f"{fit_clause}{_stage_itemisation(measured)}.")}
    overruns = [f"{name} ({body['status']}) expired at {_seconds(body['seconds'])} s"
                for name, body in measured["receipts"].items()
                if body["status"] == "wall_timeout" and body.get("seconds")]
    overrun_clause = f", and {overruns[0]} with that fit unfinished" if overruns else ""
    return {"verdict": REFUSED, "required_seconds": required,
            "headroom_seconds": declared_seconds - required,
            "reason": (f"wall: {_seconds(declared_seconds)} s is below the {_seconds(required)} s this record "
                       f"requires - {WALL_MARGIN}x the {_seconds(passing)} s the passing pass took "
                       f"({measured['pass']['receipt']}){fit_clause}{overrun_clause}.")}


def price(memory_mib, wall_seconds, measured):
    """Admit or refuse one declaration, with the measured numbers that decide it."""
    declared_bytes = int(round(float(memory_mib) * MIB))
    declaration = {"memory_mib": float(memory_mib), "memory_bytes": declared_bytes,
                   "wall_seconds": float(wall_seconds)}
    if not measured.get("peak_bytes") or not measured.get("pass"):
        reason = ("no measured cost in the record: a declaration cannot be priced against nothing, and an "
                  "unpriced declaration is what V-317 and V-318 record as the defect")
        return {"verdict": REFUSED, "declaration": declaration,
                "memory": {"verdict": REFUSED, "reason": reason},
                "wall": {"verdict": REFUSED, "reason": reason}, "reasons": [reason]}
    memory = _memory(declared_bytes, measured)
    wall = _wall(float(wall_seconds), measured)
    verdict = ADMITTED if memory["verdict"] == ADMITTED and wall["verdict"] == ADMITTED else REFUSED
    reasons = [memory["reason"], wall["reason"]]
    return {"verdict": verdict, "declaration": declaration, "memory": memory, "wall": wall, "reasons": reasons}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--memory-mib", type=float, required=True)
    parser.add_argument("--wall-seconds", type=float, required=True)
    parser.add_argument("--record", type=Path, nargs="+", required=True,
                        help="runner receipts of the same command")
    parser.add_argument("--report", type=Path, help="the instrument report of the same command")
    parser.add_argument("--stages", type=Path, help="the measured stage ledger")
    args = parser.parse_args(argv)
    paths = list(args.record) + ([args.report] if args.report else [])
    verdict = price(args.memory_mib, args.wall_seconds, record(paths, stages=args.stages))
    print(json.dumps({key: value for key, value in verdict.items() if key != "reasons"}, indent=2))
    for reason in verdict["reasons"]:
        print(reason)
    print(verdict["verdict"], flush=True)
    return 0 if verdict["verdict"] == ADMITTED else 1


if __name__ == "__main__":
    raise SystemExit(main())
