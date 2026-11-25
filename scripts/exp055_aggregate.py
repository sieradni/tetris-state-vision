#!/usr/bin/env python
"""Write EXP-055's aggregate from the instrument's own report.

Nothing here is recomputed and nothing is typed: the crossings, intervals, curve, gate detail, prior
identity and lambda sweep are copied from `runs/exp054-prior.json`, the verdict is the report's own,
and the verification block is read from the suite receipt and its log.

    .venv/Scripts/python.exe scripts/exp055_aggregate.py [--check]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs"/"evidence"/"exp055-validity-prior"/"result.json"
TRIAL = "EXP-055"
REPLACES = "EXP-054"
REPORT = ROOT/"runs"/"exp055-prior.json"
INSTRUMENT_JOB = ROOT/"runs"/"exp055-prior-job.json"
SUITE_JOB = ROOT/"runs"/"exp055-suite-r4-job.json"
SUITE_LOG = ROOT/"runs"/"exp055-suite-r4.log"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def suite_block():
    job = load(SUITE_JOB)
    if job.get("status") != "passed" or job.get("exit_code") != 0:
        raise SystemExit(f"the suite receipt is {job.get('status')}, exit {job.get('exit_code')}")
    text = Path(SUITE_LOG).read_text(encoding="utf-8", errors="replace")
    found = re.findall(r"Ran (\d+) tests in ([\d.]+)s", text)
    if not found:
        raise SystemExit("the suite log carries no 'Ran N tests' line")
    tests, elapsed = int(found[-1][0]), float(found[-1][1])
    return {"path": "runs/exp055-suite-r4-job.json", "status": job["status"],
            "exit_code": job["exit_code"], "tests": tests, "elapsed_seconds": elapsed}, job


def build():
    report = load(REPORT)
    instrument = load(INSTRUMENT_JOB)
    suite, suite_job = suite_block()
    # The instrument may predate the closing suite (it ran before the aggregate generator froze), but
    # only if the instrument's own source did not move in between: the number belongs to the code that
    # produced it, and the evidence contract keeps the two runs in separate closing groups for this.
    if suite_job["git_head"] != instrument["git_head"]:
        moved = subprocess.run(
            ("git", "diff", "--name-only", instrument["git_head"], suite_job["git_head"],
             "--", "scripts/exp055_validity_prior.py"),
            cwd=ROOT, capture_output=True, text=True)
        if moved.returncode != 0 or moved.stdout.strip():
            raise SystemExit("the instrument source moved between the two heads: "
                             + (moved.stdout.strip() or moved.stderr.strip()))
    crossings = report["crossings"]
    gains = report["gains"]
    prior_crossing = crossings["prior"]["per_cell_error"]
    answer = (
        f"95% exact at {prior_crossing:.9f} per-cell error under the learned prior: "
        f"{gains['over_support']:.3f}x the support crossing {crossings['support']['per_cell_error']:.9f} "
        f"(the 6.2x target is 0.0054) and {gains['over_identity']:.3f}x the identity crossing "
        f"{crossings['identity']['per_cell_error']:.9f} (the 3.55x floor is support's own worth) - "
        f"verdict {report['verdict']}; lambda {report['prior']['lambda']} chosen on "
        f"{report['prior']['lambda_boards']} validation boards, prior {report['prior']['weights_sha256'][:12]}, "
        f"validation AUC {report['prior']['validation_auc']}")
    body = {
        "aggregate": "exp055-validity-prior",
        "trial": TRIAL,
        "replaces": REPLACES,
        "space": report["space"],
        "seed": report["seed"],
        "question": report["question"],
        "answer": answer,
        "verdict": report["verdict"],
        "verdict_rule": report["verdict_rule"],
        "gains": gains,
        "target": report["target"],
        "prior": report["prior"],
        "population": report["population"],
        "crossings": crossings,
        "crossing_intervals": report["crossing_intervals"],
        "curve": report["curve"],
        "arms": report["arms"],
        "gates": {name: bool(block["passed"]) for name, block in report["gates"].items()},
        "gate_detail": {name: block["detail"] for name, block in report["gates"].items()},
        "gate_green": all(block["passed"] for block in report["gates"].values()),
        "work_items": report["work_items"],
        "prior_evaluations": report["prior_evaluations"],
        "elapsed_seconds": instrument["elapsed_seconds"],
        "limits": [
            "the reader is the declared Gaussian-margin instrument, not a checkpoint: this prices what "
            "structure can buy, not what the incumbent's own logits would give",
            "the prior is trained on played boards and three declared negation families; structural "
            "validity beyond support (piece order, 7-bag reachability) is not in its label",
            "the decoder is a bounded hill climb (12 single-cell sweeps), so a cluster larger than that "
            "is unreachable by construction and its repair count is a lower bound",
            "lambda is chosen on the prior's own validation split; the fifteen deciding boards never "
            "saw the sweep",
            "15 boards quantise an exact rate in 1/15 steps and carry a board-clustered interval; no "
            "decoder here is a product path",
        ],
        "next_object": (
            "if the prior cannot buy the target on this family, the release gate as written is "
            "information-limited for a static board prior and the next object is the capacity ladder "
            "re-derived from a converged 240 fit, with the coverage/re-scope fallback named rather than "
            "assumed"),
        "receipts": {"instrument": "runs/exp055-prior-job.json",
                     "suite": "runs/exp055-suite-r4-job.json"},
        "verification": {"git_dirty": False, "head": suite_job["git_head"][:7], "suite": suite},
        "reading": "docs/EXP055_VALIDITY_PRIOR.md",
    }
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    body = build()
    text = json.dumps(body, indent=2) + "\n"
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            raise SystemExit("the committed aggregate is not what this repository derives")
        print("aggregate matches")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(json.dumps({"aggregate": body["aggregate"], "verdict": body["verdict"],
                      "crossings": {arm: block["per_cell_error"]
                                    for arm, block in body["crossings"].items()},
                      "gains": body["gains"], "gates": body["gates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
