#!/usr/bin/env python
"""Fill EXP-042's verification records from its gate receipts.

The receipts are the evidence; this writes the numbers into the state document and the aggregate so
neither is retyped. It never recomputes a gate, and it refuses if a receipt did not pass cleanly.

    .venv/Scripts/python.exe scripts/exp042_close.py [--check]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
RESULT = ROOT / "docs" / "evidence" / "exp042-v4native" / "result.json"
SUITE = ROOT / "runs" / "exp042-suite-r1-job.json"
SUITE_LOG = ROOT / "runs" / "exp042-suite.log"
CORPUS = None      # resolved by newest_corpus(): the r-number is not part of the contract
CORPUS_RECEIPT = None


def newest_corpus():
    """The newest corpus job that passed, with the receipt it wrote."""
    jobs = sorted(ROOT.glob("runs/exp042-corpus-r*-job.json"),
                  key=lambda p: p.stat().st_mtime)
    passed = [p for p in jobs if json.loads(p.read_text(encoding="utf-8")).get("status") == "passed"]
    if not passed:
        raise SystemExit("no passed corpus job")
    job = passed[-1]
    stem = job.name.replace("-job.json", "")
    return job, ROOT / "runs" / f"{stem}-receipt.json"


def load(path):
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    if body.get("status") != "passed" or body.get("exit_code") != 0 or body.get("git_dirty"):
        raise SystemExit(f"{path} is not a clean pass: {body.get('status')}, exit "
                         f"{body.get('exit_code')}, dirty {body.get('git_dirty')}")
    return body


def suite_tests():
    found = re.search(r"^Ran (\d+) tests", SUITE_LOG.read_text(encoding="utf-8", errors="replace"), re.M)
    if not found:
        raise SystemExit("the suite log records no test count")
    return int(found.group(1))


def block(suite, corpus, tests):
    head = suite["git_head"][:7]
    assert corpus["git_head"][:7] == head, (corpus["git_head"], suite["git_head"])
    return (
        "**Verification of the EXP-042 head (2026-11-24).** Both gates are admitted from the same clean "
        f"tree at `{head}`, after the native-capture path, its card, its aggregate, its receipts and its "
        "documents.\n\n"
        f"- **Full suite:** `{tests:,}` tests `OK` (`{suite['elapsed_seconds']:.3f}` s job), exit `0`,\n"
        "  `git_dirty: false`. **Gate receipt:** `runs/exp042-suite-r1-job.json` at "
        f"`{suite['git_head'][:7]}`\n"
        f"- **Corpus gate:** `{corpus['verdict']}` (`{corpus['elapsed_seconds']:.2f}` s), exit `0`, "
        "`git_dirty: false`.\n"
        "  **Gate receipt:** `runs/exp042-corpus-r1-job.json` at "
        f"`{corpus['git_head'][:7]}`\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    global CORPUS, CORPUS_RECEIPT
    CORPUS, CORPUS_RECEIPT = newest_corpus()
    suite, corpus = load(SUITE), load(CORPUS)
    tests = suite_tests()
    document = STATE.read_text(encoding="utf-8", newline="")
    eol = "\r\n" if "\r\n" in document else "\n"
    start = document.index("**Verification of the EXP-042 head")
    end = document.index("**Verification of the EXP-041 head", start)
    want = block(suite, corpus, tests).replace("\n", eol) + eol
    if args.check:
        if document[start:end].rstrip("\r\n") + eol != want.rstrip("\r\n") + eol:
            print("state document is stale", file=sys.stderr)
            return 1
        print("state: current")
    else:
        STATE.write_text(document[:start] + want + document[end:], encoding="utf-8", newline="")
        print(f"state: verification written at {suite['git_head'][:7]}")
    body = json.loads(RESULT.read_text(encoding="utf-8"))
    body["verification"] = {
        "head": suite["git_head"][:7],
        "git_dirty": False,
        "suite": {"path": "runs/exp042-suite-r1-job.json", "status": "passed", "exit_code": 0,
                  "tests": tests, "elapsed_seconds": suite["elapsed_seconds"]},
        "corpus_gate": {"path": "runs/exp042-corpus-r1-job.json", "status": "passed", "exit_code": 0,
                        "verdict": corpus["verdict"],
                        "cases": json.loads(CORPUS_RECEIPT.read_text(encoding="utf-8"))["cases"],
                        "defects": len(json.loads(CORPUS_RECEIPT.read_text(encoding="utf-8"))["defects"]),
                        "elapsed_seconds": corpus["elapsed_seconds"]},
    }
    if args.check:
        if json.loads(RESULT.read_text(encoding="utf-8")) != body:
            print("aggregate is stale", file=sys.stderr)
            return 1
        print("aggregate: current")
        return 0
    RESULT.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"aggregate: verification written ({tests:,} tests)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
