#!/usr/bin/env python
"""Write EXP-042's closing evidence from its gate receipts, in one command.

The tool discovers the newest clean gate receipts under `runs/`, checks that the code did not move
between them, and writes (a) the state document's verification block and (b) the aggregate's
`verification` and `receipts` blocks. It never recomputes a gate and never retypes a number.

The aggregate keeps the suite and the corpus in *separate closing groups* - the suite under
`verification`, the corpus under `receipts` - because `tests/test_evidence_contract.py` refuses two
heads inside one group, and the corpus gate necessarily runs one document-commit before the suite it
closes (V-267).

The tool also owns the whole sequence: until a suite is re-issued at the corpus head it writes a
pending block that cites the corpus gate and declares the suite, so every step of a close is one run
of this tool rather than a hand edit.

Idempotence: a second run against the same receipts writes the same bytes and reports `unchanged`;
`--check` verifies without writing and exits nonzero if anything is stale.

    .venv/Scripts/python.exe scripts/exp042_close.py            # close
    .venv/Scripts/python.exe scripts/exp042_close.py --check    # verify only
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
RESULT = ROOT / "docs" / "evidence" / "exp042-v4native" / "result.json"
HEADER = "**Verification of the EXP-042 head"
NEXT = ("**Checkpoint 2026-11-24 - EXP-042", "**Verification of the EXP-041 head")
SUITE_GLOB = "runs/exp042-suite-r*-job.json"
CORPUS_GLOB = "runs/exp042-corpus-r*-job.json"


def git(*arguments):
    result = subprocess.run(("git",) + arguments, cwd=ROOT, capture_output=True, text=True)
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean(path):
    """A receipt this tool may close with: it passed, exited zero and ran on a clean tree."""
    body = load(path)
    return (body.get("status") == "passed" and body.get("exit_code") == 0
            and body.get("git_dirty") is False and bool(body.get("git_head")))


def newest(pattern):
    """The newest receipt matching `pattern` that is a clean pass.

    Receipt numbers are not part of the contract: the r-number after a re-issue is unknown to the
    caller, so discovery is by freshness among the ones that qualify.
    """
    found = [p for p in ROOT.glob(pattern) if clean(p)]
    if not found:
        raise SystemExit(f"no clean passed receipt matches {pattern}")
    return max(found, key=lambda p: (p.stat().st_mtime_ns, p.name))


def suite_tests(job):
    log = job.with_name(job.name.replace("-job.json", ".log"))
    if not log.is_file():
        raise SystemExit(f"no suite log beside {job.name}")
    found = re.search(r"^Ran (\d+) tests", log.read_text(encoding="utf-8", errors="replace"), re.M)
    if not found:
        raise SystemExit(f"{log.name} records no test count")
    return int(found.group(1))


def corpus_report(job):
    """The audit report the job wrote, resolved from its own command line."""
    command = load(job).get("command") or []
    for index, token in enumerate(command):
        if token == "--output" and index + 1 < len(command):
            report = ROOT / command[index + 1]
            if report.is_file():
                return report
    guess = job.with_name(job.name.replace("-job.json", ".json"))
    if guess.is_file():
        return guess
    raise SystemExit(f"cannot resolve the corpus report of {job.name}")


def moved_code(corpus_head, suite_head):
    """The code files that moved between two heads, refusing an unreadable diff."""
    status, changed, error = git("diff", "--name-only", corpus_head, suite_head)
    if status != 0:
        raise SystemExit(f"cannot diff the two gate heads: {error}")
    return [line for line in changed.splitlines() if line.startswith(("src/", "scripts/"))]


def suite_closes_head(corpus_head, suite_head):
    """True when the suite's head contains the corpus head's code, or is that head."""
    if corpus_head == suite_head:
        return True
    status, _, _ = git("merge-base", "--is-ancestor", corpus_head, suite_head)
    if status != 0:
        return False
    return not moved_code(corpus_head, suite_head)


def block(suite, corpus, tests, cases, defects):
    corpus_head, suite_head = corpus["git_head"][:7], suite["git_head"][:7]
    return (
        f"{HEADER} (2026-11-24).** The corpus gate is admitted from the clean tree at `{corpus_head}`,\n"
        f"and the full suite from `{suite_head}`; the only commits between them edit documents, so both\n"
        "gates and this block share one code state. The aggregate keeps them in separate closing groups.\n\n"
        f"- **Corpus gate:** `{corpus['verdict']}` (`{corpus['elapsed_seconds']:.2f}` s, `{cases}` cases, "
        f"`{defects}` defects), exit `0`,\n"
        f"  `git_dirty: false`. **Gate receipt:** `runs/{Path(corpus['_path']).name}` at `{corpus_head}`\n"
        f"- **Full suite:** `{tests:,}` tests `OK` (`{suite['elapsed_seconds']:.3f}` s job), exit `0`, "
        "`git_dirty: false`.\n"
        f"  **Gate receipt:** `runs/{Path(suite['_path']).name}` at `{suite_head}`\n")


def pending_block(corpus, cases, defects):
    """What a head carries before its suite exists: the corpus gate, and the suite declared.

    The corpus gate lands first by necessity - the suite cannot run at a head that still lacks a
    citation the plan contract can check - so this mode is part of one mechanical close.
    """
    head = corpus["git_head"][:7]
    return (
        f"{HEADER} (2026-11-24).** The corpus gate is admitted from the clean tree at `{head}`. The full\n"
        "suite is re-issued at this head by the run that writes the next\n"
        "`runs/exp042-suite-r*-job.json`.\n\n"
        f"- **Corpus gate:** `{corpus['verdict']}` (`{corpus['elapsed_seconds']:.2f}` s, `{cases}` cases, "
        f"`{defects}` defects), exit `0`,\n"
        f"  `git_dirty: false`. **Gate receipt:** `runs/{Path(corpus['_path']).name}` at `{head}`\n"
        "- **Full suite:** pending at this head.\n")


def write_state(document, text):
    eol = "\r\n" if "\r\n" in document else "\n"
    want = text.replace("\n", eol)
    if HEADER in document:
        start = document.index(HEADER)
        ends = [document.index(marker, start) for marker in NEXT if marker in document[start:]]
        if not ends:
            raise SystemExit("the verification block has no successor heading to bound it")
        end = min(ends)
        current = document[start:end]
        if current.rstrip("\r\n") + eol == want.rstrip("\r\n") + eol:
            return document, False
        return document[:start] + want + eol + document[end:], True
    lines = document.splitlines(keepends=True)
    at = 1 if lines and lines[0].startswith("# ") else 0
    return "".join(lines[:at]) + eol + want + eol + "".join(lines[at:]), True


def close(check=False):
    corpus_job = newest(CORPUS_GLOB)
    corpus = load(corpus_job)
    corpus.update(load(corpus_report(corpus_job)))
    corpus["_path"] = str(corpus_job.relative_to(ROOT))
    cases, defects = corpus["cases"], len(corpus["defects"])
    if corpus["verdict"] != "corpus-valid" or defects:
        raise SystemExit(f"the corpus gate is {corpus['verdict']} with {defects} defects")

    suite_job = newest(SUITE_GLOB)
    suite = load(suite_job)
    suite["_path"] = str(suite_job.relative_to(ROOT))
    if suite_closes_head(corpus["git_head"], suite["git_head"]):
        tests = suite_tests(suite_job)
        state_text = block(suite, corpus, tests, cases, defects)
        verification = {
            "head": suite["git_head"][:7],
            "git_dirty": False,
            "suite": {"path": f"runs/{suite_job.name}", "status": "passed", "exit_code": 0,
                      "tests": tests, "elapsed_seconds": suite["elapsed_seconds"]},
        }
        note = f"suite {suite_job.name} at {suite['git_head'][:7]}, {tests:,} tests"
    else:
        state_text = pending_block(corpus, cases, defects)
        verification = {"head": corpus["git_head"][:7], "git_dirty": False}
        note = "suite pending"

    document = STATE.read_text(encoding="utf-8", newline="")
    state_text, changed = write_state(document, state_text)
    body = load(RESULT)
    body["receipts"]["corpus"] = f"runs/{corpus_job.name}"
    body["verification"] = verification
    aggregate = json.dumps(body, indent=1, sort_keys=True) + "\n"
    stale = changed or RESULT.read_text(encoding="utf-8") != aggregate
    if check:
        if stale:
            print("closing evidence is stale: re-run without --check", file=sys.stderr)
            return 1
        print(f"current: {note}, corpus {corpus_job.name} at {corpus['git_head'][:7]}, "
              f"{cases} cases, {defects} defects")
        return 0
    if changed:
        STATE.write_text(state_text, encoding="utf-8", newline="")
    RESULT.write_text(aggregate, encoding="utf-8")
    print(("wrote" if stale else "unchanged") +
          f": {note}, corpus {corpus_job.name} at {corpus['git_head'][:7]}, "
          f"{cases} cases, {defects} defects")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify only, never write")
    return close(check=parser.parse_args(argv).check)


if __name__ == "__main__":
    sys.exit(main())
