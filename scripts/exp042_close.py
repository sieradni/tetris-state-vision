#!/usr/bin/env python
"""Write an experiment's closing evidence from its gate receipts, in one command.

The tool discovers the newest clean gate receipts under `runs/`, checks that the code did not move
between them, and writes (a) the state document's verification block for that trial and (b) the
aggregate's `verification` and `receipts` blocks. It never recomputes a gate and never retypes a
number.

The aggregate keeps the suite and the corpus in *separate closing groups* - the suite under
`verification`, the corpus under `receipts` - because `tests/test_evidence_contract.py` refuses two
heads inside one group, and the corpus gate necessarily runs one document-commit before the suite it
closes (V-267).

The tool owns the whole sequence: until a suite is re-issued at the corpus head it writes a pending
block that cites the corpus gate and declares the suite, so every step of a close is one run of this
tool rather than a hand edit. Every trial's block is bounded by the next verification or checkpoint
heading, so a new trial is a registry entry, not a new script.

Idempotence: a second run against the same receipts writes the same bytes and reports `unchanged`;
`--check` verifies without writing and exits nonzero if anything is stale.

    .venv/Scripts/python.exe scripts/exp042_close.py --trial EXP-043
    .venv/Scripts/python.exe scripts/exp042_close.py --check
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

# One entry per trial whose closing evidence this tool writes. `corpus_glob` is shared because the
# corpus gate is a property of the corpus, not of the trial: EXP-043 cites the same admitted run.
# The suite is a property of the repository, not of a trial: one run closes every open trial, and
# every block cites the same receipt at the same head.
SUITE_GLOB = "runs/exp0[0-9][0-9]-suite-r*-job.json"

TRIALS = {
    "EXP-042": {
        "header": "**Verification of the EXP-042 head",
        "aggregate": "docs/evidence/exp042-v4native/result.json",
        "suite_glob": SUITE_GLOB,
        "corpus_glob": "runs/exp042-corpus-r*-job.json",
        "embargo": "2026-11-24",
    },
    "EXP-043": {
        "header": "**Verification of the EXP-043 head",
        "aggregate": "docs/evidence/exp043-trunkwidth/result.json",
        "suite_glob": SUITE_GLOB,
        "corpus_glob": "runs/exp042-corpus-r*-job.json",
        "embargo": "2026-11-24",
    },
    "EXP-044": {
        "header": "**Verification of the EXP-044 head",
        "aggregate": "docs/evidence/exp044-trunkwidth-longer/result.json",
        "suite_glob": SUITE_GLOB,
        "corpus_glob": "runs/exp042-corpus-r*-job.json",
        "embargo": "2026-11-24",
    },
    "EXP-045": {
        "header": "**Verification of the EXP-045 head",
        "aggregate": "docs/evidence/exp045-canonicalizer/result.json",
        "suite_glob": SUITE_GLOB,
        "corpus_glob": "runs/exp042-corpus-r*-job.json",
        "embargo": "2026-11-24",
    },
    "EXP-046": {
        "header": "**Verification of the EXP-046 head",
        "aggregate": "docs/evidence/exp046-occupancy-head/result.json",
        "suite_glob": SUITE_GLOB,
        "corpus_glob": "runs/exp042-corpus-r*-job.json",
        "embargo": "2026-11-24",
    },
}
BLOCK_BOUNDS = ("\n**Verification of the EXP-", "\n**Checkpoint ")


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


def block(trial, suite, corpus, tests, cases, defects):
    corpus_head, suite_head = corpus["git_head"][:7], suite["git_head"][:7]
    return (
        f"{TRIALS[trial]['header']} (2026-11-24).** The corpus gate is admitted from the clean tree at "
        f"`{corpus_head}`,\n"
        f"and the full suite from `{suite_head}`; the only commits between them edit documents, so both\n"
        "gates and this block share one code state. The aggregate keeps them in separate closing groups.\n\n"
        f"- **Corpus gate:** `{corpus['verdict']}` (`{corpus['elapsed_seconds']:.2f}` s, `{cases}` cases, "
        f"`{defects}` defects), exit `0`,\n"
        f"  `git_dirty: false`. **Gate receipt:** `runs/{Path(corpus['_path']).name}` at `{corpus_head}`\n"
        f"- **Full suite:** `{tests:,}` tests `OK` (`{suite['elapsed_seconds']:.3f}` s job), exit `0`, "
        "`git_dirty: false`.\n"
        f"  **Gate receipt:** `runs/{Path(suite['_path']).name}` at `{suite_head}`\n")


def pending_block(trial, corpus, cases, defects):
    """What a head carries before its suite exists: the corpus gate, and the suite declared.

    The corpus gate lands first by necessity - the suite cannot run at a head that still lacks a
    citation the plan contract can check - so this mode is part of one mechanical close.
    """
    head = corpus["git_head"][:7]
    return (
        f"{TRIALS[trial]['header']} (2026-11-24).** The corpus gate is admitted from the clean tree at "
        f"`{head}`. The full\n"
        "suite is re-issued at this head by the run that writes the next\n"
        f"`{TRIALS[trial]['suite_glob']}`.\n\n"
        f"- **Corpus gate:** `{corpus['verdict']}` (`{corpus['elapsed_seconds']:.2f}` s, `{cases}` cases, "
        f"`{defects}` defects), exit `0`,\n"
        f"  `git_dirty: false`. **Gate receipt:** `runs/{Path(corpus['_path']).name}` at `{head}`\n"
        "- **Full suite:** pending at this head.\n")


def block_bounds(document, header):
    """The block's start and the next heading that ends it, or None when the block is absent."""
    if header not in document:
        return None
    start = document.index(header)
    ends = [document.index(marker, start) for marker in BLOCK_BOUNDS if marker in document[start+1:]]
    if not ends:
        raise SystemExit(f"the {header!r} block has no successor heading to bound it")
    return start, min(ends)


def write_state(document, header, text):
    eol = "\r\n" if "\r\n" in document else "\n"
    want = text.replace("\n", eol)
    bounds = block_bounds(document, header)
    if bounds is not None:
        start, end = bounds
        current = document[start:end]
        if current.rstrip("\r\n") + eol == want.rstrip("\r\n") + eol:
            return document, False
        return document[:start] + want + eol + document[end:], True
    lines = document.splitlines(keepends=True)
    at = 1 if lines and lines[0].startswith("# ") else 0
    return "".join(lines[:at]) + eol + want + eol + "".join(lines[at:]), True


def close(trial, check=False):
    spec = TRIALS[trial]
    corpus_job = newest(spec["corpus_glob"])
    corpus = load(corpus_job)
    corpus.update(load(corpus_report(corpus_job)))
    corpus["_path"] = str(corpus_job.relative_to(ROOT))
    cases, defects = corpus["cases"], len(corpus["defects"])
    if corpus["verdict"] != "corpus-valid" or defects:
        raise SystemExit(f"the corpus gate is {corpus['verdict']} with {defects} defects")

    suite_job = newest(spec["suite_glob"])
    suite = load(suite_job)
    suite["_path"] = str(suite_job.relative_to(ROOT))
    if suite_closes_head(corpus["git_head"], suite["git_head"]):
        tests = suite_tests(suite_job)
        state_text = block(trial, suite, corpus, tests, cases, defects)
        verification = {
            "head": suite["git_head"][:7],
            "git_dirty": False,
            "suite": {"path": f"runs/{suite_job.name}", "status": "passed", "exit_code": 0,
                      "tests": tests, "elapsed_seconds": suite["elapsed_seconds"]},
        }
        note = f"suite {suite_job.name} at {suite['git_head'][:7]}, {tests:,} tests"
    else:
        state_text = pending_block(trial, corpus, cases, defects)
        verification = {"head": corpus["git_head"][:7], "git_dirty": False}
        note = "suite pending"

    document = STATE.read_text(encoding="utf-8", newline="")
    state_text, changed = write_state(document, spec["header"], state_text)
    result = ROOT / spec["aggregate"]
    body = load(result)
    body["receipts"]["corpus"] = f"runs/{corpus_job.name}"
    body["verification"] = verification
    aggregate = json.dumps(body, indent=1, sort_keys=True) + "\n"
    stale = changed or result.read_text(encoding="utf-8") != aggregate
    if check:
        if stale:
            print(f"{trial}: closing evidence is stale: re-run without --check", file=sys.stderr)
            return 1
        print(f"{trial}: current ({note}, corpus {corpus_job.name} at {corpus['git_head'][:7]}, "
              f"{cases} cases, {defects} defects)")
        return 0
    if changed:
        STATE.write_text(state_text, encoding="utf-8", newline="")
    result.write_text(aggregate, encoding="utf-8")
    print(f"{trial}: " + ("wrote" if stale else "unchanged") +
          f" ({note}, corpus {corpus_job.name} at {corpus['git_head'][:7]}, "
          f"{cases} cases, {defects} defects)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trial", choices=tuple(TRIALS), default=None)
    parser.add_argument("--check", action="store_true", help="verify only, never write")
    args = parser.parse_args(argv)
    trials = [args.trial] if args.trial else list(TRIALS)
    failures = 0
    for trial in trials:
        try:
            failures += close(trial, check=args.check)
        except SystemExit as refused:
            message = f"{trial}: {refused}"
            if args.check:
                print(message, file=sys.stderr)
                failures += 1
            else:
                raise
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
