"""Prove a local wheel feed: install or upgrade one clean environment, then use it.

The environment is created without this checkout on its import path, the wheel is
installed from the feed with the documented command, and the installed tool is then
used for real: `tetris-vision version`, a synthetic generate, a CLI read, and the
review console's read -> record -> export -> validate round trip.

    # once, in a new environment
    uv venv C:/tmp/feed-env
    python scripts/verify_feed.py --action install --feed dist/feed \
        --venv C:/tmp/feed-env --expect-version 0.5.0 --report docs/feed-install-r1.json

    # after a newer wheel is in the same feed
    python scripts/verify_feed.py --action upgrade --feed dist/feed \
        --venv C:/tmp/feed-env --expect-version 0.5.1 --report docs/feed-upgrade-r1.json

Run it through `scripts/run_bounded.py` with a receipt when it may exceed 30 s, as a
release proof does. It writes only its report and its scratch directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_artifact  # noqa: E402  (its console flow is the installed package's own)

DOCUMENT_SCHEMA = "1.4"
DECISION = "needs_review"
REVIEW_STATUS = "required"
INSTALLED = "site-packages"


def run(arguments, *, cwd):
    done = subprocess.run([str(item) for item in arguments], cwd=cwd, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    return done.returncode, done.stdout.strip(), done.stderr.strip()


def check(condition, message):
    if not condition:
        raise SystemExit(f"feed check failed: {message}")


def python_of(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def script_of(venv: Path, name: str) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin") / (
        name + (".exe" if os.name == "nt" else ""))


def ensure_venv(venv: Path, action: str) -> None:
    if python_of(venv).is_file():
        return
    if action != "install":
        raise SystemExit(f"feed check failed: no environment at {venv.as_posix()} to upgrade")
    code, out, err = run(["uv", "venv", venv], cwd=venv.parent)
    check(code == 0, f"the clean environment could not be created: {err[-600:]}")


def install(feed: Path, python: Path, action: str) -> list:
    command = ["uv", "pip", "install", "--python", python, "--find-links", feed]
    if action == "upgrade":
        command.append("--upgrade")
    command.append("tetris-state-vision[train]")
    code, out, err = run(command, cwd=ROOT)
    check(code == 0, f"the {action} did not resolve from the feed: {err[-900:]}")
    return [str(item) for item in command]


def installed_facts(python: Path) -> dict:
    script = "\n".join([
        "import json",
        "import tetris_vision",
        "from importlib.metadata import version",
        "from tetris_vision import api",
        "print(json.dumps({'metadata': version('tetris-state-vision'),",
        "                  'code': tetris_vision.__version__,",
        "                  'module': tetris_vision.__file__,",
        "                  'api': api.version_info()}))",
    ])
    code, out, err = run([python, "-c", script], cwd=Path(tempfile.gettempdir()))
    check(code == 0, f"the installed package did not import: {err[-900:]}")
    return json.loads(out)


def feed_entry(feed: Path, expect: str) -> dict:
    document = json.loads((feed / "feed.json").read_text(encoding="utf-8"))
    matches = [entry for entry in document["packages"] if expect in entry["name"]]
    check(len(matches) == 1, f"the feed names {len(matches)} wheels for {expect}")
    return matches[0]


def read_facts(cli: Path, scratch: Path, expect: str, example_digest: str) -> tuple[dict, Path]:
    generated = scratch / "input"
    code, out, err = run([cli, "generate", "--count", 3, "--seed", 20261202,
                          "--output", generated], cwd=scratch)
    check(code == 0, f"generate failed from the installed wheel: {err[-600:]}")
    summary = json.loads(out)
    check(summary["generator_version"] == expect,
          f"generate reports {summary['generator_version']}, feed is {expect}")
    image = generated / "state-20261204-dense-diverse-clean/image.png"
    check(image.is_file(), f"generate wrote no dense render at {image}")
    document_path = scratch / "cli.json"
    code, out, err = run([cli, "read", image, "--checkpoint", "example",
                          "--out", document_path], cwd=scratch)
    check(code == 0, f"the installed read exited {code}: {err[-600:]}")
    document = json.loads(document_path.read_text(encoding="utf-8"))
    check(document["schema_version"] == DOCUMENT_SCHEMA,
          f"the document schema is {document['schema_version']}")
    check(document["decision"] == DECISION and document["reason"] == "needs-review",
          f"the read decided {document['decision']} / {document['reason']}")
    check(document["review"]["status"] == REVIEW_STATUS,
          f"the read carries review {document['review']['status']}")
    check(document["tool_version"] == expect,
          f"the document says {document['tool_version']}, feed is {expect}")
    check(document["model_id"] == example_digest,
          "the read's model_id is not the packaged artifact's digest")
    cells = [cell for row in document["state"]["board"]["rows"] for cell in row]
    settled = sum(cell["occupied"] is not None for cell in cells)
    check(settled > 0, "the installed read settled no cell")
    return ({"exit": code, "schema_version": document["schema_version"],
             "decision": document["decision"], "reason": document["reason"],
             "review_status": document["review"]["status"],
             "review_rows": len(document["review"]["unresolved"]),
             "settled_cells": settled, "tool_version": document["tool_version"],
             "model_id": document["model_id"]}, image)


def picture_to_review(cli: Path, scratch: Path) -> Path:
    """A generated picture whose read leaves a slot open: the clean one may leave none (V-524)."""
    batch = scratch / "batch.json"
    code, out, err = run([cli, "read", scratch / "input", "--checkpoint", "example",
                          "--out", batch], cwd=scratch)
    check(code == 0, f"the installed batch read exited {code}: {err[-600:]}")
    picture = verify_artifact.picture_with_work(
        json.loads(batch.read_text(encoding="utf-8"))["records"])
    check(picture is not None, "no read of the batch names a slot to review")
    return picture


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--action", choices=("install", "upgrade"), required=True)
    parser.add_argument("--feed", type=Path, required=True)
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--expect-version", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    feed = args.feed.resolve()
    check((feed / "feed.json").is_file(), f"no feed at {feed.as_posix()}: run release.py feed")
    scratch = Path(tempfile.mkdtemp(prefix="tetris-vision-feed-"))
    try:
        ensure_venv(args.venv, args.action)
        python = python_of(args.venv)
        command = install(feed, python, args.action)
        facts = installed_facts(python)
        check(INSTALLED in facts["module"],
              f"the import resolved outside the install: {facts['module']}")
        check(facts["metadata"] == args.expect_version,
              f"metadata says {facts['metadata']}, expected {args.expect_version}")
        check(facts["code"] == args.expect_version,
              f"code says {facts['code']}, expected {args.expect_version}")
        check(facts["api"]["document_schema"] == DOCUMENT_SCHEMA,
              f"the API reports schema {facts['api']['document_schema']}")
        entry = feed_entry(feed, args.expect_version)
        cli = script_of(args.venv, "tetris-vision")
        code, out, err = run([cli, "version"], cwd=scratch)
        check(code == 0 and json.loads(out)["tool_version"] == args.expect_version,
              f"the installed version command says {out!r} / {err[-300:]!r}")
        # The packaged digest is read from the installed artifact, not from the API.
        packaged = Path(facts["module"]).parent / "example-checkpoint" / "manifest.json"
        example = json.loads(packaged.read_text(encoding="utf-8"))
        read, _ = read_facts(cli, scratch, args.expect_version, example["weights_sha256"])
        console = verify_artifact.console_flow(
            scratch, python, picture_to_review(cli, scratch), args.expect_version)
        report = {"check": "feed", "action": args.action,
                  "feed": feed.as_posix(), "venv": args.venv.as_posix(),
                  "command": command, "expect_version": args.expect_version,
                  "installed": {"metadata": facts["metadata"], "code": facts["code"],
                                "module": facts["module"].replace(scratch.as_posix(), "<scratch>"),
                                "api": facts["api"]},
                  "wheel": entry, "read": read, "console": console}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"action": args.action, "version": facts["metadata"],
                          "wheel": entry["name"], "read": read["decision"],
                          "console_review": console["review_status"],
                          "report": args.report.as_posix()}))
        return 0
    finally:
        if not args.keep:
            import shutil
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
