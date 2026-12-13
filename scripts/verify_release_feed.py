"""Check the published GitHub release exactly as a user reaches it, over public TLS.

The folder and local-TLS proofs (`verify_update.py`, `verify_update_url.py`) establish the
channel. This one reads the real address: the public certificate, the release page's
`latest/download/feed.json`, the tagged wheel URL, and the tool's own update command.

    .venv/Scripts/python.exe scripts/verify_release_feed.py --repo sieradni/tetris-state-vision \\
        --version 0.5.3 --venv C:/tmp/gh-env --user C:/tmp/gh-user \\
        --report docs/release-feed-check-r1.json

What it asserts: the feed document and the wheel are served with a public certificate; the
feed's digest is the digest of the bytes at the wheel's URL; the documented install command
installs that version; the installed copy saves the feed and reports `up-to-date`; and a
read still runs and says `needs_review`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

DOCUMENT_SCHEMA = "1.4"
DECISION = "needs_review"
SEED = 20261202


def run(arguments, *, cwd, timeout=1800):
    started = time.perf_counter()
    done = subprocess.run([str(item) for item in arguments], cwd=cwd, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return {"command": [str(item) for item in arguments], "exit": done.returncode,
            "stdout": done.stdout.strip(), "stderr": done.stderr.strip(),
            "seconds": round(time.perf_counter() - started, 3)}


def check(condition, message):
    if not condition:
        raise SystemExit(f"release check failed: {message}")


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def python_of(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def script_of(venv: Path, name: str) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin") / (
        name + (".exe" if os.name == "nt" else ""))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, metavar="OWNER/NAME")
    parser.add_argument("--version", required=True)
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--user", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    user = args.user.resolve()
    if user.exists():
        raise SystemExit(f"release check failed: --user must be a new folder, {user} is preserved")
    user.mkdir(parents=True)
    base = f"https://github.com/{args.repo}/releases"
    feed_url = f"{base}/latest/download"
    wheel = f"tetris_state_vision-{args.version}-py3-none-any.whl"
    install_url = f"{base}/download/v{args.version}/{wheel}"
    done = []

    # 1. The published feed, over the public certificate, and the bytes it names.
    text = fetch(f"{feed_url}/feed.json")
    feed = json.loads(text)
    check(feed.get("format") == "tetris-vision-feed", "the published feed.json has the wrong format")
    entry = next((item for item in feed["packages"] if item["name"] == wheel), None)
    check(entry is not None, f"the published feed lists no {wheel}")
    data = fetch(install_url)
    served = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    check(served["sha256"] == entry["sha256"],
          f"the wheel at {install_url} is not the wheel feed.json names")
    check(served["bytes"] == entry["bytes"], "the wheel's size is not the feed's size")

    # 2. The documented install, into a new environment.
    done.append({"step": len(done) + 1, **run(["uv", "venv", args.venv], cwd=user)})
    install = run(["uv", "pip", "install", "--python", python_of(args.venv),
                   f"tetris-state-vision[train] @ {install_url}"], cwd=user)
    done.append({"step": len(done) + 1, **install})
    check(install["exit"] == 0, f"the install failed: {install['stderr'][-900:]}")
    cli = script_of(args.venv, "tetris-vision")
    check(cli.is_file(), f"the install wrote no console script at {cli}")

    # 3. The installed copy uses the real feed and finds nothing newer.
    config = user / "config.json"
    saved = run([cli, "update", "--feed", feed_url, "--save", "--config", config, "--check"],
                cwd=user)
    done.append({"step": len(done) + 1, **saved})
    check(saved["exit"] == 0, f"the update command failed: {saved['stderr'][-900:]}")
    record = json.loads(saved["stdout"])
    check(record["feed"] == feed_url, record["feed"])
    check(record["available"] == args.version, record["available"])
    check(record["status"] == "up-to-date", record["status"])
    check(record["wheel"]["sha256"] == entry["sha256"], "the tool reports another digest")
    version = run([cli, "version"], cwd=user)
    done.append({"step": len(done) + 1, **version})
    reported = json.loads(version["stdout"])
    check(reported["tool_version"] == args.version, reported["tool_version"])
    check(reported["document_schema"] == DOCUMENT_SCHEMA, reported["document_schema"])

    # 4. The install still reads.
    data_dir = user / "data"
    generated = run([cli, "generate", "--count", 3, "--seed", SEED, "--output", data_dir], cwd=user)
    done.append({"step": len(done) + 1, **generated})
    check(generated["exit"] == 0, f"generate failed: {generated['stderr'][-600:]}")
    image = sorted(data_dir.glob("state-*-dense-diverse-clean/image.png"))[0]
    document_path = data_dir / "read.json"
    read = run([cli, "read", image, "--checkpoint", "example", "--out", document_path], cwd=user)
    done.append({"step": len(done) + 1, **read})
    check(read["exit"] == 0, f"the read failed: {read['stderr'][-900:]}")
    document = json.loads(document_path.read_text(encoding="utf-8"))
    check(document["tool_version"] == args.version, document["tool_version"])
    check(document["decision"] == DECISION, document["decision"])

    report = {"check": "release-feed", "repo": args.repo, "version": args.version,
              "feed_url": feed_url, "install_url": install_url,
              "feed": {"format": feed["format"], "version": feed.get("version"),
                       "packages": [item["name"] for item in feed["packages"]]},
              "wheel": {"name": wheel, **served, "matches_feed": True},
              "version_reported": reported, "update_check": record,
              "read": {"decision": document["decision"],
                       "review": document["review"]["status"],
                       "tool_version": document["tool_version"]},
              "steps": done, "status": "passed"}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"repo": args.repo, "version": args.version, "feed": feed_url,
                      "wheel_sha256": served["sha256"], "status": "passed",
                      "report": args.report.as_posix()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
