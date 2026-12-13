"""Prove the update channel on a real install: publish, discover, apply, keep working.

The steps are the ones a user takes, in their order, using only the release folder:

1. publish the current wheel to a feed (`scripts/release.py feed`);
2. make a new environment and install from the feed with the documented command;
3. save the feed in the tool's own configuration, then use the tool (a synthetic
   generate, a read, a drawing) - that is the data and the settings that must survive;
4. publish a newer wheel to the same feed, which changes nothing in the install;
5. `tetris-vision update --check` discovers it, `tetris-vision update` applies it;
6. the installed copy reports the new version, reads the same image again, and the
   configuration and the user's files are byte-identical to before the update.

Every step is a real process with a real exit status; nothing is read from this
checkout. Run it through `scripts/run_bounded.py` with a receipt when it may exceed
30 s, as any other release proof.

    .venv/Scripts/python.exe scripts/verify_update.py --baseline <wheel A> \\
        --successor <wheel B> --venv C:/tmp/ctx-update-env --user C:/tmp/ctx-update-user \\
        --report docs/update-proof-r1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release  # noqa: E402  (the project's own publish step, not a copy of it)

DOCUMENT_SCHEMA = "1.4"
DECISION = "needs_review"
SEED = 20261202


def run(arguments, *, cwd, timeout=900):
    started = time.perf_counter()
    done = subprocess.run([str(item) for item in arguments], cwd=cwd, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return {"command": [str(item) for item in arguments], "exit": done.returncode,
            "stdout": done.stdout.strip(), "stderr": done.stderr.strip(),
            "seconds": round(time.perf_counter() - started, 3)}


def check(condition, message):
    if not condition:
        raise SystemExit(f"update proof failed: {message}")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def python_of(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def script_of(venv: Path, name: str) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin") / (
        name + (".exe" if os.name == "nt" else ""))


def wheel_version(path: Path) -> str:
    return path.name.split("-")[1]


def publish(dist: Path, feed: Path) -> dict:
    """The project's own publish step: the feed is written from the wheels in `dist`."""
    return release.feed(dist=dist, output=feed)


def step(arguments, *, cwd, done):
    result = run(arguments, cwd=cwd)
    done.append({"step": len(done) + 1, **result})
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True, help="the wheel to install")
    parser.add_argument("--successor", type=Path, required=True, help="the newer wheel to publish")
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--user", type=Path, required=True, help="the user's working folder")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    for path, name in ((args.baseline, "baseline"), (args.successor, "successor")):
        check(path.is_file(), f"the {name} wheel is missing: {path}")
    baseline, successor = wheel_version(args.baseline), wheel_version(args.successor)
    check(baseline != successor, "the two wheels carry the same version")
    check((ROOT / "pyproject.toml").is_file(), "run this from the checkout")
    user = args.user.resolve()
    if user.exists():
        raise SystemExit(f"update proof failed: --user must be a new folder, {user} is preserved")
    user.mkdir(parents=True)
    dist, feed = user / "dist", user / "feed"
    dist.mkdir()
    config = user / "config.json"
    data = user / "data"
    done = []

    # 1. Publish the current wheel, and only it.
    shutil.copy2(args.baseline, dist / args.baseline.name)
    first = publish(dist, feed)
    check(first["version"] == baseline, f"the feed is {first['version']}, not {baseline}")
    check((feed / "feed.json").is_file(), "the feed wrote no feed.json")

    # 2. The documented install, into a new environment, with the checkout off the path.
    step(["uv", "venv", args.venv], cwd=user, done=done)
    install = step(["uv", "pip", "install", "--python", python_of(args.venv),
                    "--find-links", feed, "tetris-state-vision[train]"], cwd=user, done=done)
    check(install["exit"] == 0, f"the install from the feed failed: {install['stderr'][-900:]}")
    cli = script_of(args.venv, "tetris-vision")
    python = python_of(args.venv)
    check(cli.is_file(), f"the install wrote no console script at {cli}")

    # 3. Save the feed in the tool's own configuration and use the installed tool.
    saved = step([cli, "update", "--feed", feed, "--save", "--config", config, "--check"],
                 cwd=user, done=done)
    check(saved["exit"] == 0, f"the installed update command failed: {saved['stderr'][-600:]}")
    saved_document = json.loads(saved["stdout"])
    check(saved_document["available"] == baseline,
          f"the installed copy found {saved_document['available']} while {baseline} is published")
    version_before = step([cli, "version"], cwd=user, done=done)
    check(version_before["exit"] == 0, version_before["stderr"][-600:])
    generated = step([cli, "generate", "--count", 3, "--seed", SEED, "--output", data],
                     cwd=user, done=done)
    check(generated["exit"] == 0, f"generate failed: {generated['stderr'][-600:]}")
    renders = sorted(data.glob("state-*-dense-diverse-clean/image.png"))
    check(len(renders) == 1, f"generate wrote {len(renders)} dense renders under {data}")
    image = renders[0]
    read_path = data / "read-before.json"
    read_before = step([cli, "read", image, "--checkpoint", "example", "--out", read_path],
                       cwd=user, done=done)
    check(read_before["exit"] == 0, f"the read failed: {read_before['stderr'][-600:]}")
    document_before = json.loads(read_path.read_text(encoding="utf-8"))
    check(document_before["tool_version"] == baseline,
          f"the document says {document_before['tool_version']}, installed {baseline}")
    check(document_before["decision"] == DECISION, document_before["decision"])
    drawing = data / "read-before.png"
    drawn = step([cli, "draw", "--input", read_path, "--out", drawing], cwd=user, done=done)
    check(drawn["exit"] == 0, f"draw failed: {drawn['stderr'][-600:]}")
    kept = {path.relative_to(user).as_posix(): digest(path)
            for path in (config, read_path, drawing, image)}
    check(json.loads(config.read_text(encoding="utf-8"))["feed"], "the saved feed is empty")

    # 4. A newer wheel reaches the same feed. The install is untouched until it asks.
    shutil.copy2(args.successor, dist / args.successor.name)
    second = publish(dist, feed)
    check(second["version"] == baseline,
          "the feed's own version field is the checkout's, so it names the current release")
    listed = {entry["name"] for entry in second["packages"]}
    check({args.baseline.name, args.successor.name} <= listed,
          f"the feed does not list both wheels: {sorted(listed)}")
    untouched = step([cli, "version"], cwd=user, done=done)
    check(untouched["exit"] == 0 and json.loads(untouched["stdout"])["tool_version"] == baseline,
          "publishing a wheel changed the installed copy by itself")
    unpublished = step([cli, "update", "--check", "--config", config], cwd=user, done=done)
    check(unpublished["exit"] == 0, unpublished["stderr"][-600:])
    offer = json.loads(unpublished["stdout"])
    check(offer["available"] == successor,
          f"the check discovered {offer['available']}, published {successor}")
    check(offer["status"] == "update-available", offer["status"])
    expected_digest = hashlib.sha256(args.successor.read_bytes()).hexdigest()
    check(offer["wheel"]["sha256"] == expected_digest,
          "the offered digest is not the successor wheel's")

    # 5. The installed copy applies it, with no file copied by hand. On Windows the running
    #    launcher cannot replace itself, so the tool hands the install to a helper that starts
    #    as this command exits; wait for its completion record, which is the tool's own.
    applied = step([cli, "update", "--config", config], cwd=user, done=done)
    check(applied["exit"] == 0, f"the update failed: {applied['stderr'][-900:]}")
    applied_document = json.loads(applied["stdout"])
    check(applied_document["status"] in ("updated", "scheduled"), applied_document["status"])
    completion = None
    if applied_document["status"] == "scheduled":
        record = Path(applied_document["report"])
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if record.is_file():
                completion = json.loads(record.read_text(encoding="utf-8"))
                if completion.get("status") != "updated":
                    break
                break
            time.sleep(1.0)
        check(completion is not None, f"the update helper wrote no record at {record}")
        check(completion["status"] == "updated",
              f"the update helper reported {completion['status']}: {completion.get('detail')}")
        check(completion["installed"] == successor,
              f"the helper installed {completion['installed']}, expected {successor}")
    else:
        check(applied_document["installed"] == successor,
              f"the update installed {applied_document['installed']}, expected {successor}")

    # 6. The installed copy reports the new version and still works on its own files.
    version_after = step([cli, "version"], cwd=user, done=done)
    check(version_after["exit"] == 0, version_after["stderr"][-600:])
    reported = json.loads(version_after["stdout"])
    check(reported["tool_version"] == successor,
          f"the version command says {reported['tool_version']}, expected {successor}")
    check(reported["document_schema"] == DOCUMENT_SCHEMA, reported["document_schema"])
    read_path_after = data / "read-after.json"
    read_after = step([cli, "read", image, "--checkpoint", "example", "--out", read_path_after],
                      cwd=user, done=done)
    check(read_after["exit"] == 0, f"the post-update read failed: {read_after['stderr'][-900:]}")
    document_after = json.loads(read_path_after.read_text(encoding="utf-8"))
    check(document_after["tool_version"] == successor,
          f"the post-update document says {document_after['tool_version']}")
    check(document_after["decision"] == DECISION, document_after["decision"])
    check(document_after["review"]["status"] == document_before["review"]["status"],
          "the review status changed across the update")
    drawing_after = data / "read-after.png"
    drawn_after = step([cli, "draw", "--input", read_path_after, "--out", drawing_after],
                       cwd=user, done=done)
    check(drawn_after["exit"] == 0, f"the post-update draw failed: {drawn_after['stderr'][-600:]}")
    quiet = step([cli, "update", "--check", "--config", config], cwd=user, done=done)
    check(quiet["exit"] == 0, quiet["stderr"][-600:])
    check(json.loads(quiet["stdout"])["status"] == "up-to-date",
          "the updated copy still reports an update available")
    kept_after = {path.relative_to(user).as_posix(): digest(path)
                  for path in (config, read_path, drawing, image)}
    check(kept_after == kept,
          "the update changed the user's configuration, image or earlier document")

    report = {"check": "update-cycle", "baseline": baseline, "successor": successor,
              "feed": feed.as_posix(), "venv": args.venv.as_posix(),
              "user": user.as_posix(),
              "wheels": {version: {"name": path.name, "bytes": path.stat().st_size,
                                   "sha256": digest(path)}
                         for version, path in ((baseline, args.baseline),
                                               (successor, args.successor))},
              "install_command": install["command"],
              "update_command": applied_document.get("command") or (
                  completion or {}).get("command"),
              "update_apply": {"mode": applied_document["status"],
                               "helper": applied_document.get("helper"),
                               "completion": completion},
              "discovered": {"before_publish": saved_document["available"],
                             "after_publish": offer["available"],
                             "status": offer["status"],
                             "wheel": offer["wheel"]},
              "versions": {"installed": baseline, "after_update": reported["tool_version"],
                           "document_before": document_before["tool_version"],
                           "document_after": document_after["tool_version"],
                           "document_schema": reported["document_schema"]},
              "kept_bytes": kept, "kept_unchanged": True,
              "read": {"decision_before": document_before["decision"],
                       "decision_after": document_after["decision"],
                       "review_before": document_before["review"]["status"],
                       "review_after": document_after["review"]["status"]},
              "steps": done,
              "status": "passed"}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"install": baseline, "updated": successor,
                      "discovered": offer["status"], "applied": applied_document["status"],
                      "version_after": reported["tool_version"], "kept_unchanged": True,
                      "status": "passed", "report": args.report.as_posix()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
