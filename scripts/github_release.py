"""Publish the feed as a GitHub release, so the channel needs no web host of its own.

A release attaches files to a tag, and GitHub serves each attached file at two
stable addresses:

    https://github.com/<owner>/<repo>/releases/download/<tag>/<file>
    https://github.com/<owner>/<repo>/releases/latest/download/<file>

`latest/download/feed.json` is exactly the feed base `tetris-vision update --feed`
reads, and `latest/download/<wheel>` is where the tool installs a wheel from. So a
release that attaches `feed.json` and the wheels in the feed is the update channel,
with a certificate the standard library already trusts and no server to run.

Nothing is published without `--publish`, and publishing needs release notes from the
owner: public text is a reserved decision (AGENTS.md). With no `--publish`, the
command prints what it would upload and the addresses that result, and changes
nothing.

    .venv/Scripts/python.exe scripts/github_release.py --notes-file C:/tmp/notes.md
    .venv/Scripts/python.exe scripts/github_release.py --notes-file C:/tmp/notes.md --publish

`dist/feed/feed.json` must already exist (`scripts/release.py feed`), and every wheel
it lists is uploaded, so an older version stays downloadable for a rollback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release  # noqa: E402  (the project's own version and feed reader)

REMOTE = re.compile(r"github\.com[:/](?P<owner>[^/]+)/(?P<name>[^/.]+)(?:\.git)?$")


def repository(explicit: str | None) -> str:
    """`owner/name`, from the argument or from this checkout's origin remote."""
    if explicit:
        return explicit
    done = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT,
                          capture_output=True, text=True)
    match = REMOTE.search(done.stdout.strip())
    if done.returncode != 0 or match is None:
        raise SystemExit("github release: no origin remote names a GitHub repository; "
                         "pass --repo owner/name")
    return f"{match.group('owner')}/{match.group('name')}"


def assets(feed: Path) -> list:
    """The files the release carries: the wheels the feed lists and its document.

    Each wheel is checked against the size and digest the feed states, so what the
    release publishes is what the feed promises.
    """
    document = feed / "feed.json"
    if not document.is_file():
        raise SystemExit(f"github release: no feed at {document.as_posix()}; "
                         "run scripts/release.py feed first")
    listed = json.loads(document.read_text(encoding="utf-8"))
    if listed.get("format") != "tetris-vision-feed":
        raise SystemExit("github release: feed.json is not a tetris-vision-feed document")
    carried = [document]
    for entry in listed["packages"]:
        wheel = feed / entry["name"]
        if not wheel.is_file():
            raise SystemExit(f"github release: the feed lists {entry['name']} but the file "
                             f"is not at {wheel.as_posix()}")
        data = wheel.read_bytes()
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f"github release: {entry['name']} does not match the feed's "
                             "size and digest")
        carried.append(wheel)
    current = release.project_version()
    if not any(current in wheel.name for wheel in carried[1:]):
        raise SystemExit(f"github release: the feed carries no {current} wheel")
    return carried


def notes(path: Path | None, text: str | None) -> str | None:
    if path is not None:
        return path.read_text(encoding="utf-8")
    return text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=None, metavar="OWNER/NAME")
    parser.add_argument("--tag", default=None, metavar="TAG",
                        help="default: v<current version>")
    parser.add_argument("--feed", type=Path, default=ROOT / "dist" / "feed", metavar="DIR",
                        help="the feed folder to attach (default: dist/feed)")
    parser.add_argument("--notes", default=None, help="the release text, inline")
    parser.add_argument("--notes-file", type=Path, default=None, help="the release text, from a file")
    parser.add_argument("--draft", action="store_true", help="upload without publishing the release")
    parser.add_argument("--publish", action="store_true",
                        help="actually create the release; without it nothing leaves this machine")
    args = parser.parse_args(argv)
    name = repository(args.repo)
    version = release.project_version()
    tag = args.tag or f"v{version}"
    carried = assets(args.feed)
    text = notes(args.notes_file, args.notes)
    if args.publish and not text:
        raise SystemExit("github release: --publish needs the release notes of the person "
                         "publishing it; pass --notes or --notes-file")
    command = ["gh", "release", "create", tag, "--repo", name, "--title", tag]
    if text:
        command += ["--notes", text]
    else:
        command += ["--notes", ""]
    if args.draft:
        command.append("--draft")
    command += [path.as_posix() for path in carried]
    base = f"https://github.com/{name}/releases"
    found = {"check": "github-release", "repo": name, "tag": tag, "version": version,
             "publish": bool(args.publish), "draft": bool(args.draft),
             "assets": [{"name": path.name, "bytes": path.stat().st_size,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                        for path in carried],
             "feed_url": f"{base}/latest/download",
             "install_url": f"{base}/download/{tag}/" + next(
                 path.name for path in carried[1:] if version in path.name),
             "command": command}
    if not args.publish:
        found["status"] = "planned"
        print(json.dumps(found, indent=2))
        return 0
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"github release: gh exited {done.returncode}: "
                         f"{(done.stderr or done.stdout).strip()[-900:]}")
    found["status"] = "published"
    found["release"] = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else None
    print(json.dumps(found, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
