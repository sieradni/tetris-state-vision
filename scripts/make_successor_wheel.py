"""Build a newer wheel from this checkout, to prove that an install can pick one up.

An update channel needs a second release to be a channel. This instrument builds one
without touching the checkout: it copies the tree, changes the version in the metadata
and the package, builds the wheel from that copy, and reports the files it changed. The
result is a real wheel with a real version; it is a **test artifact**, not a release, and
nothing here publishes it.

    .venv/Scripts/python.exe scripts/make_successor_wheel.py --version 0.5.3 \\
        --output C:/tmp/next-dist

It writes only its scratch copy (removed on exit), the wheel and its stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", ".venv-cuda", "runs", "dist", "data", "__pycache__", ".pytest_cache"}
VERSION = re.compile(r"^\d+\.\d+\.\d+$")


def copy_tree(target: Path) -> None:
    shutil.copytree(ROOT, target,
                    ignore=lambda folder, names: [name for name in names if name in SKIP])


ABOUT_PARSER = '''    about = commands.add_parser("about", help="print this install and the feed it updates from")
    about.add_argument("--config", type=Path, default=None, metavar="PATH")
'''
ABOUT_BRANCH = '''    elif args.command == "about":
        from . import update as releases
        print(json.dumps({"tool": "tetris-vision", "version": __version__,
                          "feed": releases.find_links(releases.feed_of(None, args.config))}))
'''


def add_about(tree: Path) -> list:
    """Give the copy one user-visible command its predecessor does not have.

    The update proof needs a successor whose behaviour can be seen, not only its
    version string. `tetris-vision about` prints the package version and the feed it
    updates from, so an install that has applied the update answers with exit `0`
    where the older one exits `9` (`usage-invalid`). Both anchors are exact strings
    from the checkout, and the patch refuses a tree that does not carry them once.
    """
    path = tree / "src" / "tetris_vision" / "cli.py"
    text = path.read_text(encoding="utf-8")
    anchors = (('    commands.add_parser("version", help="print tool, API, document and state versions as JSON")\n',
                ABOUT_PARSER),
               ('    elif args.command == "version":\n', ABOUT_BRANCH))
    for anchor, addition in anchors:
        if text.count(anchor) != 1:
            raise SystemExit(f"successor: cli.py carries the anchor {anchor.strip()!r} "
                             f"{text.count(anchor)} times, not once")
        text = text.replace(anchor, addition + anchor, 1)
    path.write_text(text, encoding="utf-8", newline="\n")
    return [{"path": "src/tetris_vision/cli.py", "change": "add the `about` command"}]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="the newer MAJOR.MINOR.PATCH")
    parser.add_argument("--output", type=Path, required=True, help="where the wheel is written")
    parser.add_argument("--add-about-command", action="store_true",
                        help="also add the `about` command, so the successor differs in behaviour")
    args = parser.parse_args(argv)
    if not VERSION.match(args.version):
        raise SystemExit("successor: --version must be MAJOR.MINOR.PATCH")
    current = re.search(r'^version = "([^"]+)"$',
                        (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
                        re.MULTILINE).group(1)
    if tuple(map(int, args.version.split("."))) <= tuple(map(int, current.split("."))):
        raise SystemExit(f"successor: {args.version} must be greater than {current}")
    args.output.mkdir(parents=True, exist_ok=True)
    changed = []
    with tempfile.TemporaryDirectory(prefix="tetris-vision-successor-") as scratch:
        tree = Path(scratch) / "tree"
        copy_tree(tree)
        for relative, head, tail in (
                ("pyproject.toml", 'version = "', '"'),
                ("src/tetris_vision/__init__.py", '__version__ = "', '"')):
            path = tree / relative
            text = path.read_text(encoding="utf-8")
            start = text.index(head) + len(head)
            end = text.index(tail, start)
            if text[start:end] != current:
                raise SystemExit(f"successor: {relative} says {text[start:end]!r}, not {current!r}")
            path.write_text(text[:start] + args.version + text[end:], encoding="utf-8")
            changed.append({"path": relative, "from": current, "to": args.version})
        if args.add_about_command:
            changed.extend(add_about(tree))
        built = subprocess.run(["uv", "build", "--wheel", "-o", str(args.output.resolve())],
                               cwd=tree, capture_output=True, text=True)
        if built.returncode != 0:
            raise SystemExit(f"successor: the build failed: {built.stderr.strip()[-900:]}")
    wheels = sorted(args.output.glob("*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"successor: {len(wheels)} wheels under {args.output}, expected one")
    wheel = wheels[0]
    if args.version not in wheel.name:
        raise SystemExit(f"successor: {wheel.name} does not carry {args.version}")
    print(json.dumps({"check": "successor-wheel", "version": args.version,
                      "wheel": wheel.as_posix(), "bytes": wheel.stat().st_size,
                      "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                      "changed": changed,
                      "note": "a test artifact for the update proof, not a release"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
