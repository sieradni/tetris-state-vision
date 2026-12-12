"""Release engineering for this checkout: one version, one changelog, one digest list.

Three commands, all read-mostly and none of them a research run:

    python scripts/release.py check      # versions and documents agree
    python scripts/release.py bump 0.5.0 # move the version in every file that carries it
    python scripts/release.py manifest   # sha256 and size for each built artifact

`check` is also called from `tests/test_release_contract.py`, so a version that
drifts between `pyproject.toml`, the package, the changelog and the docs fails a
test instead of a release. `manifest` writes `dist/release.json`, so a user can
verify the wheel they received without trusting a copied digest. Publishing is not
one of these commands: docs/RELEASES.md states the release steps and the boundary.
"""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
PACKAGE_INIT = ROOT / "src" / "tetris_vision" / "__init__.py"
CONTRACT = ROOT / "src" / "tetris_vision" / "contract.py"
STATE = ROOT / "src" / "tetris_vision" / "state.py"
CHANGELOG = ROOT / "CHANGELOG.md"
README = ROOT / "README.md"
RELEASES = ROOT / "docs" / "RELEASES.md"
DIST = ROOT / "dist"
# Test fixtures carry the installed version, so a bump keeps them honest instead of
# leaving a literal that only passes at the old version.
PINNED = (ROOT / "tests" / "test_viewer_contract.py",
          ROOT / "tests" / "test_review_labels.py")
VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")
ARTIFACT_SUFFIXES = (".whl", ".tar.gz")


class ReleaseError(RuntimeError):
    """A version, a changelog or a document disagrees; nothing was written."""


def project_version() -> str:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["version"]


def code_version() -> str:
    match = re.search(r'^__version__ = "([^"]+)"$',
                      PACKAGE_INIT.read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        raise ReleaseError("src/tetris_vision/__init__.py has no __version__ line")
    return match.group(1)


def _contract():
    spec = importlib.util.spec_from_file_location("_release_contract", CONTRACT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def state_schema() -> str:
    match = re.search(r'^SCHEMA_VERSION = "([^"]+)"$',
                      STATE.read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        raise ReleaseError("src/tetris_vision/state.py has no SCHEMA_VERSION line")
    return match.group(1)


def check() -> dict:
    """Refuse a tree whose version, changelog, docs or dist disagree."""
    version = project_version()
    contract = _contract()
    problems = []
    if code_version() != version:
        problems.append(f"pyproject says {version}, the package says {code_version()}")
    readme = README.read_text(encoding="utf-8")
    wheel = f"dist/tetris_state_vision-{version}-py3-none-any.whl"
    if wheel not in readme:
        problems.append(f"README does not name the current wheel {wheel}")
    if "docs/RELEASES.md" not in readme:
        problems.append("README does not point at docs/RELEASES.md")
    changelog = CHANGELOG.read_text(encoding="utf-8")
    for heading in ("## [Unreleased]", f"## [{version}]"):
        if heading not in changelog:
            problems.append(f"CHANGELOG has no {heading!r} section")
    releases = RELEASES.read_text(encoding="utf-8")
    for value in (contract.API_VERSION, contract.DOCUMENT_SCHEMA, state_schema()):
        if value not in releases:
            problems.append(f"docs/RELEASES.md does not state {value}")
    for wheel_path in sorted(DIST.glob("*.whl")) if DIST.is_dir() else []:
        if version not in wheel_path.name:
            problems.append(f"{wheel_path.name} is not the current version {version}")
    if problems:
        raise ReleaseError("; ".join(problems))
    return {"status": "ok", "tool": contract.TOOL, "version": version,
            "api_version": contract.API_VERSION,
            "document_schema": contract.DOCUMENT_SCHEMA,
            "state_schema": state_schema()}


def manifest(dist=None, output=None) -> dict:
    """Write sha256, size and versions for every built wheel and sdist."""
    directory = Path(dist) if dist else DIST
    target = Path(output) if output else directory / "release.json"
    artifacts = []
    if directory.is_dir():
        for path in sorted(directory.iterdir()):
            if (not path.is_file() or path.resolve() == target.resolve()
                    or not path.name.endswith(ARTIFACT_SUFFIXES)):
                continue
            artifacts.append({"name": path.name, "bytes": path.stat().st_size,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    if not artifacts:
        raise ReleaseError(f"no wheel or sdist under {directory.as_posix()}")
    version = project_version()
    contract = _contract()
    for artifact in artifacts:
        if version not in artifact["name"]:
            raise ReleaseError(f"{artifact['name']} is not version {version}")
    document = {"format": "tetris-vision-release", "tool": contract.TOOL,
                "version": version, "api_version": contract.API_VERSION,
                "document_schema": contract.DOCUMENT_SCHEMA,
                "state_schema": state_schema(),
                "python_requires": tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
                ["project"]["requires-python"],
                "artifacts": artifacts}
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(target)
    return document


def bump(new_version: str, day: str | None = None) -> dict:
    """Move the version in the metadata, the code, the README and the changelog."""
    old = project_version()
    if not VERSION_PATTERN.match(new_version):
        raise ReleaseError(f"{new_version!r} is not a MAJOR.MINOR.PATCH version")
    if tuple(map(int, new_version.split("."))) <= tuple(map(int, old.split("."))):
        raise ReleaseError(f"{new_version} must be greater than the current {old}")
    changed = []

    def replace(path: Path, before: str, after: str) -> None:
        text = path.read_text(encoding="utf-8")
        if before not in text:
            raise ReleaseError(f"{path.relative_to(ROOT).as_posix()} does not contain {before!r}")
        path.write_text(text.replace(before, after, 1), encoding="utf-8")
        changed.append(path.relative_to(ROOT).as_posix())

    replace(PYPROJECT, f'version = "{old}"', f'version = "{new_version}"')
    replace(PACKAGE_INIT, f'__version__ = "{old}"', f'__version__ = "{new_version}"')
    readme = README.read_text(encoding="utf-8")
    if old not in readme:
        raise ReleaseError("README does not name the current version")
    README.write_text(readme.replace(old, new_version), encoding="utf-8")
    changed.append(README.relative_to(ROOT).as_posix())
    changelog = CHANGELOG.read_text(encoding="utf-8")
    stamp = day or date.today().isoformat()
    heading = "## [Unreleased]"
    if heading not in changelog:
        raise ReleaseError("CHANGELOG has no [Unreleased] section to release")
    CHANGELOG.write_text(changelog.replace(heading, f"{heading}\n\n## [{new_version}] - {stamp}", 1),
                         encoding="utf-8")
    changed.append(CHANGELOG.relative_to(ROOT).as_posix())
    for path in PINNED:
        text = path.read_text(encoding="utf-8")
        if f'"{old}"' in text:
            path.write_text(text.replace(f'"{old}"', f'"{new_version}"'), encoding="utf-8")
            changed.append(path.relative_to(ROOT).as_posix())
    return {"status": "bumped", "from": old, "to": new_version, "files": changed,
            "note": "write the changelog entry, then build and verify the wheel "
                    "(docs/RELEASES.md); historical pages keep the version they recorded"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="release", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="versions, changelog, docs and dist agree")
    build = commands.add_parser("manifest", help="sha256 and size for each built artifact")
    build.add_argument("--dist", type=Path, default=None)
    build.add_argument("--output", type=Path, default=None)
    move = commands.add_parser("bump", help="raise the version in every file that carries it")
    move.add_argument("version")
    move.add_argument("--date", default=None, help="release date, YYYY-MM-DD (default: today)")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            print(json.dumps(check(), indent=2))
        elif args.command == "manifest":
            print(json.dumps(manifest(args.dist, args.output), indent=2))
        else:
            print(json.dumps(bump(args.version, args.date), indent=2))
    except ReleaseError as error:
        print(f"release: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
