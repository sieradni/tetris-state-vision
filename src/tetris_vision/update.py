"""Find and apply a newer release from the wheel feed.

The feed is the project's update channel: a folder, a `file://` URL or an `http(s)://`
URL that holds `feed.json` and the wheels that document lists. `scripts/release.py feed`
writes one, and a GitHub release is one too: its attached files are served by name at
`https://github.com/<owner>/<repo>/releases/latest/download/<file>`, which is a feed base
this module reads and installs from. So an install that can reach the feed updates
itself without a hand copy of any file:

    tetris-vision update --feed C:/path/to/feed --check   # what is offered?
    tetris-vision update --feed C:/path/to/feed           # install it
    tetris-vision update --feed https://host/feed --save  # remember that feed

Applying a release runs the environment's own installer (`uv` when it is on the path,
otherwise `pip` from the running interpreter) against the feed, then starts a fresh
interpreter to report the version that is installed now. The user's images, the
documents they wrote and this configuration are not touched: only the package files
inside the environment change.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

from . import __version__

PROJECT = "tetris-state-vision"
WHEEL_PROJECT = "tetris_state_vision"
FEED_FORMAT = "tetris-vision-feed"
WHEEL_NAME = re.compile(rf"^{WHEEL_PROJECT}-(\d+\.\d+\.\d+)-")
VERSION = re.compile(r"^\d+\.\d+\.\d+$")
CONFIG_ENVIRONMENT = "TETRIS_VISION_CONFIG"
FEED_ENVIRONMENT = "TETRIS_VISION_FEED"
# A helper waits for this process to exit, so it retries for about this long.
SETTLE_SECONDS = 120.0
RETRY_SECONDS = 1.0
# Windows refuses to replace a launcher that is running; that is the only failure to wait on.
LOCKED_MARKS = ("Access is denied", "os error 5", "WinError 32",
                "being used by another process", "user-mapped section")


class UpdateError(ValueError):
    """The feed, the configuration or the install step is unusable; nothing was applied."""


def config_path() -> Path:
    """The per-user configuration file: where a saved feed lives between releases."""
    override = os.environ.get(CONFIG_ENVIRONMENT)
    if override:
        return Path(override)
    if os.name == "nt":
        root = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "tetris-vision" / "config.json"


def load_config(path: Path | None = None) -> dict:
    """Read the configuration; an absent file is an empty configuration, not an error."""
    target = Path(path) if path else config_path()
    if not target.is_file():
        return {}
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise UpdateError(f"the configuration at {target.as_posix()} is unreadable: {error}") from error
    if not isinstance(document, dict):
        raise UpdateError(f"the configuration at {target.as_posix()} is not a JSON object")
    return document


def save_feed(source: str, path: Path | None = None) -> Path:
    """Remember a feed without disturbing any other key the file already holds."""
    target = Path(path) if path else config_path()
    document = load_config(target)
    document["feed"] = str(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return target


def feed_of(source: str | os.PathLike | None, path: Path | None = None) -> str:
    """The feed to use: the argument, then the environment, then the saved configuration."""
    if source:
        return str(source)
    from_environment = os.environ.get(FEED_ENVIRONMENT)
    if from_environment:
        return from_environment
    saved = load_config(path).get("feed")
    if not saved:
        raise UpdateError("no feed was given: pass --feed, set TETRIS_VISION_FEED, "
                          "or save one with `tetris-vision update --feed <source> --save`")
    return str(saved)


def _is_url(source: str) -> bool:
    return str(source).startswith(("http://", "https://", "file://"))


def find_links(source: str) -> str:
    """The value an installer's `--find-links` takes: the feed itself, as given."""
    text = str(source)
    return text.rstrip("/") if _is_url(text) else Path(text).expanduser().as_posix()


def read_feed(source: str) -> dict:
    """Load `feed.json` from a folder or a URL; the same document either way."""
    location = find_links(source)
    try:
        if location.startswith(("http://", "https://", "file://")):
            with urllib.request.urlopen(f"{location}/feed.json", timeout=30) as response:
                text = response.read().decode("utf-8")
        else:
            text = (Path(location) / "feed.json").read_text(encoding="utf-8")
    except (OSError, ValueError) as error:
        raise UpdateError(f"the feed at {location} has no readable feed.json: {error}") from error
    try:
        document = json.loads(text)
    except ValueError as error:
        raise UpdateError(f"the feed at {location} is not JSON: {error}") from error
    if not isinstance(document, dict) or document.get("format") != FEED_FORMAT:
        raise UpdateError(f"the feed at {location} is not a {FEED_FORMAT} document")
    return document


def releases(document: dict) -> list:
    """Every wheel the feed lists, with the version its name carries."""
    found = []
    for entry in document.get("packages") or []:
        name = str(entry.get("name", ""))
        match = WHEEL_NAME.match(name)
        if match is None:
            continue
        found.append({"name": name, "version": match.group(1),
                      "bytes": entry.get("bytes"), "sha256": entry.get("sha256")})
    return found


def _tuple(version: str) -> tuple:
    return tuple(int(part) for part in version.split("."))


def check(source: str, current: str | None = None) -> dict:
    """Compare what the feed offers with the version that is running."""
    running = current or __version__
    available = releases(read_feed(source))
    if not available:
        raise UpdateError(f"the feed at {find_links(source)} lists no wheel for {PROJECT}")
    newest = max(available, key=lambda item: _tuple(item["version"]))
    newer = _tuple(newest["version"]) > _tuple(running)
    return {"feed": find_links(source), "current": running, "available": newest["version"],
            "wheel": {"name": newest["name"], "bytes": newest["bytes"],
                      "sha256": newest["sha256"]},
            "newer": newer,
            "status": "update-available" if newer else "up-to-date"}


def _extras(python: str) -> str:
    """Keep the optional dependency the install already has, and add none it lacks."""
    script = "import importlib.util; print(1 if importlib.util.find_spec('torch') else 0)"
    done = subprocess.run([python, "-c", script], capture_output=True, text=True)
    return "[train]" if done.returncode == 0 and done.stdout.strip() == "1" else ""


def wheel_url(source: str, wheel: str) -> str | None:
    """The URL of one named wheel in an http(s) feed, or None for a folder feed.

    A static host can be read with `--find-links`, because it lists its folder. A
    release page cannot: it serves files by name and has no directory listing. Naming
    the file works on both, so an http(s) feed installs the wheel's own URL.
    """
    location = find_links(source)
    if not location.startswith(("http://", "https://")):
        return None
    return f"{location}/{wheel}"


def installer_command(source: str, python: str, wheel: str | None = None) -> list:
    """The real install command: the environment's installer, pointed at the feed.

    A folder or `file://` feed is read with `--find-links`. An `http(s)` feed names the
    newest wheel's URL instead, which is what a GitHub release serves. The `[train]`
    extra is asked for only where a requirement name can carry it; installing a wheel
    by URL leaves the optional dependency the environment already has in place.
    """
    links = find_links(source)
    direct = wheel_url(source, wheel) if wheel else None
    requirement = direct or f"{PROJECT}{_extras(python)}"
    uv = shutil_which("uv")
    command = ([uv, "pip", "install", "--python", python] if uv
               else [python, "-m", "pip", "install"])
    if not direct:
        command += ["--find-links", links]
    return command + ["--upgrade", requirement]


def shutil_which(name: str) -> str | None:
    """`shutil.which`, spelled out so this module imports only what it uses."""
    from shutil import which
    return which(name)


def installed_version(python: str) -> str:
    """Ask a fresh interpreter what the environment now holds, not this process."""
    done = subprocess.run([python, "-c", "import tetris_vision; print(tetris_vision.__version__)"],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise UpdateError(f"the installed package did not import after the update: "
                          f"{done.stderr.strip()[-600:]}")
    return done.stdout.strip()


def runs_as_console_script() -> bool:
    """True when this process *is* the environment's launcher, which it cannot replace."""
    return Path(sys.argv[0]).name.lower().startswith("tetris-vision")


def last_update(path: Path | None = None) -> dict | None:
    """The completion record a deferred update wrote, if there is one."""
    target = (Path(path) if path else config_path().parent / "last-update.json")
    if not target.is_file():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _install(source: str, expect: str, interpreter: str, wheel: str | None = None) -> dict:
    """Run the installer until it succeeds or the settle window closes."""
    command = installer_command(source, interpreter, wheel)
    deadline = time.monotonic() + SETTLE_SECONDS
    while True:
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode == 0:
            break
        detail = (done.stderr or done.stdout).strip()
        # Only the running-launcher lock is worth waiting for; anything else is the answer.
        locked = any(mark in detail for mark in LOCKED_MARKS)
        if not locked or time.monotonic() >= deadline:
            raise UpdateError(f"the installer exited {done.returncode}: {detail[-900:]}")
        time.sleep(RETRY_SECONDS)
    after = installed_version(interpreter)
    if after != expect:
        raise UpdateError(f"the installer reported success but the environment holds {after}, "
                          f"not {expect}")
    return {"command": command, "installer_exit": 0, "installed": after}


def apply(source: str, current: str | None = None, *, python: str | None = None,
          defer: bool | None = None, report: Path | None = None) -> dict:
    """Install the feed's newest wheel into this environment and report the result.

    On Windows a running program cannot replace its own launcher, so when this process
    is the launcher itself the install is handed to a detached helper that starts the
    moment this process exits. The command returns `scheduled` with the record's path, and
    the next command reports the new version. Every other case installs in place.
    """
    interpreter = python or sys.executable
    found = check(source, current)
    result = {**found, "python": interpreter}
    if not found["newer"]:
        result.update({"status": "up-to-date", "applied": False})
        return result
    if defer is None:
        defer = os.name == "nt" and runs_as_console_script()
    if defer:
        record = Path(report) if report else config_path().parent / "last-update.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        helper = [interpreter, "-m", "tetris_vision.update", "apply",
                  "--feed", find_links(source), "--expect", found["available"],
                  "--wheel", found["wheel"]["name"], "--report", record.as_posix()]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        subprocess.Popen(helper, close_fds=True, creationflags=flags,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        result.update({"status": "scheduled", "applied": False, "helper": helper,
                       "report": record.as_posix(),
                       "note": "Windows keeps a running launcher locked, so a detached helper "
                               "installs the wheel as soon as this command exits; the next "
                               "command reports the new version"})
        return result
    result.update({"status": "updated", "applied": True,
                   **_install(source, found["available"], interpreter,
                              found["wheel"]["name"])})
    return result


def main(argv=None) -> int:
    """The helper's own entry point: `python -m tetris_vision.update apply ...`."""
    parser = argparse.ArgumentParser(prog="tetris_vision.update", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    helper = commands.add_parser("apply", help="install the feed's newest wheel and write a record")
    helper.add_argument("--feed", required=True)
    helper.add_argument("--expect", required=True)
    helper.add_argument("--wheel", default=None,
                        help="the wheel's file name; read from the feed when absent")
    helper.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.wheel is None:
        args.wheel = check(args.feed, "0.0.0")["wheel"]["name"]
    record = {"feed": find_links(args.feed), "expect": args.expect, "wheel": args.wheel,
              "python": sys.executable, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        record.update(_install(args.feed, args.expect, sys.executable, args.wheel))
        record.update({"status": "updated", "applied": True})
        print(json.dumps(record))
        code = 0
    except UpdateError as error:
        record.update({"status": "failed", "applied": False, "detail": str(error)})
        print(json.dumps(record), file=sys.stderr)
        code = 1
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
