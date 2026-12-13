"""Prove the update channel over https, on a real TLS server, with a changed release.

The folder proof (`verify_update.py`) shows that an install reads a feed. This one
shows the channel a public release uses: a **real TLS server**, a feed addressed by
URL, and a successor wheel whose *behaviour* changes, not only its version string.

What runs, in the order a user lives it:

1. serve `https://127.0.0.1:<port>/releases/...` from a folder, with a leaf certificate
   signed by a test CA that the test processes trust through `SSL_CERT_FILE` (the
   standard library's TLS and `uv` both honour it; nothing disables verification);
2. publish the baseline wheel to `releases/download/v<baseline>/` and install it by its
   URL - the command a user copies from a release page;
3. save `.../releases/latest/download` as the feed, then use the tool;
4. `about` exits `9` on the baseline: the behaviour does not exist yet;
5. publish the successor wheel to `releases/latest/download`;
6. `update --check` finds it over https, `update` applies it;
7. the install reports the new version and `about` now exits `0` with that version,
   reads still work, and the configuration and the user's files are byte-identical.

    .venv/Scripts/python.exe scripts/verify_update_url.py \\
        --baseline dist/tetris_state_vision-0.5.3-py3-none-any.whl \\
        --successor C:/tmp/next-dist/tetris_state_vision-0.5.4-py3-none-any.whl \\
        --cert C:/tmp/tls/cert.pem --key C:/tmp/tls/key.pem --ca C:/tmp/tls/bundle.pem \\
        --venv C:/tmp/ctx-url-env --user C:/tmp/ctx-url-user --report docs/update-url-proof-r1.json

Run it through `scripts/run_bounded.py` with a receipt when it may exceed 30 s.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release  # noqa: E402  (the project's own publish step, not a copy of it)

DOCUMENT_SCHEMA = "1.4"
DECISION = "needs_review"
SEED = 20261202


def run(arguments, *, cwd, env, timeout=1800):
    started = time.perf_counter()
    done = subprocess.run([str(item) for item in arguments], cwd=cwd, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout,
                          env=env)
    return {"command": [str(item) for item in arguments], "exit": done.returncode,
            "stdout": done.stdout.strip(), "stderr": done.stderr.strip(),
            "seconds": round(time.perf_counter() - started, 3)}


def check(condition, message):
    if not condition:
        raise SystemExit(f"https update proof failed: {message}")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def python_of(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def script_of(venv: Path, name: str) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin") / (
        name + (".exe" if os.name == "nt" else ""))


def wheel_version(path: Path) -> str:
    return path.name.split("-")[1]


class Site:
    """A folder served over TLS on a loopback port, for the length of the run."""

    def __init__(self, folder: Path, cert: Path, key: Path):
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
        handler.log_message = lambda *args, **kwargs: None  # the server log is not evidence
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def trust(ca: Path, port: int, base: Path) -> dict:
    """The process environment the test processes get: the CA bundle, and nothing off.

    `SSL_CERT_FILE` is the standard library's documented trust override and `uv` reads
    it too, so both the feed fetch and the wheel download verify the real certificate.
    """
    env = dict(os.environ)
    env["SSL_CERT_FILE"] = str(ca)
    env.pop("SSL_CERT_DIR", None)
    env["TETRIS_VISION_CONFIG"] = str(base / "config.json")
    return env


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True, help="the wheel to install")
    parser.add_argument("--successor", type=Path, required=True, help="the newer wheel to publish")
    parser.add_argument("--cert", type=Path, required=True, help="the server's leaf certificate")
    parser.add_argument("--key", type=Path, required=True, help="the leaf certificate's key")
    parser.add_argument("--ca", type=Path, required=True,
                        help="the trust bundle the test processes use as SSL_CERT_FILE")
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--user", type=Path, required=True, help="the user's working folder")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    for path, name in ((args.baseline, "baseline"), (args.successor, "successor"),
                       (args.cert, "certificate"), (args.key, "key"), (args.ca, "CA bundle")):
        check(path.is_file(), f"the {name} file is missing: {path}")
    baseline, successor = wheel_version(args.baseline), wheel_version(args.successor)
    check(baseline != successor, "the two wheels carry the same version")
    user = args.user.resolve()
    if user.exists():
        raise SystemExit(f"https update proof failed: --user must be a new folder, {user} is preserved")
    user.mkdir(parents=True)
    site, dist = user / "site", user / "dist"
    tagged = site / "releases" / "download" / f"v{baseline}"
    latest = site / "releases" / "latest" / "download"
    tagged.mkdir(parents=True)
    config = user / "config.json"
    data = user / "data"
    done = []

    with Site(site, args.cert, args.key) as server:
        base = f"https://127.0.0.1:{server.port}"
        env = trust(args.ca, server.port, user)
        feed_url = f"{base}/releases/latest/download"
        install_url = f"{base}/releases/download/v{baseline}/{args.baseline.name}"

        # 1. Publish the baseline as its tagged release, and as `latest`.
        dist.mkdir()
        shutil.copy2(args.baseline, dist / args.baseline.name)
        first = release.feed(dist=dist, output=tagged)
        check(first["version"] == baseline, f"the feed says {first['version']}, not {baseline}")
        shutil.copytree(tagged, latest, dirs_exist_ok=True)
        check((latest / "feed.json").is_file(), "the served feed has no feed.json")

        # 2. The documented install, by the wheel's own https URL, into a new environment.
        done.append({"step": len(done) + 1, **run(["uv", "venv", args.venv], cwd=user, env=env)})
        requirement = f"tetris-state-vision[train] @ {install_url}"
        install = run(["uv", "pip", "install", "--python", python_of(args.venv), requirement],
                      cwd=user, env=env)
        done.append({"step": len(done) + 1, **install})
        check(install["exit"] == 0, f"the install from the release URL failed: {install['stderr'][-900:]}")
        cli = script_of(args.venv, "tetris-vision")
        check(cli.is_file(), f"the install wrote no console script at {cli}")

        # 3. Save the https feed in the tool's configuration and use the installed tool.
        saved = run([cli, "update", "--feed", feed_url, "--save", "--config", config, "--check"],
                    cwd=user, env=env)
        done.append({"step": len(done) + 1, **saved})
        check(saved["exit"] == 0, f"the installed update command failed: {saved['stderr'][-900:]}")
        saved_document = json.loads(saved["stdout"])
        check(saved_document["feed"] == feed_url, saved_document["feed"])
        check(saved_document["available"] == baseline, saved_document["available"])
        version_before = run([cli, "version"], cwd=user, env=env)
        done.append({"step": len(done) + 1, **version_before})
        check(json.loads(version_before["stdout"])["tool_version"] == baseline,
              version_before["stdout"][-400:])
        generated = run([cli, "generate", "--count", 3, "--seed", SEED, "--output", data],
                        cwd=user, env=env)
        done.append({"step": len(done) + 1, **generated})
        check(generated["exit"] == 0, f"generate failed: {generated['stderr'][-600:]}")
        renders = sorted(data.glob("state-*-dense-diverse-clean/image.png"))
        check(len(renders) == 1, f"generate wrote {len(renders)} dense renders under {data}")
        image = renders[0]
        read_path = data / "read-before.json"
        read_before = run([cli, "read", image, "--checkpoint", "example", "--out", read_path],
                          cwd=user, env=env)
        done.append({"step": len(done) + 1, **read_before})
        check(read_before["exit"] == 0, f"the read failed: {read_before['stderr'][-900:]}")
        document_before = json.loads(read_path.read_text(encoding="utf-8"))
        check(document_before["tool_version"] == baseline, document_before["tool_version"])
        check(document_before["decision"] == DECISION, document_before["decision"])
        drawing = data / "read-before.png"
        drawn = run([cli, "draw", "--input", read_path, "--out", drawing], cwd=user, env=env)
        done.append({"step": len(done) + 1, **drawn})
        check(drawn["exit"] == 0, f"draw failed: {drawn['stderr'][-600:]}")
        kept = {path.relative_to(user).as_posix(): digest(path)
                for path in (config, read_path, drawing, image)}
        # The behaviour the successor adds does not exist yet: the baseline refuses it.
        before_about = run([cli, "about"], cwd=user, env=env)
        done.append({"step": len(done) + 1, **before_about})
        check(before_about["exit"] == 9, f"the baseline answered `about` with {before_about['exit']}")
        check("usage-invalid" in before_about["stderr"], before_about["stderr"][-300:])

        # 4. A newer release, whose code changes, reaches the same https address.
        shutil.copy2(args.successor, dist / args.successor.name)
        second = release.feed(dist=dist, output=latest)
        check(second["version"] == baseline,
              "the feed's own version field names the checkout's release")
        listed = {entry["name"] for entry in second["packages"]}
        check({args.baseline.name, args.successor.name} <= listed, sorted(listed))
        untouched = run([cli, "version"], cwd=user, env=env)
        done.append({"step": len(done) + 1, **untouched})
        check(json.loads(untouched["stdout"])["tool_version"] == baseline,
              "publishing changed the installed copy by itself")
        offer_run = run([cli, "update", "--check", "--config", config], cwd=user, env=env)
        done.append({"step": len(done) + 1, **offer_run})
        check(offer_run["exit"] == 0, offer_run["stderr"][-900:])
        offer = json.loads(offer_run["stdout"])
        check(offer["available"] == successor, f"the check found {offer['available']}")
        check(offer["status"] == "update-available", offer["status"])
        check(offer["wheel"]["sha256"] == digest(args.successor),
              "the offered digest is not the successor wheel's")

        # 5. Apply it. On Windows the launcher hands the install to a helper.
        applied = run([cli, "update", "--config", config], cwd=user, env=env)
        done.append({"step": len(done) + 1, **applied})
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
                    break
                time.sleep(1.0)
            check(completion is not None, f"the update helper wrote no record at {record}")
            check(completion["status"] == "updated",
                  f"the helper reported {completion['status']}: {completion.get('detail')}")
            check(completion["installed"] == successor, completion["installed"])
        else:
            check(applied_document["installed"] == successor, applied_document["installed"])

        # 6. The new behaviour and the new version, with the settings and files intact.
        version_after = run([cli, "version"], cwd=user, env=env)
        done.append({"step": len(done) + 1, **version_after})
        reported = json.loads(version_after["stdout"])
        check(reported["tool_version"] == successor, reported["tool_version"])
        check(reported["document_schema"] == DOCUMENT_SCHEMA, reported["document_schema"])
        after_about = run([cli, "about"], cwd=user, env=env)
        done.append({"step": len(done) + 1, **after_about})
        check(after_about["exit"] == 0, f"the updated install refused `about`: "
                                        f"{after_about['stderr'][-600:]}")
        about = json.loads(after_about["stdout"])
        check(about["version"] == successor, about)
        check(about["feed"] == feed_url, about)
        read_path_after = data / "read-after.json"
        read_after = run([cli, "read", image, "--checkpoint", "example", "--out", read_path_after],
                         cwd=user, env=env)
        done.append({"step": len(done) + 1, **read_after})
        check(read_after["exit"] == 0, f"the post-update read failed: {read_after['stderr'][-900:]}")
        document_after = json.loads(read_path_after.read_text(encoding="utf-8"))
        check(document_after["tool_version"] == successor, document_after["tool_version"])
        check(document_after["decision"] == DECISION, document_after["decision"])
        check(document_after["review"]["status"] == document_before["review"]["status"],
              "the review status changed across the update")
        quiet = run([cli, "update", "--check", "--config", config], cwd=user, env=env)
        done.append({"step": len(done) + 1, **quiet})
        check(json.loads(quiet["stdout"])["status"] == "up-to-date",
              "the updated copy still reports an update available")
        kept_after = {path.relative_to(user).as_posix(): digest(path)
                      for path in (config, read_path, drawing, image)}
        check(kept_after == kept,
              "the update changed the user's configuration, image or earlier document")

        report = {
            "check": "update-cycle-https",
            "url": feed_url, "install_url": install_url, "server": f"127.0.0.1:{server.port}",
            "tls": {"leaf": args.cert.name, "ca_bundle": args.ca.name,
                    "trust_environment": "SSL_CERT_FILE",
                    "verification": "enabled; the server certificate is verified against the CA",
                    "ca_sha256": digest(args.ca)},
            "baseline": baseline, "successor": successor,
            "wheels": {version: {"name": path.name, "bytes": path.stat().st_size,
                                 "sha256": digest(path)}
                       for version, path in ((baseline, args.baseline),
                                             (successor, args.successor))},
            "behaviour": {"before": "`about` exits 9 (usage-invalid)",
                          "after": "`about` exits 0 and prints the installed version and feed",
                          "evidence": {"before": before_about, "after": after_about}},
            "install_command": install["command"],
            "update_command": applied_document.get("command") or (completion or {}).get("command"),
            "update_apply": {"mode": applied_document["status"],
                             "helper": applied_document.get("helper"),
                             "completion": completion},
            "discovered": {"before_publish": saved_document["available"],
                           "after_publish": offer["available"], "status": offer["status"],
                           "wheel": offer["wheel"]},
            "versions": {"installed": baseline, "after_update": reported["tool_version"],
                         "document_before": document_before["tool_version"],
                         "document_after": document_after["tool_version"],
                         "document_schema": reported["document_schema"]},
            "kept_bytes": kept, "kept_unchanged": True,
            "steps": done, "status": "passed"}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"install": baseline, "updated": successor, "url": feed_url,
                      "behaviour": "about: 9 -> 0", "applied": applied_document["status"],
                      "version_after": reported["tool_version"], "kept_unchanged": True,
                      "status": "passed", "report": args.report.as_posix()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
