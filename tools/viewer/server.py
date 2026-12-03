"""The review console's local server: stdlib `http.server` on 127.0.0.1, one read at a time.

Run it from a checkout with no install beyond the project's own:

    .venv/Scripts/python.exe tools/viewer/server.py --checkpoint example

Every read is executed through `scripts/run_bounded.py`; the console stores the
document the tool wrote, serves those exact bytes, and never rewrites them. The page
is a few static files served from `tools/viewer/static`.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import subprocess
import sys
import time
import traceback
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import console
import review_record

SESSION_ID = re.compile(r"^[0-9a-f]{16}$")
DEMO_SEED = 20261203
DEMO_MEMORY_MIB = 1024
DEMO_WALL_SECONDS = 300


class Handler(BaseHTTPRequestHandler):
    server_version = "tetris-state-vision-review-console"
    settings = {"state_dir": None, "checkpoint": "example", "python": sys.executable,
                "pythonpath": None}

    def log_message(self, format, *args):
        sys.stderr.write("viewer: " + (format % args) + "\n")

    # ---- plumbing ---------------------------------------------------------

    def _send(self, code, body: bytes, content_type="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code, value, extra=None):
        self._send(code, json.dumps(value, indent=2, allow_nan=False).encode("utf-8"),
                   "application/json", extra)

    def _error(self, code, detail):
        self._json(code, {"error": True, "detail": str(detail)})

    def _body(self, limit=1024 * 1024):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("a request body is required")
        if length > limit:
            raise ValueError(f"request body exceeds {limit} bytes")
        return self.rfile.read(length)

    def _body_json(self):
        try:
            value = json.loads(self._body().decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as error:
            raise ValueError(f"body is not JSON: {error}") from error
        if not isinstance(value, dict):
            raise ValueError("body must be a JSON object")
        return value

    # ---- routes -----------------------------------------------------------

    def do_GET(self):
        try:
            self._get()
        except KeyError as error:
            self._error(404, error.args[0] if error.args else "not found")
        except Exception as error:
            traceback.print_exc()
            self._error(500, f"{type(error).__name__}: {error}")

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        try:
            self._post()
        except ValueError as error:
            self._error(400, error)
        except Exception as error:
            traceback.print_exc()
            self._error(500, f"{type(error).__name__}: {error}")

    def do_PUT(self):
        try:
            self._put()
        except review_record.ReviewRecordInvalid as error:
            # Before ValueError: ReviewRecordInvalid is a ValueError, and the
            # per-defect list is what the page shows.
            self._json(409, {"error": True, "detail": "the review record is invalid",
                             "errors": error.errors})
        except ValueError as error:
            self._error(400, error)
        except Exception as error:
            traceback.print_exc()
            self._error(500, f"{type(error).__name__}: {error}")

    def _get(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._static("index.html")
        if path.startswith("/static/"):
            return self._static(path[len("/static/"):])
        if path == "/api/health":
            return self._json(200, console.health(self.settings["state_dir"],
                                                 self.settings["checkpoint"]))
        if path == "/api/outcomes":
            try:
                return self._json(200, {"states": console.read_outcomes()})
            except Exception as error:
                return self._error(503, f"the read's registry is unavailable: {error}")
        match = re.fullmatch(r"/api/session/([^/]+)(?:/(read\.json|review\.json|export/[a-z]+\.json))?",
                             path)
        if match:
            session_id = match.group(1)
            if not SESSION_ID.fullmatch(session_id):
                return self._error(400, "session id must be 16 lowercase hex characters")
            return self._session(session_id, match.group(2))
        self._error(404, f"no route for {path}")

    def _session(self, session_id, tail):
        state_dir = self.settings["state_dir"]
        if tail is None:
            reg = self._registry()
            return self._json(200, console.session_payload(state_dir, session_id, reg))
        directory = console.session_dir(state_dir, session_id)
        meta = console._session_meta(directory)
        if meta is None:
            return self._error(404, "session not found")
        run = console._current_run(meta)
        if tail.startswith("export/"):
            name = tail.split("/", 1)[1]
            if name == "read.json":
                if meta.get("status") != "ok" or not run:
                    return self._error(404, "this session has no stored read document")
                body = (directory / run["read"]).read_bytes()
                return self._send(200, body, "application/json", {
                    "Content-Disposition":
                        f'attachment; filename="read-{session_id}.json"',
                    "X-Read-SHA256": run.get("sha256") or ""})
            if name == "review.json":
                path = directory / "review.json"
                if not path.is_file():
                    return self._error(404, "no review record has been written for this session")
                return self._send(200, path.read_bytes(), "application/json", {
                    "Content-Disposition":
                        f'attachment; filename="review-{session_id}.json"',
                    "X-Review-SHA256": console.file_digest(path)})
            return self._error(404, "export names read.json or review.json")
        if tail == "read.json":
            if meta.get("status") != "ok" or not run:
                return self._error(404, "this session has no stored read document")
            body = (directory / run["read"]).read_bytes()
            return self._send(200, body, "application/json",
                              {"X-Read-SHA256": run.get("sha256") or ""})
        if tail == "review.json":
            path = directory / "review.json"
            if not path.is_file():
                return self._error(404, "no review record has been written for this session")
            return self._send(200, path.read_bytes(), "application/json",
                              {"X-Review-SHA256": console.file_digest(path)})
        self._error(404, "no such session document")

    def _static(self, name):
        candidate = (console.STATIC / name).resolve()
        if console.STATIC.resolve() not in candidate.parents or not candidate.is_file():
            return self._error(404, "no such static file")
        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in {"application/javascript",
                                                               "application/json"}:
            content_type += "; charset=utf-8"
        self._send(200, candidate.read_bytes(), content_type)

    def _registry(self):
        try:
            return console.registry()
        except Exception as error:
            raise ValueError(f"the read's registry is unavailable on this installation: {error}")

    def _post(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/upload":
            return self._upload()
        if path == "/api/demo":
            return self._demo()
        if path == "/api/read":
            return self._read()
        self._error(404, f"no route for {path}")

    def _upload(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._error(400, "an upload needs a body")
        if length > console.UPLOAD_CEILING:
            return self._error(400, f"the image exceeds the {console.UPLOAD_CEILING} byte upload cap")
        name = urllib.parse.unquote(self.headers.get("X-Filename") or "image.png")
        suffix = Path(name).suffix.lower()
        if suffix not in console.IMAGE_EXTENSIONS:
            return self._error(400, f"only {', '.join(console.IMAGE_EXTENSIONS)} are images")
        data = self._body(limit=console.UPLOAD_CEILING)
        if not data:
            return self._error(400, "the uploaded file is empty")
        sha256 = console.digest(data)
        directory = Path(self.settings["state_dir"]) / "uploads"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{sha256}{suffix}"
        if not target.is_file() or console.file_digest(target) != sha256:
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(data)
            temporary.replace(target)
        return self._json(200, {"input": target.as_posix(), "sha256": sha256,
                                "bytes": len(data), "name": Path(name).name})

    def _demo(self):
        body = self._body_json()
        seed = body.get("seed", DEMO_SEED)
        if type(seed) is not int or not -10**9 <= seed <= 10**9:
            raise ValueError("seed must be an integer")
        directory = Path(self.settings["state_dir"]) / "demos" / f"demo-{seed}"
        images = sorted(directory.glob("*/image.png"))
        receipt = None
        log = None
        if not images:
            # The generator's output directory must not exist when it is asked to
            # write, so the receipt and the log live beside it, not inside it.
            receipt = (Path(self.settings["state_dir"]) / "demos" / "receipts"
                       / f"generate-{uuid.uuid4().hex}.json")
            receipt.parent.mkdir(parents=True, exist_ok=True)
            log = (Path(self.settings["state_dir"]) / "demos" / "logs"
                   / f"generate-{uuid.uuid4().hex}.log")
            log.parent.mkdir(parents=True, exist_ok=True)
            argv = [str(self.settings["python"]), "-X", "utf8", str(console.ENGINE),
                    "--memory-mib", str(DEMO_MEMORY_MIB), "--wall-seconds",
                    str(DEMO_WALL_SECONDS), "--work-items", "1", "--receipt", str(receipt),
                    "--", str(self.settings["python"]), "-X", "utf8", "-m", "tetris_vision",
                    "generate", "--count", "1", "--seed", str(seed), "--output", str(directory)]
            environment = _environment(self.settings["pythonpath"])
            completed = subprocess.run(argv, cwd=str(console.ROOT), env=environment,
                                       capture_output=True, text=True, encoding="utf-8",
                                       errors="replace", timeout=DEMO_WALL_SECONDS + 120)
            log.write_text("argv: " + json.dumps(argv) + f"\nexit: {completed.returncode}\n"
                             f"--- stdout ---\n{completed.stdout}\n--- stderr ---\n{completed.stderr}",
                             encoding="utf-8")
            if completed.returncode != 0:
                return self._error(502, f"generation failed (exit {completed.returncode}): "
                                        f"{completed.stderr.strip()[-400:]}")
            images = sorted(directory.glob("*/image.png"))
        if not images:
            return self._error(502, "generation wrote no image.png")
        return self._json(200, {"input": images[0].as_posix(), "seed": seed,
                                "images": [path.as_posix() for path in images],
                                "receipt": receipt.as_posix() if receipt else None,
                                "log": log.as_posix() if log else None})

    def _read(self):
        body = self._body_json()
        inputs = body.get("inputs")
        if isinstance(inputs, str):
            inputs = [inputs]
        if not isinstance(inputs, list) or not inputs:
            raise ValueError("inputs must be a list of paths")
        checkpoint = body.get("checkpoint") or self.settings["checkpoint"]
        threads = body.get("threads", 1)
        solver_hold = body.get("solver_hold") or None
        extra = body.get("extra") or ""
        reg = self._registry()
        try:
            plan_value = console.plan(inputs, state_dir=self.settings["state_dir"],
                                      checkpoint=checkpoint, threads=threads,
                                      solver_hold=solver_hold, extra=extra)
        except ValueError as error:
            return self._error(400, str(error))
        result = console.read(plan_value, state_dir=self.settings["state_dir"],
                              python=self.settings["python"],
                              pythonpath=self.settings["pythonpath"])
        return self._json(200, console.payload(plan_value, result, reg,
                                               state_dir=self.settings["state_dir"]))

    def _put(self):
        path = urllib.parse.urlparse(self.path).path
        match = re.fullmatch(r"/api/session/([^/]+)/review", path)
        if not match:
            return self._error(404, f"no route for {path}")
        session_id = match.group(1)
        if not SESSION_ID.fullmatch(session_id):
            return self._error(400, "session id must be 16 lowercase hex characters")
        record = self._body_json()
        reg = self._registry()
        state_dir = self.settings["state_dir"]
        directory = console.session_dir(state_dir, session_id)
        meta = console._session_meta(directory)
        if meta is None:
            return self._error(404, "session not found")
        options = (meta.get("request") or {}).get("options") or {}
        plan_value = {"session_id": session_id, "directory": directory,
                      "key": (meta.get("request") or {}).get("key"),
                      "options": options, "images": meta.get("images") or [],
                      "checkpoint": meta.get("checkpoint"),
                      "solver_hold": options.get("solver_hold"),
                      "threads": options.get("threads"),
                      "extra": options.get("extra") or ""}
        saved = console.save_review(plan_value, {"meta": meta}, record, reg)
        return self._json(200, {"ok": True, **saved})


def _environment(pythonpath):
    import os
    environment = dict(os.environ)
    paths = [str(console.SOURCE)]
    if pythonpath:
        paths.append(str(pythonpath))
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve the review console on 127.0.0.1: one read, one stored "
                    "document, one review record beside it.")
    parser.add_argument("--state-dir", type=Path, default=None,
                        help="where sessions, uploads and demos live (default runs/viewer)")
    parser.add_argument("--checkpoint", default="example",
                        help="`example` for the artifact the installation carries, or a "
                             "checkpoint directory (default example)")
    parser.add_argument("--port", type=int, default=8765,
                        help="loopback port (default 8765; 0 asks the OS for a free one)")
    parser.add_argument("--python", default=sys.executable,
                        help="interpreter that runs the read and the generator")
    parser.add_argument("--child-pythonpath", default=None,
                        help="extra PYTHONPATH for the child, e.g. another installation")
    args = parser.parse_args(argv)
    Handler.settings = {"state_dir": console.state_root(args.state_dir),
                        "checkpoint": args.checkpoint, "python": args.python,
                        "pythonpath": args.child_pythonpath}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    host, port = server.server_address[:2]
    print(f"review console: http://{host}:{port}/  (bound to {host} only)", flush=True)
    print(f"state directory: {Handler.settings['state_dir']}", flush=True)
    print("the read document is stored exactly as the tool wrote it; a correction goes "
          "into review.json beside it", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
