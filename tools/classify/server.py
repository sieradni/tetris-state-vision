"""The capture classifier's local server: stdlib `http.server` on 127.0.0.1.

It exists so one person can classify the `166` real captures by client/mode with one
keystroke each, and so the answer set leaves the page already bound to the manifest's
`sample_id`s. It records a **grouping label** only: no cell, no occupancy, no score,
no accuracy number, and nothing is uploaded anywhere.

    .venv/Scripts/python.exe tools/classify/server.py

The captures are read in place from the manifest's own `image_root`; the neighbouring
repository is never written to. The YOLO export's boxes are drawn over each capture so
the label can be checked in passing, and its absence is not an error.

State lives under `--state-dir` (default `runs/classify`):

    session.json   sample_id -> {group, flagged}, written after every answer
    labels.json    the editable group list, in keyboard order
    groups.json    the export: sorted entries, stable digest over the content
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import traceback
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from atomic_write import replace_retry  # noqa: E402  (atomic replacement, finite retry)

MANIFEST = ROOT / "data" / "real-pilot-drafts" / "manifest.jsonl"
STATE_DIR = ROOT / "runs" / "classify"
STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_LABELS_DIR = Path("C:/Users/micha/Downloads/project-1-at-2026-08-28-21-18-ce82f8f9/labels")

SEED_LABELS = ("tetrio-quickplay", "tetrio-tetra-league", "tetrio-singleplayer",
               "tetrio-custom", "fourtris", "fourwide", "other")
CLASSES = ("board", "hold", "queue")
GROUP_LIMIT = 64
NOTE_LIMIT = 500
STAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})[ _](\d{2})(\d{2})(\d{2})")
EXPORT_PREFIX = re.compile(r"^[0-9a-fA-F]{8}-")
DIGEST_SCOPE = ("format", "source", "labels", "entries")
EXPORT_FORMAT = "capture-groups/1"
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".png": "image/png"}


# --- reading the manifest, the images and the boxes -------------------------------

def read_manifest(path=MANIFEST):
    """The manifest's header and its rows; the header carries `image_root`."""
    header, rows = None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        value = json.loads(line)
        if header is None:
            header = value
        else:
            rows.append(value)
    if header is None:
        raise ValueError(f"the manifest is empty: {path}")
    if not header.get("image_root"):
        raise ValueError(f"the manifest header carries no image_root: {path}")
    return header, rows


def label_image_name(stem):
    """`0c50a8e6-Screenshot_2026-06-25_220157` -> `Screenshot 2026-06-25 220157.png`.

    Only a leading eight-hex-digit export prefix is removed: a bare name carries
    hyphens of its own (the capture date), and splitting on the first one truncated it.
    """
    name = EXPORT_PREFIX.sub("", stem)
    return name.replace("_", " ") + ".png"


def capture_date(image):
    """The capture's own timestamp, from the file name, or `None`."""
    match = STAMP.search(image)
    if not match:
        return None
    return "%s-%s-%s %s:%s:%s" % match.groups()


def png_size(path):
    """(width, height) from a PNG's IHDR, or `None`; no decoder and no dependency."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(33)
    except OSError:
        return None
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", head[16:24])
    return (int(width), int(height)) if width and height else None


def load_boxes(directory):
    """`image name -> {board, hold, queue}` from a YOLO export, `{}` when it is absent."""
    found = {}
    if not directory:
        return found
    directory = Path(directory)
    if not directory.is_dir():
        return found
    for path in sorted(directory.glob("*.txt")):
        boxes = {}
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                index = int(parts[0])
                cx, cy, width, height = (float(value) for value in parts[1:])
            except ValueError:
                continue
            if 0 <= index < len(CLASSES):
                boxes[CLASSES[index]] = [cx, cy, width, height]
        found[label_image_name(path.stem)] = boxes or None
    return found


def build_samples(manifest=MANIFEST, labels_dir=DEFAULT_LABELS_DIR):
    """One entry per capture, sorted by image name so consecutive sessions sit together."""
    header, rows = read_manifest(manifest)
    root = Path(header["image_root"])
    boxes = load_boxes(labels_dir)
    samples = []
    for row in sorted(rows, key=lambda item: item["image"]):
        image = row["image"]
        size = png_size(root / image)
        samples.append({
            "sample_id": row["sample_id"],
            "image": image,
            "width": size[0] if size else None,
            "height": size[1] if size else None,
            "date": capture_date(image),
            "boxes": boxes.get(image),
        })
    return samples


def box_to_percent(box):
    """A normalised YOLO box as CSS percentages: left, top, width, height."""
    cx, cy, width, height = box
    return {"left": (cx - width/2)*100, "top": (cy - height/2)*100,
            "width": width*100, "height": height*100}


# --- validation and the export ----------------------------------------------------

def validate_group(value):
    """A group name, or a `ValueError` naming why it is not one."""
    if not isinstance(value, str):
        raise ValueError("group must be a string")
    name = value.strip()
    if not name:
        raise ValueError("group must not be empty")
    if len(name) > GROUP_LIMIT:
        raise ValueError(f"group must be at most {GROUP_LIMIT} characters")
    if any(character in name for character in "\r\n\t"):
        raise ValueError("group must be a single line")
    return name


def validate_note(value):
    """A free-text note about one capture: stripped, bounded, or a `ValueError`.

    A note is not a board label: it describes the image (a cropped panel, an odd
    skin, a mode switch) and never becomes a cell, an occupancy or a score.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("note must be a string")
    note = value.strip()
    if len(note) > NOTE_LIMIT:
        raise ValueError(f"note must be at most {NOTE_LIMIT} characters")
    return note


def validate_labels(values):
    """A whole keyboard list: validated names, in order, without duplicates."""
    if not isinstance(values, list):
        raise ValueError("labels must be a list of group names")
    if not values:
        raise ValueError("the list must keep at least one group")
    ordered = []
    for value in values:
        name = validate_group(value)
        if name not in ordered:
            ordered.append(name)
    return ordered


def apply_answer(session, known, body):
    """Record one answer into `session`; returns the row written, or `None` for a clear."""
    sample_id = body.get("sample_id")
    if sample_id not in known:
        raise ValueError(f"unknown sample_id: {sample_id!r}")
    flagged = body.get("flagged", False)
    if not isinstance(flagged, bool):
        raise ValueError("flagged must be a boolean")
    note = validate_note(body.get("note"))
    group = body.get("group")
    if group is None:
        if flagged or note:
            session[sample_id] = {"group": None, "flagged": flagged, "note": note}
            return session[sample_id]
        session.pop(sample_id, None)
        return None
    name = validate_group(group)
    session[sample_id] = {"group": name, "flagged": flagged, "note": note}
    return session[sample_id]


def digest_of(payload):
    """The content digest: format, source, labels and entries, canonically serialised."""
    canonical = json.dumps({key: payload[key] for key in DIGEST_SCOPE},
                           sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def export_payload(samples, session, labels, created=None):
    """The export: one sorted entry per answered or flagged capture, and its digest."""
    entries = []
    for sample in sorted(samples, key=lambda item: item["sample_id"]):
        entry = session.get(sample["sample_id"])
        if not entry:
            continue
        entries.append({"sample_id": sample["sample_id"],
                        "group": entry.get("group"),
                        "flagged": bool(entry.get("flagged")),
                        "note": entry.get("note") or None})
    payload = {"format": EXPORT_FORMAT, "source": "owner-mcq",
               "created": created or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "labels": list(labels), "entries": entries,
               "digest_scope": list(DIGEST_SCOPE),
               "rule": "a grouping label only: no cell, no occupancy, no score"}
    payload["sha256"] = digest_of(payload)
    return payload


# --- state on disk ----------------------------------------------------------------

def load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save_json(path, value):
    """Atomic replacement: a crash mid-write leaves the previous file intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    replace_retry(temporary, path)


# --- the server -------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "tetris-state-vision-classify"
    settings = {"state_dir": STATE_DIR, "samples": [], "by_id": {}, "manifest": MANIFEST,
                "image_root": None, "labels_dir": None}

    def log_message(self, format, *args):
        sys.stderr.write("classify: " + (format % args) + "\n")

    # ---- plumbing ----------------------------------------------------------------

    def _send(self, code, body, content_type="application/json", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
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

    def _json(self, code, value):
        self._send(code, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def _error(self, code, detail):
        self._json(code, {"error": True, "detail": str(detail)})

    def _body(self, limit=64*1024):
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

    # ---- sessions ----------------------------------------------------------------

    def _session_path(self):
        return Path(self.settings["state_dir"]) / "session.json"

    def _labels_path(self):
        return Path(self.settings["state_dir"]) / "labels.json"

    def _session(self):
        value = load_json(self._session_path(), {})
        return value if isinstance(value, dict) else {}

    def _labels(self):
        value = load_json(self._labels_path(), None)
        if isinstance(value, list) and value:
            try:
                return validate_labels(value)
            except ValueError:
                pass
        return list(SEED_LABELS)

    # ---- routes ------------------------------------------------------------------

    def do_GET(self):
        try:
            self._get()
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

    def _get(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._static("index.html")
        if path in ("/app.js", "/style.css"):
            return self._static(path.lstrip("/"))
        if path == "/api/samples":
            return self._json(200, {"samples": self.settings["samples"],
                                    "labels": self._labels(),
                                    "answers": self._session(),
                                    "manifest": str(self.settings["manifest"]),
                                    "labels_dir": str(self.settings["labels_dir"] or "")})
        if path == "/api/export":
            return self._export()
        if path.startswith("/img/"):
            return self._image(urllib.parse.unquote(path[len("/img/"):]))
        if path == "/favicon.ico":
            return self._send(204, b"")
        return self._error(404, f"no route for {path}")

    def _post(self):
        path = urllib.parse.urlparse(self.path).path
        body = self._body_json()
        if path == "/api/answer":
            session = self._session()
            saved = apply_answer(session, self.settings["by_id"], body)
            save_json(self._session_path(), session)
            answered = sum(1 for entry in session.values() if entry.get("group"))
            message = (f"recorded {saved['group']}" if saved and saved.get("group")
                       else "flagged" if saved else "cleared")
            return self._json(200, {"ok": True, "saved": saved, "answered": answered,
                                    "total": len(self.settings["samples"]), "message": message})
        if path == "/api/labels":
            labels = validate_labels(body.get("labels"))
            save_json(self._labels_path(), labels)
            return self._json(200, {"ok": True, "labels": labels})
        return self._error(404, f"no route for {path}")

    def _export(self):
        samples = self.settings["samples"]
        session = self._session()
        payload = export_payload(samples, session, self._labels())
        destination = Path(self.settings["state_dir"]) / "groups.json"
        save_json(destination, payload)
        answered = sum(1 for entry in payload["entries"] if entry["group"])
        flagged = sum(1 for entry in payload["entries"] if entry["flagged"])
        noted = sum(1 for entry in payload["entries"] if entry["note"])
        print(f"export: {destination} · sha256 {payload['sha256']} · "
              f"{answered}/{len(samples)} answered · {flagged} flagged", flush=True)
        return self._json(200, {"ok": True, "path": str(destination),
                                "sha256": payload["sha256"], "answered": answered,
                                "total": len(samples), "flagged": flagged, "noted": noted,
                                "entries": len(payload["entries"])})

    def _static(self, name):
        path = STATIC / name
        if not path.is_file():
            return self._error(404, f"missing {name}")
        return self._send(200, path.read_bytes(),
                          CONTENT_TYPES.get(path.suffix, "application/octet-stream"))

    def _image(self, sample_id):
        sample = self.settings["by_id"].get(sample_id)
        if sample is None:
            return self._error(404, f"unknown sample: {sample_id}")
        path = Path(self.settings["image_root"]) / sample["image"]
        try:
            body = path.read_bytes()
        except OSError as error:
            return self._error(404, f"the capture could not be read: {error}")
        return self._send(200, body, CONTENT_TYPES.get(path.suffix.lower(), "image/png"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve the capture classifier on 127.0.0.1: one capture, one grouping "
                    "label, one keystroke.")
    parser.add_argument("--port", type=int, default=8766,
                        help="loopback port (default 8766; 0 asks the OS for a free one)")
    parser.add_argument("--state-dir", type=Path, default=STATE_DIR,
                        help="where session.json, labels.json and groups.json live")
    parser.add_argument("--manifest", type=Path, default=MANIFEST,
                        help="the capture manifest whose rows are the sample ids")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_DIR,
                        help="a YOLO export's labels directory, drawn over each capture")
    arguments = parser.parse_args(argv)

    samples = build_samples(arguments.manifest, arguments.labels)
    header, _ = read_manifest(arguments.manifest)
    Handler.settings = {"state_dir": arguments.state_dir, "samples": samples,
                        "by_id": {sample["sample_id"]: sample for sample in samples},
                        "manifest": arguments.manifest,
                        "image_root": Path(header["image_root"]),
                        "labels_dir": arguments.labels}
    Path(arguments.state_dir).mkdir(parents=True, exist_ok=True)

    server = ThreadingHTTPServer(("127.0.0.1", arguments.port), Handler)
    host, port = server.server_address[:2]
    answered = sum(1 for entry in load_json(Path(arguments.state_dir) / "session.json", {}).values()
                   if isinstance(entry, dict) and entry.get("group"))
    boxed = sum(1 for sample in samples if sample["boxes"])
    print(f"capture classifier: http://{host}:{port}/  (bound to {host} only)", flush=True)
    print(f"{len(samples)} captures · {answered} answered · {boxed} with label boxes", flush=True)
    print(f"images read in place from {Handler.settings['image_root']}", flush=True)
    print(f"state: {arguments.state_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
