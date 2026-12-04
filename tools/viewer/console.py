"""The review console's engine: read once through the bounded launcher, store the bytes, review beside it.

The console consumes only what the delivered tool already writes:

- `tetris-vision read` writes one schema `1.4` document; the console stores it under
  `read-<n>.json` exactly as the child wrote it and never rewrites, re-serializes or
  repairs those bytes. Every later read is a new, retained file.
- The worklist is derived from `review.unresolved` and from `REVIEW_TARGETS` /
  `REVIEW_DENOMINATORS` in the installed package, and the two are cross-checked; a
  registry change changes the rows, and a disagreement is reported instead of being
  papered over.
- A person's corrections go into `review.json`, validated by `review_record`, which
  binds them to the read's sha256 and marks them `training_admissible: true` under
  rule 1 of AGENTS.md.

Every launch goes through `scripts/run_bounded.py`, so a read has a kernel memory
ceiling, a wall cap, a finite work count and a receipt. One process reads a batch
with one checkpoint load; the cache is keyed on the image sha256s, `model_id`,
`tool_version` and `schema_version`, so clicking or typing never re-reads.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

import review_record

ROOT = Path(__file__).resolve().parents[2]
VIEWER = Path(__file__).resolve().parent
STATIC = VIEWER / "static"
ENGINE = ROOT / "scripts" / "run_bounded.py"
SOURCE = ROOT / "src"
DOCUMENT_SCHEMA = "1.4"
STATE_SCHEMA = "1.1"
MEMORY_MIB = 1536
WALL_SECONDS = 600
WORK_ITEM_CEILING = 4096
UPLOAD_CEILING = 16 * 1024 * 1024
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
EXIT_REASONS = {}
REASON_LINE = re.compile(r"tetris-vision(?: [a-z]+)?: (?P<reason>[a-z-]+): (?P<detail>.*)")

# The console's own outcomes for the launcher's statuses: none of them is the read's.
GUARD_OUTCOMES = {
    124: ("wall-timeout", "Launch guard: wall cap",
          "The bounded launcher stopped the read at its declared wall cap.",
          "Nothing was read. Raise the wall cap deliberately, or read fewer images in one batch."),
    125: ("memory-pressure", "Launch guard: memory pressure",
          "The supervisor refused or stopped the read at its declared memory ceiling.",
          "Nothing was read. Read fewer images in one batch; do not silently raise the ceiling."),
    126: ("launch-refused", "Launch guard: launch refused",
          "The launch was refused before the read started (admission or executable resolution).",
          "Nothing was read. Correct the launch, then read again."),
}

# One legible state per documented exit. The tool's registry supplies the identifier,
# the exit status and the document rule; these lines supply the wording the console
# shows a person. `detail` is the tool's own prose and is displayed, never parsed.
OUTCOME_TEXT = {
    "needs-review": ("Review request: a board-like region was read",
                     "The reader is uncalibrated on every population this project may measure, "
                     "so this document is a review request and not a result. The state below "
                     "shows the slots it refused.",
                     "Inspect the state, record the slots the read refused into the review "
                     "record, and hand the read to the next tool unchanged."),
    "internal-failure": ("Internal failure: nothing was read",
                         "An unexpected failure inside the command, named in the detail below. "
                         "This is not a review request and writes no document.",
                         "Report the named detail. Re-running the same read is not a fix."),
    "input-invalid": ("Input refused before any pixel was decoded",
                      "The request was unusable before decoding: an absent path, a directory "
                      "with no image, no pixels, or an image over the declared ceiling.",
                      "Name one existing image file, or a directory of images, and read again."),
    "no-board-pixels": ("No board pixels: the image decoded, the frame did not",
                        "No readable pixel survived the read's own frame, so the board is "
                        "absent and every other slot is unknown.",
                        "Another image, or a render with the board visible in frame, is the "
                        "only next step; there is nothing to review in this one."),
    "solver-refused": ("Solver conversion refused: the reasons are listed",
                       "A solver conversion was requested and the state cannot feed it. Every "
                       "reason is listed below, so the refusal is actionable.",
                       "Review the state; the refusal reasons name what a solver would need."),
    "decode-failed": ("Not a decodable image",
                      "The input was readable, but its bytes are not a decodable image: "
                      "truncated, empty, or not an image at all.",
                      "Replace the file with a complete PNG or JPEG and read again."),
    "checkpoint-missing": ("Checkpoint missing: one of the artifact's parts is absent",
                           "The checkpoint the read names, or one of its parts, is absent. "
                           "The path is named in the detail below.",
                           "Pass `example` for the artifact the installation carries, or a "
                           "complete artifact directory with manifest.json and weights.pt."),
    "checkpoint-invalid": ("Checkpoint invalid: the parts disagree",
                           "The artifact's parts are present but unreadable, or disagree with "
                           "their own checksums or declared configuration.",
                           "Rebuild or re-obtain the artifact; do not hand-edit its manifest."),
    "read-unavailable": ("Read unavailable on this installation",
                         "The read's own optional dependency is not installed, so no request "
                         "can be read here. Generating, validating and evaluating still work.",
                         "Install the optional `[train]` extra (CPU PyTorch) into this "
                         "environment, then read again."),
    "usage-invalid": ("Usage rejected: the read's command line was unusable",
                      "An unknown command, flag or choice, or a missing required argument. "
                      "The read never started.",
                      "Correct the advanced arguments or the options above; the standard "
                      "fields already carry the documented flags."),
}


def _prepare_path():
    """Use the installation this interpreter has; a checkout-only interpreter adds `src/`."""
    try:
        installed = importlib.util.find_spec("tetris_vision") is not None
    except (ImportError, ValueError):
        installed = False
    if not installed and str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))


@functools.lru_cache(maxsize=4)
def reads_checkout(python, pythonpath=None) -> bool:
    """Whether the read's interpreter cannot import an installation, so it needs `src/`.

    The console reads through the interpreter it is started with (or `--python`), so
    a wheel-only installation is used as installed and the checkout's source is not
    forced onto the child; a checkout-only environment still gets `src/`.
    """
    environment = dict(os.environ)
    paths = [str(pythonpath)] if pythonpath else []
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    if paths:
        environment["PYTHONPATH"] = os.pathsep.join(paths)
    else:
        environment.pop("PYTHONPATH", None)
    try:
        completed = subprocess.run([str(python), "-c", "import tetris_vision"],
                                   cwd=str(ROOT), env=environment, capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return True
    return completed.returncode != 0


def child_environment(python, pythonpath=None) -> dict:
    """The child's environment: `src/` only where the interpreter has no installation."""
    environment = dict(os.environ)
    paths = [str(pythonpath)] if pythonpath else []
    if reads_checkout(str(python), pythonpath):
        paths.insert(0, str(SOURCE))
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    if paths:
        environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path) -> str:
    return digest(Path(path).read_bytes())


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def package_version() -> str:
    try:
        _prepare_path()
        import tetris_vision
        return tetris_vision.__version__
    except Exception:
        return "unknown"


def reasons_module():
    _prepare_path()
    from tetris_vision import reasons
    return reasons


def registry() -> dict:
    """The installed registry, vocabulary and shape checker; a fresh mapping each call."""
    _prepare_path()
    from tetris_vision import reasons, shapes, state, tool
    return {"targets": tool.REVIEW_TARGETS, "denominators": tuple(tool.REVIEW_DENOMINATORS),
            "slot_refused": tool.slot_refused, "decisions": tuple(sorted(tool.DECISIONS)),
            "tool_version": tool.__version__, "schema_version": tool.DOCUMENT_SCHEMA,
            "pieces": tuple(sorted(state.PIECES)), "is_piece_shape": shapes.is_piece_shape,
            "read_reasons": reasons.READ_REASONS,
            "exit_reasons": {spec["exit"]: name
                             for name, spec in reasons.READ_REASONS.items()}}


def read_outcomes() -> list[dict]:
    """The ten documented states, in exit order, for the console's reference table."""
    reasons = reasons_module()
    rows = []
    for name, spec in sorted(reasons.READ_REASONS.items(), key=lambda item: item[1]["exit"]):
        title, lead, nxt = OUTCOME_TEXT[name]
        rows.append({"exit": spec["exit"], "reason": name, "title": title, "lead": lead,
                     "next": nxt, "document": spec["document"],
                     "when": spec["when"]})
    return rows


def exit_reasons() -> dict:
    return {spec["exit"]: name for name, spec in reasons_module().READ_REASONS.items()}


def state_root(override=None) -> Path:
    root = Path(override) if override else ROOT / "runs" / "viewer"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path: Path, value) -> None:
    """Replace one console file in a single step; the read document is never written here."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _identity_from_manifest(request, directory: Path) -> dict:
    manifest = directory / "manifest.json"
    record = _read_json(manifest)
    if not isinstance(record, dict):
        return {"request": str(request), "status": "unreadable", "path": directory.as_posix(),
                "model_id": None, "detail": f"manifest is absent or not JSON: {manifest.as_posix()}"}
    model_id = record.get("weights_sha256")
    status = "ok" if isinstance(model_id, str) and re.fullmatch(r"[0-9a-f]{64}", model_id) else "unreadable"
    return {"request": str(request), "status": status, "path": directory.as_posix(),
            "model_id": model_id if status == "ok" else None,
            "detail": None if status == "ok" else "manifest carries no weights_sha256",
            "architecture": record.get("architecture"), "format_version": record.get("format_version"),
            "provenance": (record.get("metadata") or {}).get("provenance")}


def checkpoint_identity(request) -> dict:
    """The artifact identity the cache key and the review record bind to."""
    request = str(request).strip() or "example"
    if request == "example":
        try:
            _prepare_path()
            from tetris_vision import example
            return _identity_from_manifest(request, example.example_checkpoint())
        except Exception as error:
            return {"request": request, "status": "missing", "path": None, "model_id": None,
                    "detail": str(error)}
    path = Path(request)
    if not path.is_absolute():
        path = (ROOT / path)
    path = path.resolve()
    if not path.is_dir():
        return {"request": request, "status": "missing", "path": path.as_posix(),
                "model_id": None, "detail": f"checkpoint directory not found: {path.as_posix()}"}
    return _identity_from_manifest(request, path)


def discover(inputs) -> tuple[list[dict], list[dict], list[str]]:
    """Hash every image the inputs name, name every missing input, keep the order deterministic."""
    images, missing, roots = {}, [], []
    for raw in inputs:
        path = Path(str(raw))
        if not path.is_absolute():
            path = ROOT / path
        roots.append(path.as_posix())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            key = path.resolve().as_posix()
            images.setdefault(key, {"input": key, "path": key,
                                    "sha256": file_digest(path)})
        elif path.is_dir():
            for candidate in sorted(path.rglob("*")):
                if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
                    key = candidate.resolve().as_posix()
                    images.setdefault(key, {"input": key, "path": key,
                                            "sha256": file_digest(candidate)})
        else:
            missing.append(path.as_posix())
    ordered = [images[key] for key in sorted(images)]
    return ordered, missing, roots


def plan(inputs, *, state_dir, checkpoint="example", threads=1, solver_hold=None,
         extra="") -> dict:
    """The deterministic request behind one read: its cache key, options and session id."""
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("name at least one image or directory")
    inputs = [str(item).strip() for item in inputs if str(item).strip()]
    if not inputs:
        raise ValueError("name at least one image or directory")
    if extra:
        shlex.split(extra)  # a broken quote is a refused request, not a later crash
    images, missing, roots = discover(inputs)
    identity = checkpoint_identity(checkpoint)
    reg = registry()
    key = {"image_sha256": sorted(image["sha256"] for image in images),
           "model_id": identity["model_id"] or f"unidentified:{identity['request']}",
           "tool_version": reg["tool_version"], "schema_version": reg["schema_version"]}
    options = {"inputs": roots, "checkpoint": str(checkpoint), "threads": threads,
               "solver_hold": solver_hold, "extra": extra}
    session_id = digest(canonical([key, options]).encode("utf-8"))[:16]
    directory = Path(state_dir) / "sessions" / session_id
    return {"session_id": session_id, "directory": directory, "key": key, "options": options,
            "images": images, "missing": missing, "checkpoint": identity,
            "solver_hold": solver_hold, "threads": threads, "extra": extra}


def _session_meta(directory: Path):
    meta = _read_json(Path(directory) / "session.json")
    return meta if isinstance(meta, dict) else None


def _current_run(meta: dict):
    runs = meta.get("runs") or []
    current = meta.get("current_run")
    for run in runs:
        if run.get("run") == current:
            return run
    return runs[-1] if runs else None


def read(plan_value: dict, *, state_dir, python, pythonpath=None) -> dict:
    """Return the cached read for this request, or run one read through the bounded launcher."""
    directory = Path(plan_value["directory"])
    cached = _session_meta(directory)
    if cached and cached.get("status") == "ok" and cached.get("request") == {
            "key": plan_value["key"], "options": plan_value["options"]}:
        run = _current_run(cached)
        stored = directory / run["read"] if run else None
        if stored and stored.is_file() and file_digest(stored) == run.get("sha256"):
            return {"meta": cached, "cached": True}
    directory.mkdir(parents=True, exist_ok=True)
    request = {"key": plan_value["key"], "options": plan_value["options"],
               "images": plan_value["images"], "checkpoint": plan_value["checkpoint"]}
    existing = _read_json(directory / "request.json")
    if existing != request:
        _write_json(directory / "request.json", request)
    meta = _session_meta(directory) or {"session_id": plan_value["session_id"],
                                        "created": time.time(), "runs": []}
    meta.update(session_id=plan_value["session_id"], request={"key": plan_value["key"],
                                                              "options": plan_value["options"]},
                images=plan_value["images"], checkpoint=plan_value["checkpoint"],
                tool_version=plan_value["key"]["tool_version"],
                schema_version=plan_value["key"]["schema_version"])
    taken = {int(match.group(1)) for path in directory.glob("read-*.json")
             for match in [re.fullmatch(r"read-(\d+)\.json", path.name)] if match}
    receipts = {int(match.group(1)) for path in directory.glob("receipts/read-*-job.json")
                for match in [re.fullmatch(r"read-(\d+)-job\.json", path.name)] if match}
    number = 1 + max(taken | receipts | {0})
    stored = directory / f"read-{number}.json"
    receipt = directory / "receipts" / f"read-{number}-job.json"
    log = directory / "logs" / f"read-{number}.log"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    argv = [str(python), "-X", "utf8", str(ENGINE), "--memory-mib", str(MEMORY_MIB),
            "--wall-seconds", str(WALL_SECONDS), "--work-items",
            str(max(1, min(len(plan_value["images"]) or len(plan_value["options"]["inputs"]),
                           WORK_ITEM_CEILING))),
            "--receipt", str(receipt), "--", str(python), "-X", "utf8", "-m",
            "tetris_vision", "read", *plan_value["options"]["inputs"], "--checkpoint",
            str(plan_value["options"]["checkpoint"]), "--out", str(stored),
            "--threads", str(plan_value["threads"])]
    if plan_value["solver_hold"]:
        argv += ["--solver-hold", str(plan_value["solver_hold"])]
    if plan_value["extra"]:
        argv += shlex.split(plan_value["extra"])
    environment = child_environment(python, pythonpath)
    started = time.monotonic()
    timed_out = False
    try:
        completed = subprocess.run(argv, cwd=str(ROOT), env=environment,
                                   capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=WALL_SECONDS + 120)
        code, stdout, stderr = completed.returncode, completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as expired:
        timed_out = True
        code = 124
        stdout = (expired.stdout or b"").decode("utf-8", "replace") if isinstance(expired.stdout, bytes) else (expired.stdout or "")
        stderr = (expired.stderr or b"").decode("utf-8", "replace") if isinstance(expired.stderr, bytes) else (expired.stderr or "")
    seconds = round(time.monotonic() - started, 3)
    log.write_text("argv: " + json.dumps(argv) + "\n"
                   f"exit: {code}\nrun: {seconds} s\n--- stdout ---\n{stdout}"
                   f"\n--- stderr ---\n{stderr}", encoding="utf-8")
    run = {"run": number, "read": stored.name, "receipt": receipt.as_posix(),
           "log": log.as_posix(), "exit": code, "seconds": seconds,
           "sha256": None, "reason": None, "detail": None, "document": None}
    if stored.is_file():
        read_bytes = stored.read_bytes()
        run["sha256"] = digest(read_bytes)
        try:
            document = json.loads(read_bytes)
        except ValueError:
            document = None
        if isinstance(document, dict):
            run["document"] = "ok"
            run["reason"] = document.get("reason")
            run["detail"] = document.get("detail")
            run["decision"] = document.get("decision")
            run["schema_version"] = document.get("schema_version")
            run["model_id"] = document.get("model_id") if document.get("mode") != "batch" \
                else (document.get("checkpoint") or {}).get("model_id")
    reason_line = None
    for line in (stderr or "").splitlines():
        match = REASON_LINE.search(line)
        if match:
            reason_line = match
    if code in GUARD_OUTCOMES:
        guard, title, lead, nxt = GUARD_OUTCOMES[code]
        meta.update(status="guard", guard=guard, title=title, lead=lead, next=nxt,
                    exit=code, detail=(reason_line.group("detail") if reason_line else
                                       (stderr or "").strip().splitlines()[-1:] or [None])[-1])
    elif run["document"] == "ok":
        meta.update(status="ok", exit=code, reason=run["reason"], detail=run["detail"])
    else:
        reason = reason_line.group("reason") if reason_line else exit_reasons().get(code)
        detail = (reason_line.group("detail") if reason_line
                  else (stderr or "").strip().splitlines()[-1] if (stderr or "").strip() else None)
        meta.update(status="failed", exit=code, reason=reason or "internal-failure",
                    detail=detail or ("the launcher timed out" if timed_out else None))
    meta["current_run"] = number
    meta.setdefault("runs", []).append(run)
    _write_json(directory / "session.json", meta)
    return {"meta": meta, "cached": False}


ACTION_KINDS = {
    "unknown_board_cells": ("occupancy", "cells"),
    "hidden_board_cells": ("visibility", "cells"),
    "untyped_occupied_cells": ("piece", "cells"),
    "active_unknown": ("layer", "piece"),
    "ghost_unknown": ("layer", "piece"),
    "queue_visibility": ("queue-visibility", "queue"),
    "queue_unknown_slots": ("queue-slot", "slot"),
    "hold_status": ("hold", "hold"),
}


def _inventory(document: dict) -> dict:
    state = document.get("state") or {}
    board = state.get("board")
    rows = board.get("rows") if isinstance(board, dict) else None
    unknown, hidden, untyped = [], [], []
    if isinstance(rows, list):
        for row_index, row in enumerate(rows):
            for column_index, cell in enumerate(row):
                if not isinstance(cell, dict):
                    continue
                if cell.get("occupied") is None:
                    unknown.append({"row": row_index, "column": column_index})
                if cell.get("visibility") != "visible":
                    hidden.append({"row": row_index, "column": column_index,
                                   "visibility": cell.get("visibility")})
                if cell.get("occupied") is True and cell.get("semantic") is None:
                    untyped.append({"row": row_index, "column": column_index})
    queue = state.get("queue") or {}
    items = queue.get("items") or []
    return {"unknown_cells": unknown, "hidden_cells": hidden, "untyped_cells": untyped,
            "queue_unknown": [{"index": index, "status": item.get("status")}
                              for index, item in enumerate(items)
                              if item.get("status") != "observed"],
            "queue_items": len(items),
            "layers": {name: (state.get(name) or {}).get("status")
                       for name in ("active", "ghost", "hold")},
            "queue_visibility": queue.get("visibility"),
            "board": [len(rows[0]), len(rows)] if isinstance(rows, list) and rows else None}


def _document_rows(document: dict, reg: dict, recorded: dict) -> tuple[str, list, bool, str | None, dict]:
    review = document.get("review") or {}
    inventory = _inventory(document)
    if review.get("status") == "unavailable":
        return "unavailable", [], True, None, inventory
    abstentions = document.get("abstentions") or {}
    rows = []
    for name, spec in reg["targets"].items():
        value = abstentions.get(name)
        if not reg["slot_refused"](value):
            continue
        kind, unit = ACTION_KINDS.get(name, ("value", "slot"))
        count = value if type(value) is int else 1
        rows.append({"abstention": name, "value": value, "write": spec["write"],
                     "slot": spec["slot"], "rule": spec["rule"], "kind": kind,
                     "unit": unit, "count": count, "recorded": recorded.get(name, 0)})
    listed = review.get("unresolved") or []
    # The rule is compared too: a registry revision that renames or rewords a target
    # changes the rows, and a document produced under the old revision must say so.
    derived = [(row["abstention"], row["write"], row["slot"], row["rule"])
               for row in rows]
    stated = [(row.get("abstention"), row.get("write"), row.get("slot"), row.get("rule"))
              for row in listed]
    matches = derived == stated and all(
        row.get("value") == rows[index]["value"]
        for index, row in enumerate(listed) if index < len(rows))
    detail = None
    if not matches:
        detail = ("the document's review.unresolved disagrees with this installation's "
                  "REVIEW_TARGETS; the rows below are derived from the registry")
    return "required", rows, matches, detail, inventory


def worklist(document: dict, reg: dict, recorded: dict | None = None) -> dict:
    """The rows a person can act on: from `review.unresolved` and the installed registry."""
    recorded = recorded or {}
    if document.get("mode") == "batch":
        records = []
        for record in document.get("records") or []:
            if "abstentions" not in record:
                records.append({"input": record.get("input"), "status": "unavailable",
                                "rows": [], "inventory": {}, "matches_contract": True,
                                "contract_detail": None,
                                "rule": "no board or no document survived for this input"})
                continue
            status, rows, matches, detail, inventory = _document_rows(
                record, reg, recorded.get(record.get("input"), {}))
            records.append({"input": record.get("input"), "status": status, "rows": rows,
                            "inventory": inventory, "matches_contract": matches,
                            "contract_detail": detail,
                            "rule": (record.get("review") or {}).get("rule")})
        return {"mode": "batch", "records": records,
                "targets": list(reg["targets"]), "denominators": list(reg["denominators"])}
    status, rows, matches, detail, inventory = _document_rows(document, reg, recorded)
    return {"mode": "single", "status": status, "rows": rows, "inventory": inventory,
            "matches_contract": matches, "contract_detail": detail,
            "rule": (document.get("review") or {}).get("rule"),
            "targets": list(reg["targets"]), "denominators": list(reg["denominators"])}


def _review_counts(record: dict | None) -> dict:
    counts = {}
    if not isinstance(record, dict):
        return counts
    for entry in record.get("entries") or []:
        if isinstance(entry, dict):
            name = entry.get("abstention")
            counts[name] = counts.get(name, 0) + 1
    return counts


def new_record(meta: dict, document: dict) -> dict:
    """The empty record a person fills; every binding is copied from the stored read."""
    images = meta.get("images") or []
    read_bytes = None
    directory = Path(meta["directory"]) if "directory" in meta else None
    return review_record.skeleton(
        tool_version=document.get("tool_version"),
        document_schema_version=document.get("schema_version"),
        model_id=(document.get("model_id") if document.get("mode") != "batch"
                  else (document.get("checkpoint") or {}).get("model_id")),
        document_sha256=meta.get("sha256"),
        read_decision=("batch" if document.get("mode") == "batch" else document.get("decision")),
        images=[{"input": image["input"], "sha256": image["sha256"]} for image in images])


def _stored_review(directory: Path):
    path = Path(directory) / "review.json"
    if not path.is_file():
        return None, None, None
    try:
        record = review_record.load(path)
    except review_record.ReviewRecordInvalid as error:
        return path, None, error.errors
    return path, record, None


def payload(plan_value: dict, result: dict, reg: dict, *, state_dir) -> dict:
    """Everything the page needs for one session, from the stored files only."""
    meta = result["meta"]
    directory = Path(plan_value["directory"])
    session = {"id": meta.get("session_id"), "cached": result["cached"],
               "checkpoint": meta.get("checkpoint"), "images": meta.get("images"),
               "options": meta.get("request", {}).get("options"),
               "tool_version": meta.get("tool_version"),
               "schema_version": meta.get("schema_version"),
               "state_dir": str(Path(state_dir))}
    run = _current_run(meta)
    if meta.get("status") != "ok":
        outcome = _outcome_payload(meta.get("exit"), meta.get("reason"), meta.get("detail"),
                                   "guard" if meta.get("status") == "guard" else "cli")
        return {"ok": False, "session": session, "outcome": outcome,
                "log": run.get("log") if run else None,
                "receipt": run.get("receipt") if run else None}
    stored = directory / run["read"]
    read_bytes = stored.read_bytes()
    sha256 = digest(read_bytes)
    if sha256 != run.get("sha256"):
        outcome = _outcome_payload(None, "read-document-changed", f"stored read {stored.name} "
                                   "no longer matches the sha256 the console recorded when "
                                   "the tool wrote it", "console")
        return {"ok": False, "session": session, "outcome": outcome,
                "log": run.get("log"), "receipt": run.get("receipt")}
    document = json.loads(read_bytes)
    review_path, record, review_errors = _stored_review(directory)
    recorded = _review_counts(record)
    if isinstance(record, dict) and document.get("mode") == "batch":
        recorded = {}
        for entry in record.get("entries") or []:
            if isinstance(entry, dict):
                per_input = recorded.setdefault(entry.get("input"), {})
                per_input[entry.get("abstention")] = per_input.get(entry.get("abstention"), 0) + 1
    work = worklist(document, reg, recorded)
    review = {"status": "none", "record": None, "errors": [], "path": None, "url": None,
              "export": None, "sha256": None}
    if review_path is not None:
        review.update(path=review_path.as_posix(),
                      url=f"/api/session/{session['id']}/review.json",
                      export=f"/api/session/{session['id']}/export/review.json")
        if review_errors:
            review.update(status="invalid", errors=review_errors)
        else:
            expected = review_record.expectations(
                read_bytes, document, reg,
                expected_images=[{"input": image["input"], "sha256": image["sha256"]}
                                 for image in meta.get("images") or []])
            errors = review_record.validate(record, **expected)
            review.update(status="invalid" if errors else "valid", record=record,
                          errors=errors, sha256=file_digest(review_path))
    if document.get("mode") == "batch":
        # A batch document carries no top-level `reason`: its own outcome is the
        # aggregate exit status, exactly as `batch_exit` defines it.
        records = document.get("records") or []
        codes = {record.get("exit") for record in records}
        nonzero = {code for code in codes if code not in (0, None)}
        aggregate = min(nonzero) if nonzero else 0
        failures = sum(1 for record in records if record.get("exit"))
        detail = (f"{failures} of {len(records)} inputs did not read (aggregate exit "
                  f"{aggregate}): every per-input record is below") if aggregate else None
        outcome = _outcome_payload(aggregate, exit_reasons().get(aggregate, "internal-failure"),
                                   detail, "cli")
    else:
        outcome = _outcome_payload(run.get("exit"), document.get("reason"),
                                    document.get("detail"), "cli")
    return {"ok": True, "session": session, "document": document,
            "read": {"path": stored.as_posix(), "sha256": sha256, "bytes": len(read_bytes),
                     "url": f"/api/session/{session['id']}/read.json",
                     "export": f"/api/session/{session['id']}/export/read.json",
                     "model_id": document.get("model_id") if document.get("mode") != "batch"
                     else (document.get("checkpoint") or {}).get("model_id")},
            "review": review, "worklist": work, "outcome": outcome,
            "pieces": list(reg["pieces"]), "actions": dict(ACTION_KINDS),
            "skeleton": new_record({**meta, "sha256": sha256}, document),
            "log": run.get("log"), "receipt": run.get("receipt"),
            "run": {"exit": run.get("exit"), "seconds": run.get("seconds"),
                    "receipt": run.get("receipt"), "log": run.get("log")}}


def _outcome_payload(exit_code, reason, detail, source) -> dict:
    if exit_code in GUARD_OUTCOMES:
        name, title, lead, nxt = GUARD_OUTCOMES[exit_code]
        return {"exit": exit_code, "reason": name, "title": title, "lead": lead, "next": nxt,
                "detail": detail, "source": source}
    if reason not in OUTCOME_TEXT:
        return {"exit": exit_code, "reason": reason or "unclassified",
                "title": "Unclassified outcome", "lead": "The console has no state for this "
                                                          "outcome; its identifier is shown.",
                "next": "Report this identifier and the detail.", "detail": detail,
                "source": source}
    title, lead, nxt = OUTCOME_TEXT[reason]
    return {"exit": exit_code, "reason": reason, "title": title, "lead": lead, "next": nxt,
            "detail": detail, "source": source}


def save_review(plan_value: dict, result: dict, record: dict, reg: dict) -> dict:
    """Validate one record against the stored read, then write `review.json` beside it."""
    meta = result["meta"]
    if meta.get("status") != "ok":
        raise review_record.ReviewRecordInvalid(["there is no successful read to review"])
    directory = Path(plan_value["directory"])
    run = _current_run(meta)
    stored = directory / run["read"]
    read_bytes = stored.read_bytes()
    if digest(read_bytes) != run.get("sha256"):
        raise review_record.ReviewRecordInvalid(
            ["the stored read no longer matches its recorded sha256"])
    document = json.loads(read_bytes)
    expected = review_record.expectations(
        read_bytes, document, reg,
        expected_images=[{"input": image["input"], "sha256": image["sha256"]}
                         for image in meta.get("images") or []])
    path = directory / "review.json"
    sha256 = review_record.write(path, record, **expected)
    return {"path": path.as_posix(), "sha256": sha256, "record": record}


def session_dir(state_dir, session_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{16}", session_id or ""):
        raise ValueError("session id must be 16 lowercase hex characters")
    return Path(state_dir) / "sessions" / session_id


def session_payload(state_dir, session_id: str, reg: dict) -> dict:
    """Reload one session from disk, so a page refresh restores the read and the review."""
    directory = session_dir(state_dir, session_id)
    meta = _session_meta(directory)
    if meta is None:
        raise KeyError("session not found")
    options = (meta.get("request") or {}).get("options") or {}
    images = meta.get("images") or []
    plan_value = {"session_id": session_id, "directory": directory,
                  "key": (meta.get("request") or {}).get("key"),
                  "options": options, "images": images,
                  "checkpoint": meta.get("checkpoint"),
                  "solver_hold": options.get("solver_hold"),
                  "threads": options.get("threads"),
                  "extra": options.get("extra") or ""}
    return payload(plan_value, {"meta": meta, "cached": True}, reg, state_dir=state_dir)


def health(state_dir, checkpoint) -> dict:
    report = {"console": "review console", "state_dir": str(Path(state_dir)),
              "bind": "127.0.0.1", "checkpoint": str(checkpoint),
              "engine": ENGINE.as_posix(),
              "document_schema": DOCUMENT_SCHEMA, "state_schema": STATE_SCHEMA,
              "training_admissible": True}
    try:
        reg = registry()
        report.update(status="ready", tool_version=reg["tool_version"],
                      schema_version=reg["schema_version"],
                      registry="installed", targets=list(reg["targets"]),
                      denominators=list(reg["denominators"]))
    except Exception as error:
        report.update(status="read-unavailable", registry="unavailable",
                      detail=f"the reader's optional dependency is unavailable: {error}")
    report["checkpoint_identity"] = checkpoint_identity(checkpoint)
    return report
