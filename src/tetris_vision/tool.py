"""Release-facing read tool: one image or a batch, measured, never accepted.

One deterministic pass per image. The tool cannot return an accepted state because
the reader is uncalibrated on the populations this project is able to measure, so
every record carries `needs_review` or `unsupported` and counts the slots it
refuses to fill. A request that produces no document at all raises `InputError`
before any read, so a caller never sees a half-written report; in a batch, an
unusable input becomes one record with its reason and the batch continues.
"""
from __future__ import annotations

import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from . import __version__
from .adapter import solver_refusals
from .clean_confidence import evaluate as evaluate_confidence
from .contract import DOCUMENT_SCHEMA
from .reasons import (DecodeError, InputError, READ_REASONS, REASON_DOCUMENTS, REASON_EXITS,
                       ReadError)
from .state import VisionState, check

# The declared input ceiling: an 8K screenshot (7680 x 4320) fits. It is an input
# guard, not a product budget: an image above it is refused before any pixel is
# decoded, with a stated reason. The read works on a reduced copy of a frame above
# `runtime.MAX_WORKING_PIXELS` and reports the board in source pixels.
MAX_INPUT_PIXELS = 34_000_000
MAX_INPUT_SIDE = 16_384
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
MANIFEST_NAME = "manifest.jsonl"
EXCLUSION_REASON = "not-a-render"
INPUT_ORDER = "records are sorted by their resolved input path in POSIX form"
DECISIONS = frozenset({"needs_review", "unsupported"})
SUMMARY_EXITS = tuple(str(code) for code in sorted(set(REASON_EXITS.values())))
SUMMARY_REASONS = tuple(READ_REASONS)
# What a caller can do with each unknown. The reader never fills a slot it
# refused, so every abstention that is a refusal names the one state field a
# reviewer writes into and reads again. `REVIEW_DENOMINATORS` are the abstentions
# that count the slots a document has (not the slots it refused): they are never
# listed for review. Together the two sets partition `abstention_counts`.
REVIEW_TARGETS = {
    "unknown_board_cells": {"write": "board", "slot": "rows[*][*].occupied",
                            "rule": "a reviewer records each cell's occupancy"},
    "hidden_board_cells": {"write": "board", "slot": "rows[*][*].visibility",
                           "rule": "a reviewer records whether a cell is visible, cropped or hidden"},
    "untyped_occupied_cells": {"write": "board", "slot": "rows[*][*].semantic",
                               "rule": "a reviewer records the cell type of an occupied cell"},
    "active_unknown": {"write": "active", "slot": "status, piece, cells",
                       "rule": "a reviewer records the falling piece's identity and its four cells"},
    "ghost_unknown": {"write": "ghost", "slot": "status, piece, cells",
                      "rule": "a reviewer records the landing piece's identity and its four cells"},
    "queue_visibility": {"write": "queue", "slot": "visibility, start_observed",
                         "rule": "a reviewer records whether the queue is visible or cropped"},
    "queue_unknown_slots": {"write": "queue", "slot": "items[*].status, items[*].piece",
                            "rule": "a reviewer records each refused slot, or that it is empty"},
    "queue_untyped_slots": {"write": "queue", "slot": "items[*].status, items[*].piece",
                            "rule": "a reviewer names the piece of a slot whose piece was not read"},
    "hold_status": {"write": "hold", "slot": "status, piece",
                    "rule": "a reviewer records the hold's identity, its emptiness or its absence"},
}
REVIEW_DENOMINATORS = ("board_cells", "queue_reported_slots")


def slot_refused(value) -> bool:
    """Whether one abstention says the read refused that slot (a count of nothing is settled).

    A counted slot is refused when it is positive, a status the read cannot settle
    (`unknown`, `cropped`, `untyped`) is refused, and every other value - `0`, `False`,
    `observed`, `empty`, `absent`, `visible` - is a definite read of that slot.
    """
    if type(value) is bool:
        return value
    if type(value) is int:
        return value > 0
    return value in {"unknown", "cropped", "untyped"}


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def _windows_peak_rss_bytes() -> int | None:
    # `ctypes.wintypes` exists on Windows only, so it is imported here: this module
    # must import on macOS and Linux, where `peak_rss_bytes` uses `resource` instead.
    if sys.platform != "win32":
        return None
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_info = getattr(psapi, "GetProcessMemoryInfo", None)
    if get_info is None:
        get_info = getattr(kernel32, "K32GetProcessMemoryInfo", None)
    if get_info is None:
        return None
    get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCounters), wintypes.DWORD]
    get_info.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not get_info(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return int(counters.PeakWorkingSetSize)


def peak_rss_bytes() -> int | None:
    """Process peak resident memory, or None where the platform offers no counter."""
    if sys.platform == "win32":
        return _windows_peak_rss_bytes()
    try:
        import resource
    except ImportError:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage if sys.platform == "darwin" else usage*1024)


def open_image(path: Path) -> Image.Image:
    """Decode one readable image, keeping any source alpha; never a silent fill."""
    path = Path(path)
    if path.is_dir():
        raise InputError(f"path is a directory, not an image: {path}")
    if not path.is_file():
        raise InputError(f"image not found: {path}")
    try:
        with Image.open(path) as opened:
            width, height = opened.size
            if width <= 0 or height <= 0:
                raise InputError(f"image has no pixels: {path} ({width}x{height})")
            if width*height > MAX_INPUT_PIXELS or max(width, height) > MAX_INPUT_SIDE:
                raise InputError(f"image exceeds the declared input ceiling of "
                                 f"{MAX_INPUT_PIXELS} pixels and {MAX_INPUT_SIDE} per side: "
                                 f"{path} ({width}x{height})")
            opened.load()
            return opened.convert("RGBA")
    except InputError:
        raise
    except Image.DecompressionBombError as error:
        raise InputError(f"image exceeds the declared input ceiling of "
                         f"{MAX_INPUT_PIXELS} pixels and {MAX_INPUT_SIDE} per side: {path} ({error})") from error
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as error:
        raise DecodeError(f"image could not be decoded: {path} ({error})") from error


def abstention_counts(state: VisionState) -> dict:
    """Count every slot the read refuses, so a caller can price the unknowns.

    A status-valued entry is that status, not a count. `active_unknown` and
    `ghost_unknown` are true only where a layer is present and its pose is unread,
    so an absent layer is a definite read and never an unknown.
    """
    cells = [] if state.board is None else [cell for row in state.board.rows for cell in row]
    items = state.queue.items
    return {"board_cells": len(cells),
            "unknown_board_cells": sum(cell.occupied is None for cell in cells),
            "hidden_board_cells": sum(cell.visibility != "visible" for cell in cells),
            "untyped_occupied_cells": sum(cell.occupied is True and cell.semantic is None
                                          for cell in cells),
            "active_unknown": state.active.status not in {"observed", "absent"},
            "ghost_unknown": state.ghost.status not in {"observed", "absent"},
            "queue_visibility": state.queue.visibility,
            "queue_reported_slots": len(items),
            "queue_unknown_slots": sum(item.status != "observed" for item in items),
            "queue_untyped_slots": sum(item.status == "untyped" for item in items),
            "hold_status": state.hold.status}


def review_contract(document: dict) -> dict:
    """What a caller can do with the unknowns: who writes each refused slot, or nothing.

    Every slot the read refused appears once, with the state field a reviewer
    writes into, the place inside it and the rule for that value. The read fills
    no slot and never turns an unknown into an empty cell, a hidden cell or a
    guessed piece; a read with no board has nothing to review, so the only next
    step it names is another image.
    """
    if document["decision"] == "unsupported":
        return {"status": "unavailable", "unresolved": [],
                "rule": "no board survived the read, so there is nothing to review: "
                        "another image is the only next step"}
    unresolved = [{"abstention": name, "value": document["abstentions"][name],
                    "write": spec["write"], "slot": spec["slot"], "rule": spec["rule"]}
                   for name, spec in REVIEW_TARGETS.items()
                   # A document written before a target existed carries no key for it;
                   # reading it must not invent a row, so an absent key is skipped.
                   if name in document["abstentions"]
                   and slot_refused(document["abstentions"][name])]
    return {"status": "required", "unresolved": unresolved,
            "rule": "the read is uncalibrated and fills no slot above: a reviewer "
                    "records each one and it is read again"}


def read_image(parser, image: Image.Image, *, solver_hold: str | None = None,
               threads: int = 1) -> dict:
    """Read one image once and return the document a release caller must review."""
    if solver_hold not in (None, "available", "unavailable"):
        raise InputError(f"solver hold must be available, unavailable or absent: {solver_hold!r}")
    if type(threads) is not int or not 1 <= threads <= 32:
        raise InputError(f"thread count must be 1..32: {threads!r}")
    torch.set_num_threads(threads)
    started = time.perf_counter()
    with torch.no_grad():
        reader = getattr(parser, "parse_image_with_confidence", None)
        if reader is None:
            state = parser.parse_image(image)
            confidence = evaluate_confidence(None, "uncalibrated-parser")
        else:
            state, confidence = reader(image)
    latency_ms = (time.perf_counter()-started)*1000.
    if state.decision not in DECISIONS:
        raise ReadError(f"the reader returned a decision it cannot support: {state.decision}")
    if solver_hold is None:
        solver = {"status": "not_requested"}
    else:
        reasons = solver_refusals(state, hold_available=solver_hold == "available")
        solver = ({"status": "refused", "reasons": list(reasons)} if reasons
                  else {"status": "ready", "hold_available": solver_hold == "available"})
    if state.decision == "unsupported":
        # There is no board to convert, so this outranks a refused solver conversion.
        reason, detail = "no-board-pixels", ("no readable pixel survived the read's frame: "
                                             "the board is absent")
    elif solver["status"] == "refused":
        reason, detail = "solver-refused", f"{len(solver['reasons'])} reasons listed in solver.reasons"
    else:
        reason, detail = "needs-review", None
    document = {"tool": "tetris-state-vision", "tool_version": __version__,
                "schema_version": DOCUMENT_SCHEMA, "model_id": state.model_id,
                "decision": state.decision, "reason": reason, "detail": detail,
                "abstentions": abstention_counts(state),
                "confidence": confidence,
                "solver": solver,
                "runtime": {"device": "cpu", "threads": threads,
                            "latency_ms": round(latency_ms, 3),
                            "peak_rss_bytes": peak_rss_bytes(),
                            "image_size": list(image.size)},
                "state": json.loads(state.to_json())}
    # The document's own abstentions say what a reviewer may write; this field is
    # built from them, so the two can never disagree.
    document["review"] = review_contract(document)
    return document


def exit_code(document: dict) -> int:
    """The status the document's own reason carries: `0` is a review request, never accepted."""
    return REASON_EXITS[document["reason"]]


def record_for(parser, path: Path, *, solver_hold: str | None = None, threads: int = 1) -> dict:
    """One record for one input. Bad input is a record, never an exception."""
    name = Path(path).as_posix()
    try:
        document = read_image(parser, open_image(path), solver_hold=solver_hold, threads=threads)
    except ReadError as error:
        return {"input": name, "exit": REASON_EXITS[error.reason], "reason": error.reason,
                "detail": error.detail, "decision": None}
    return {"input": name, "exit": exit_code(document), "reason": document["reason"],
            "detail": document["detail"], **document}


def _manifest_renders(directory: Path) -> set[str] | None:
    """The renders a generator output names in its manifest, or None without one."""
    manifest = directory / MANIFEST_NAME
    if not manifest.is_file():
        return None
    renders = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            renders.add((directory / record["image"]).resolve().as_posix())
    return renders


def collect_inputs(paths) -> tuple[list[Path], list[dict], list[dict]]:
    """Select the renders under each argument, name every excluded image, report rejects.

    A directory that carries the generator's `manifest.jsonl` is read as the renders
    that manifest names: every other image under it is excluded with its path and
    reason and is never opened, so a mask page or the montage never becomes an
    input. A directory without a manifest is read as every image under it. Nothing
    is skipped silently: excluded images are listed in the document, and a render the
    manifest names but that is missing becomes a record with exit 2.
    """
    if not paths:
        raise InputError("no input given")
    chosen, excluded, rejected = {}, {}, []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            renders = _manifest_renders(path)
            seen = set()
            for candidate in sorted(path.rglob("*")):
                if not (candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS):
                    continue
                key = candidate.resolve().as_posix()
                seen.add(key)
                if renders is None or key in renders:
                    chosen.setdefault(key, candidate)
                else:
                    excluded.setdefault(key, {"input": key, "reason": EXCLUSION_REASON,
                                              "detail": f"not named as a render by {MANIFEST_NAME}"})
            for key in sorted((renders or set()) - seen):
                rejected.append({"input": key, "exit": 2, "reason": "input-invalid",
                                 "detail": f"render named by {MANIFEST_NAME} is missing",
                                 "decision": None})
        elif path.is_file():
            chosen.setdefault(path.resolve().as_posix(), path)
        else:
            rejected.append({"input": path.as_posix(), "exit": 2, "reason": "input-invalid",
                             "detail": f"input not found: {path}", "decision": None})
    if not chosen and not rejected:
        names = ", ".join(str(path) for path in paths)
        if excluded:
            raise InputError(f"no render images found under {names}: {len(excluded)} auxiliary images "
                             f"excluded (not named as a render by {MANIFEST_NAME})")
        raise InputError(f"no image files found under {names}")
    inputs = sorted(chosen.values(), key=lambda item: item.resolve().as_posix())
    return inputs, [excluded[key] for key in sorted(excluded)], rejected


def batch_document(paths, *, checkpoint: Path, solver_hold: str | None = None,
                   threads: int = 1) -> dict:
    """Read every input in one process, one checkpoint load, one deterministic order."""
    if solver_hold not in (None, "available", "unavailable"):
        raise InputError(f"solver hold must be available, unavailable or absent: {solver_hold!r}")
    if type(threads) is not int or not 1 <= threads <= 32:
        raise InputError(f"thread count must be 1..32: {threads!r}")
    from .runtime import ImageParser
    started = time.perf_counter()
    inputs, excluded, rejected = collect_inputs(paths)
    excluded_reasons = {}
    for entry in excluded:
        excluded_reasons[entry["reason"]] = excluded_reasons.get(entry["reason"], 0) + 1
    load_error = None
    parser = None
    try:
        parser = ImageParser.from_checkpoint(checkpoint)
    except ReadError as error:
        load_error = error
    if parser is None:
        records = [{"input": path.resolve().as_posix(),
                    "exit": REASON_EXITS[load_error.reason], "reason": load_error.reason,
                    "detail": load_error.detail, "decision": None} for path in inputs] + rejected
        model_id = None
    else:
        records = [record_for(parser, path, solver_hold=solver_hold, threads=threads)
                   for path in inputs] + rejected
        model_id = parser.record["weights_sha256"]
    records.sort(key=lambda record: record["input"])
    latencies = [record["runtime"]["latency_ms"] for record in records if "runtime" in record]
    decisions = {"needs_review": 0, "unsupported": 0}
    reviews = {"required": 0, "unavailable": 0}
    exits = {code: 0 for code in SUMMARY_EXITS}
    reasons = {reason: 0 for reason in SUMMARY_REASONS}
    for record in records:
        if record["decision"] in decisions:
            decisions[record["decision"]] += 1
        if "review" in record:
            reviews[record["review"]["status"]] += 1
        exits[str(record["exit"])] += 1
        reasons[record["reason"]] += 1
    return {"tool": "tetris-state-vision", "tool_version": __version__, "mode": "batch",
            "schema_version": DOCUMENT_SCHEMA,
            "inputs": {"roots": [Path(path).as_posix() for path in paths],
                       "extensions": list(IMAGE_EXTENSIONS), "order": INPUT_ORDER,
                       "images": len(records), "excluded": excluded,
                       "excluded_reasons": excluded_reasons},
            "checkpoint": ({"path": Path(checkpoint).as_posix(), "status": "failed",
                            "reason": load_error.reason, "reasons": [load_error.detail]} if parser is None
                           else {"path": Path(checkpoint).as_posix(), "status": "loaded",
                                 "model_id": model_id}),
            "runtime": {"device": "cpu", "threads": threads,
                        "wall_seconds": round(time.perf_counter()-started, 3),
                        "peak_rss_bytes": peak_rss_bytes(),
                        "median_latency_ms": (round(statistics.median(latencies), 3)
                                              if latencies else None),
                        "total_image_ms": (round(sum(latencies), 3) if latencies else 0.)},
            "summary": {"images": len(records), "by_decision": decisions,
                        "by_review": reviews,
                        "by_exit": exits, "by_reason": reasons,
                        "excluded": len(excluded), "excluded_reasons": excluded_reasons,
                        "failed": sum(1 for record in records
                                      if record["reason"] not in REASON_DOCUMENTS),
                        "wall_seconds": round(time.perf_counter()-started, 3)},
            "records": records}


def batch_exit(document: dict) -> int:
    """The batch's own code: 0 only when every record is 0, else the least present."""
    codes = {record["exit"] for record in document["records"]}
    nonzero = {code for code in codes if code != 0}
    return min(nonzero) if nonzero else 0


def write_document(path: Path, document: dict) -> None:
    """Replace one document in a single step, so a reader never sees a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)
