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
from ctypes import wintypes
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from . import __version__
from .adapter import solver_refusals
from .state import VisionState, check

# The read path's declared source budget (mirrors preprocess.prepare_image). It is
# an input guard, not a product budget: an image above it is refused before any
# pixel is decoded, with a stated reason.
MAX_INPUT_PIXELS = 8_000_000
MAX_INPUT_SIDE = 16_384
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
MANIFEST_NAME = "manifest.jsonl"
EXCLUSION_REASON = "not-a-render"
INPUT_ORDER = "records are sorted by their resolved input path in POSIX form"
EXIT_CODES = {"needs_review": 0, "unsupported": 3}
DECISIONS = frozenset(EXIT_CODES)
REASONS = {0: "needs-review", 2: "input-error", 3: "unsupported", 4: "solver-refused"}
SUMMARY_EXITS = ("0", "2", "3", "4")
SUMMARY_REASONS = ("needs-review", "input-error", "unsupported", "solver-refused")


class InputError(ValueError):
    """The request cannot be read: no document exists and no pixels were claimed."""


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def _windows_peak_rss_bytes() -> int | None:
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
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise InputError(f"image could not be decoded: {path} ({error})") from error


def abstention_counts(state: VisionState) -> dict:
    """Count every slot the read refuses, so a caller can price the unknowns."""
    cells = [] if state.board is None else [cell for row in state.board.rows for cell in row]
    items = state.queue.items
    return {"board_cells": len(cells),
            "unknown_board_cells": sum(cell.occupied is None for cell in cells),
            "hidden_board_cells": sum(cell.visibility != "visible" for cell in cells),
            "untyped_occupied_cells": sum(cell.occupied is True and cell.semantic is None for cell in cells),
            "active_unknown": state.active.status != "observed",
            "ghost_unknown": state.ghost.status != "observed",
            "queue_visibility": state.queue.visibility,
            "queue_reported_slots": len(items),
            "queue_unknown_slots": sum(item.status != "observed" for item in items),
            "hold_status": state.hold.status}


def read_image(parser, image: Image.Image, *, solver_hold: str | None = None,
               threads: int = 1) -> dict:
    """Read one image once and return the document a release caller must review."""
    check(type(threads) is int and 1 <= threads <= 32, "thread count must be 1..32")
    check(solver_hold in (None, "available", "unavailable"),
          "solver hold must be available, unavailable or absent")
    torch.set_num_threads(threads)
    started = time.perf_counter()
    with torch.no_grad():
        state = parser.parse_image(image)
    latency_ms = (time.perf_counter()-started)*1000.
    check(state.decision in DECISIONS, "the reader returned a decision it cannot support")
    if solver_hold is None:
        solver = {"status": "not_requested"}
    else:
        reasons = solver_refusals(state, hold_available=solver_hold == "available")
        solver = ({"status": "refused", "reasons": list(reasons)} if reasons
                  else {"status": "ready", "hold_available": solver_hold == "available"})
    return {"tool": "tetris-state-vision", "tool_version": __version__,
            "schema_version": state.schema_version, "model_id": state.model_id,
            "decision": state.decision, "abstentions": abstention_counts(state),
            "solver": solver,
            "runtime": {"device": "cpu", "threads": threads,
                        "latency_ms": round(latency_ms, 3),
                        "peak_rss_bytes": peak_rss_bytes(),
                        "image_size": list(image.size)},
            "state": json.loads(state.to_json())}


def exit_code(document: dict) -> int:
    """0 needs review, 3 unsupported, 4 solver refused; no success means accepted."""
    if document["decision"] == "unsupported":
        return EXIT_CODES["unsupported"]
    if document["solver"]["status"] == "refused":
        return 4
    return EXIT_CODES["needs_review"]


def record_for(parser, path: Path, *, solver_hold: str | None = None, threads: int = 1) -> dict:
    """One record for one input. Bad input is a record, never an exception."""
    name = Path(path).as_posix()
    try:
        document = read_image(parser, open_image(path), solver_hold=solver_hold, threads=threads)
    except (InputError, ValueError, OSError, RuntimeError) as error:
        return {"input": name, "exit": 2, "reason": REASONS[2], "detail": str(error),
                "decision": None}
    code = exit_code(document)
    return {"input": name, "exit": code, "reason": REASONS[code], "detail": None, **document}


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
                rejected.append({"input": key, "exit": 2, "reason": REASONS[2],
                                 "detail": f"render named by {MANIFEST_NAME} is missing",
                                 "decision": None})
        elif path.is_file():
            chosen.setdefault(path.resolve().as_posix(), path)
        else:
            rejected.append({"input": path.as_posix(), "exit": 2, "reason": REASONS[2],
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
    check(type(threads) is int and 1 <= threads <= 32, "thread count must be 1..32")
    check(solver_hold in (None, "available", "unavailable"),
          "solver hold must be available, unavailable or absent")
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
    except (ValueError, OSError) as error:
        load_error = str(error)
    if parser is None:
        records = [{"input": path.resolve().as_posix(), "exit": 2, "reason": REASONS[2],
                    "detail": load_error, "decision": None} for path in inputs] + rejected
        model_id = None
    else:
        records = [record_for(parser, path, solver_hold=solver_hold, threads=threads)
                   for path in inputs] + rejected
        model_id = parser.record["weights_sha256"]
    records.sort(key=lambda record: record["input"])
    latencies = [record["runtime"]["latency_ms"] for record in records if "runtime" in record]
    decisions = {"needs_review": 0, "unsupported": 0}
    exits = {code: 0 for code in SUMMARY_EXITS}
    reasons = {reason: 0 for reason in SUMMARY_REASONS}
    for record in records:
        if record["decision"] in decisions:
            decisions[record["decision"]] += 1
        exits[str(record["exit"])] += 1
        reasons[record["reason"]] += 1
    return {"tool": "tetris-state-vision", "tool_version": __version__, "mode": "batch",
            "schema_version": "1.2",
            "inputs": {"roots": [Path(path).as_posix() for path in paths],
                       "extensions": list(IMAGE_EXTENSIONS), "order": INPUT_ORDER,
                       "images": len(records), "excluded": excluded,
                       "excluded_reasons": excluded_reasons},
            "checkpoint": ({"path": Path(checkpoint).as_posix(), "status": "failed",
                            "reasons": [load_error]} if parser is None
                           else {"path": Path(checkpoint).as_posix(), "status": "loaded",
                                 "model_id": model_id}),
            "runtime": {"device": "cpu", "threads": threads,
                        "wall_seconds": round(time.perf_counter()-started, 3),
                        "peak_rss_bytes": peak_rss_bytes(),
                        "median_latency_ms": (round(statistics.median(latencies), 3)
                                              if latencies else None),
                        "total_image_ms": (round(sum(latencies), 3) if latencies else 0.)},
            "summary": {"images": len(records), "by_decision": decisions,
                        "by_exit": exits, "by_reason": reasons,
                        "excluded": len(excluded), "excluded_reasons": excluded_reasons,
                        "failed": exits["2"], "wall_seconds": round(time.perf_counter()-started, 3)},
            "records": records}


def batch_exit(document: dict) -> int:
    """The batch's own code: 0 only when every record is 0, else the least per-image code."""
    codes = {record["exit"] for record in document["records"]}
    for code in (2, 3, 4):
        if code in codes:
            return code
    return 0


def write_document(path: Path, document: dict) -> None:
    """Replace one document in a single step, so a reader never sees a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)
