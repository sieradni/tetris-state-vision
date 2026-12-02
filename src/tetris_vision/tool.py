"""Release-facing one-image read tool: measured, deterministic, never accepted.

One image, one deterministic pass, one document. The tool cannot return an
accepted state because the reader is uncalibrated on the populations this project
is able to measure, so every document carries `needs_review` or `unsupported` and
counts the slots it refuses to fill. A document that needs no document at all
raises `InputError` before any read, so a caller never sees a half-written report.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from . import __version__
from .adapter import solver_refusals
from .state import VisionState, check

EXIT_CODES = {"needs_review": 0, "unsupported": 3}
DECISIONS = frozenset(EXIT_CODES)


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
    if not path.is_file():
        raise InputError(f"image not found: {path}")
    try:
        with Image.open(path) as opened:
            opened.load()
            return opened.convert("RGBA")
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


def write_document(path: Path, document: dict) -> None:
    """Replace one document in a single step, so a reader never sees a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)
