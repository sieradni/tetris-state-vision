"""The read's outcome reasons: one identifier per cause, its exit status and its document.

A caller branches on `reason` and on the process exit status; `detail` is prose and
is never parsed. The registry below is the contract: `docs/READ_TOOL.md` section 4
carries the same rows, `tetris-vision read --help` prints them, and
`tests/test_read_reasons.py` fails if the three disagree, or if a reason is listed
with no path that emits it, or is emitted without being listed.
"""
from __future__ import annotations

READ_REASONS = {
    "needs-review": {"exit": 0, "document": True,
                     "when": "a board-like region was read, but the reader is uncalibrated on that "
                             "population and no field it writes is a claim"},
    "input-invalid": {"exit": 2, "document": False,
                      "when": "the request is unusable before any pixel is decoded (absent, a "
                              "directory, no pixels, over the declared ceiling)"},
    "no-board-pixels": {"exit": 3, "document": True,
                        "when": "the image decoded, but no readable pixel survived the read's own "
                                "frame, so the board is absent and everything else unknown"},
    "solver-refused": {"exit": 4, "document": True,
                       "when": "a solver conversion was requested and every reason it cannot be "
                               "is listed"},
    "decode-failed": {"exit": 5, "document": False,
                      "when": "the input was readable, but its bytes are not a decodable image "
                              "(truncated, empty, or not an image at all)"},
    "checkpoint-missing": {"exit": 6, "document": False,
                           "when": "the checkpoint artifact, or one of its parts, is absent"},
    "checkpoint-invalid": {"exit": 7, "document": False,
                           "when": "the checkpoint's parts are present but unreadable, or disagree "
                                   "with their own checksums or config"},
}

REASON_EXITS = {name: spec["exit"] for name, spec in READ_REASONS.items()}
REASON_DOCUMENTS = frozenset(name for name, spec in READ_REASONS.items() if spec["document"])


def reason_table() -> str:
    """The registry as `--help` prints it, so the flag surface states the same contract."""
    lines = ["a read's outcome is its `reason` plus its exit status; `detail` is prose, never parsed:"]
    for name, spec in READ_REASONS.items():
        written = "document" if spec["document"] else "no document"
        lines.append(f"  {spec['exit']:<2} {name:<20} {written}")
    return "\n".join(lines)


class ReadError(ValueError):
    """A read the tool refuses: its identifier and its exit come from the registry."""

    reason = "input-invalid"

    def __init__(self, detail):
        super().__init__(detail)
        self.detail = str(detail)


class InputError(ReadError):
    """The request is unusable before any pixel is decoded."""


class DecodeError(ReadError):
    """The input was readable, but its bytes are not a decodable image."""

    reason = "decode-failed"


class CheckpointMissing(ReadError):
    """The checkpoint artifact, or one of its parts, is absent."""

    reason = "checkpoint-missing"


class CheckpointInvalid(ReadError):
    """The checkpoint's parts are present but unreadable, or disagree with their own config."""

    reason = "checkpoint-invalid"
