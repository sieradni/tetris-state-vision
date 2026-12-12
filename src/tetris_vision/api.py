"""The supported Python interface: one board image in, one review document out.

This is the surface an integrating program should use. It is stable under
`API_VERSION`: removing, renaming or changing the meaning of a function or a
document field needs a new API major version, and the changelog records it.
Adding a field or a function does not change the version.

Importing this module does not import the optional `train` extra, so a base
install can ask `version_info()` and read the contract before it installs torch.
`load`, `read` and `read_many` raise `ReadError` with the same `reason` and exit
status the command line uses (docs/READ_TOOL.md section 4), and no call ever
returns an accepted state: a document says `needs_review` or `unsupported`.
"""
from __future__ import annotations

from pathlib import Path

from . import __version__
from .contract import API_VERSION, DOCUMENT_SCHEMA, TOOL
from .reasons import DependencyMissing, InputError, REASON_EXITS, ReadError
from .state import SCHEMA_VERSION as STATE_SCHEMA

EXIT_CODES = dict(REASON_EXITS)

__all__ = ["API_VERSION", "DOCUMENT_SCHEMA", "STATE_SCHEMA", "TOOL", "EXIT_CODES",
           "ReadError", "version_info", "load", "read", "read_many", "draw"]


def version_info() -> dict:
    """The four identifiers a consumer pins: tool, API, document and state.

    `tool_version` is the package version; `api_version` is this module's
    contract; `document_schema` and `state_schema` are the document's.
    """
    return {"tool": TOOL, "tool_version": __version__, "api_version": API_VERSION,
            "document_schema": DOCUMENT_SCHEMA, "state_schema": STATE_SCHEMA}


def _missing(error: ImportError) -> DependencyMissing:
    return DependencyMissing(f"the read needs the optional train extra ({error})")


def load(checkpoint="example"):
    """Load one checkpoint artifact and return the parser handle `read` uses.

    `checkpoint="example"` is the synthetic artifact the wheel carries; any other
    value is an artifact directory with `manifest.json` and `weights.pt`. A
    missing or unreadable artifact raises `ReadError` with `reason`
    `checkpoint-missing` or `checkpoint-invalid`.
    """
    try:
        from .example import resolve_checkpoint
        from .runtime import ImageParser
    except ImportError as error:
        raise _missing(error) from error
    return ImageParser.from_checkpoint(resolve_checkpoint(checkpoint))


def read(image, *, checkpoint="example", solver_hold=None, threads=1) -> dict:
    """Read one image and return the review document.

    `image` is a path or an already open PIL image. `checkpoint` defaults to the
    packaged synthetic artifact. `solver_hold` is `None`, `"available"` or
    `"unavailable"` and asks whether the state could feed a solver request;
    every refusal reason is listed in the document. `threads` is the CPU thread
    count 1..32 and is recorded in the document.

    A bad request raises `ReadError` before any document exists; use
    `error.reason` and `EXIT_CODES` exactly as the command line does.
    """
    try:
        from .tool import open_image, read_image
    except ImportError as error:
        raise _missing(error) from error
    if isinstance(image, (str, Path)):
        image = open_image(Path(image))
    elif not hasattr(image, "size"):
        raise InputError("image must be a path or an open PIL image")
    return read_image(load(checkpoint), image, solver_hold=solver_hold, threads=threads)


def read_many(inputs, *, checkpoint="example", solver_hold=None, threads=1) -> dict:
    """Read images or directories in one process and return one batch document.

    Records are sorted by resolved input path, every excluded auxiliary image is
    listed with its reason, and a bad input becomes a record instead of an abort
    (docs/READ_TOOL.md section 3). The batch's own status is `0` only when every
    record is `0`.
    """
    try:
        from .example import resolve_checkpoint
        from .tool import batch_document
    except ImportError as error:
        raise _missing(error) from error
    return batch_document(inputs, checkpoint=resolve_checkpoint(checkpoint),
                          solver_hold=solver_hold, threads=threads)


def draw(document, *, cell=28, path=None):
    """Draw a read document, or its `state` block, as a schematic PNG image.

    The reverse of `read`, for a person: the board, the hold, the queue and every
    slot the read refused. It needs only Pillow, so a base install draws with no
    `train` extra and no checkpoint. `path` writes the PNG and the returned PIL
    image is the same one; `ValueError` means the document cannot be drawn (a
    batch document, or a state that is not valid).
    """
    from .draw import draw as draw_document
    return draw_document(document, cell=cell, path=path)
