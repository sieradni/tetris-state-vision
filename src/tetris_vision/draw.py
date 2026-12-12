"""A schematic picture of one state, for a person to look at.

The read turns an image into a document; this module turns a document (or its
`state` block) back into an image. The picture is a **diagram**, not a copy of the
source: every cell is drawn at one fixed size, so the lattice is not reproduced and
no pixel position in the output is a measurement of the input.

What the read refused stays visible. An unknown cell is drawn dark with dots, an
occupied cell whose type the read did not name is drawn grey, a hidden or cropped
cell is drawn with a diagonal line, the falling piece carries a white outline and
the landing position a dashed outline. A person can therefore see the document
without reading JSON, and cannot mistake an unknown for an empty cell.

Only Pillow and the stdlib are used, so a base install draws without the `train`
extra and without a checkpoint.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .shapes import SHAPES
from .state import Board, VisionState

CELL = 28
INSET = 2
PAD = 16
PANEL = 168
HEADER = 26
FOOTER = 90
ICON = 10
QUEUE_DRAWN = 12

BACKGROUND = (24, 29, 42)
EMPTY = (18, 23, 33)
UNKNOWN = (52, 60, 76)
HIDDEN = (34, 39, 51)
GRID = (46, 54, 70)
INK = (226, 232, 242)
MUTED = (146, 158, 178)
UNTYPED = (126, 134, 148)
PIECE_COLORS = {"I": (38, 211, 224), "O": (242, 203, 56), "T": (176, 90, 230),
                "S": (89, 202, 92), "Z": (231, 77, 99), "J": (78, 111, 233),
                "L": (240, 151, 57), "G": (159, 169, 184)}


def state_of(document) -> VisionState:
    """The state a caller supplied: a state object, a state dict, or a read document.

    A batch document is refused: it holds many records with different boards, so a
    caller must name the record or its `state` block.
    """
    if isinstance(document, VisionState):
        return document
    if not isinstance(document, dict):
        raise ValueError("a read document or a state object is required")
    if "records" in document:
        raise ValueError("a batch document holds many boards: draw one record or its state")
    if "state" in document:
        block = document["state"]
        if not isinstance(block, dict):
            raise ValueError("the document's state block is not an object")
        return VisionState.from_dict(block)
    return VisionState.from_dict(document)


def _font():
    return ImageFont.load_default()


def _text(draw, xy, text, fill=INK):
    draw.text(xy, text, fill=fill, font=_font())


def _icon(draw, piece, x, y, size, color):
    for column, row in SHAPES[piece]:
        draw.rectangle((x + column*size, y + (1-row)*size,
                        x + (column+1)*size - 1, y + (2-row)*size - 1), fill=color)


def _hatch(draw, box):
    """A diagonal line: this cell's visibility is cropped or hidden."""
    x0, y0, x1, y1 = box
    draw.line((x0, y1, x1, y0), fill=(72, 80, 96), width=1)
    draw.line((x0, (y0+y1)//2, (x0+x1)//2, y0), fill=(72, 80, 96), width=1)
    draw.line(((x0+x1)//2, y1, x1, (y0+y1)//2), fill=(72, 80, 96), width=1)


def _dots(draw, box):
    """Four dots: occupancy is unknown, not empty."""
    x0, y0, x1, y1 = box
    for fx in (.3, .7):
        for fy in (.3, .7):
            x, y = int(x0+(x1-x0)*fx), int(y0+(y1-y0)*fy)
            draw.rectangle((x, y, x+1, y+1), fill=(104, 114, 134))


def _dashed(draw, box, color):
    x0, y0, x1, y1 = box
    for x in range(x0, x1, 7):
        draw.line((x, y0, min(x+4, x1), y0), fill=color)
        draw.line((x, y1, min(x+4, x1), y1), fill=color)
    for y in range(y0, y1, 7):
        draw.line((x0, y, x0, min(y+4, y1)), fill=color)
        draw.line((x1, y, x1, min(y+4, y1)), fill=color)


def _slot(draw, status, piece, x, y):
    """One panel slot: a named piece, an unnamed piece, an empty slot, or a refusal.

    An `untyped` slot is a grey block with `?`, so a caller can see a piece the read
    would not name; `unknown` and `cropped` are text, so they cannot be read as a
    piece; `empty` and `absent` name the panel's own state rather than silence.
    """
    if status == "observed":
        _icon(draw, piece, x, y, ICON, PIECE_COLORS[piece])
        _text(draw, (x + 5*ICON, y + 4), piece)
    elif status == "untyped":
        draw.rectangle((x, y, x + 4*ICON - 1, y + 2*ICON - 1), fill=UNTYPED)
        _text(draw, (x + 4, y + 3), "?", fill=(24, 29, 42))
    elif status == "empty":
        _text(draw, (x, y + 4), "empty", fill=MUTED)
    elif status == "absent":
        _text(draw, (x, y + 4), "not present", fill=MUTED)
    elif status == "cropped":
        _text(draw, (x, y + 4), "cropped", fill=MUTED)
    else:
        _text(draw, (x, y + 4), "unknown", fill=MUTED)


def _board(state: VisionState):
    """Rows bottom-first as the state stores them; a boardless state gets an empty 10x20."""
    if state.board is None:
        return None
    return state.board


def render_state(state: VisionState, *, cell: int = CELL) -> Image.Image:
    """Draw one state as a schematic PNG image (Pillow only, deterministic)."""
    if type(cell) is not int or not 8 <= cell <= 64:
        raise ValueError(f"cell size must be an integer 8..64: {cell!r}")
    board: Board | None = _board(state)
    rows = board.rows if board is not None else ()
    width = len(rows[0]) if rows else 10
    height = len(rows) if rows else 20
    size = (PAD*2 + width*cell + PAD + PANEL, PAD*2 + HEADER + height*cell + FOOTER)
    image = Image.new("RGB", size, BACKGROUND)
    draw = ImageDraw.Draw(image)

    _text(draw, (PAD, PAD), "Tetris state - schematic")
    _text(draw, (PAD+190, PAD), "needs review" if state.decision == "needs_review" else state.decision,
          fill=MUTED if state.decision != "needs_review" else (250, 208, 120))

    left, top = PAD, PAD + HEADER
    board_box = (left, top, left + width*cell - 1, top + height*cell - 1)
    draw.rectangle(board_box, fill=EMPTY)
    if board is None:
        message = "no board: the read found no board in this image"
        draw.text((left + 6, top + height*cell//2 - 6), message, fill=MUTED, font=_font())
    else:
        for display_row in range(height):
            row = rows[height-1-display_row]
            for column in range(width):
                x, y = left + column*cell, top + display_row*cell
                box = (x+INSET, y+INSET, x+cell-INSET-1, y+cell-INSET-1)
                value = row[column]
                if value.visibility != "visible":
                    draw.rectangle(box, fill=HIDDEN)
                    _hatch(draw, box)
                elif value.occupied is None:
                    draw.rectangle(box, fill=UNKNOWN)
                    _dots(draw, box)
                elif value.occupied:
                    draw.rectangle(box, fill=PIECE_COLORS.get(value.semantic, UNTYPED))
                    if value.semantic is None:
                        draw.text((x+INSET+4, y+INSET+4), "?", fill=(24, 29, 42), font=_font())
                else:
                    draw.rectangle(box, fill=EMPTY)
    for index in range(width+1):
        draw.line((left + index*cell, top, left + index*cell, top + height*cell - 1), fill=GRID)
    for index in range(height+1):
        draw.line((left, top + index*cell, left + width*cell - 1, top + index*cell), fill=GRID)

    for pose, style in ((state.ghost, "ghost"), (state.active, "active")):
        if pose.status != "observed":
            continue
        for column, row in pose.cells:
            if not (0 <= column < width and 0 <= row < height):
                continue
            x, y = left + column*cell, top + (height-1-row)*cell
            box = (x+INSET, y+INSET, x+cell-INSET-1, y+cell-INSET-1)
            if style == "active":
                draw.rectangle(box, outline=INK, width=2)
            else:
                _dashed(draw, box, (176, 198, 226))

    panel_left = left + width*cell + PAD
    _text(draw, (panel_left, top), "HOLD")
    _slot(draw, state.hold.status, state.hold.piece, panel_left, top + 16)
    queue_top = top + 56
    _text(draw, (panel_left, queue_top), "NEXT")
    if state.queue.visibility != "visible":
        _slot(draw, state.queue.visibility, None, panel_left, queue_top + 16)
    else:
        items = state.queue.items
        for index, item in enumerate(items[:QUEUE_DRAWN]):
            _slot(draw, item.status, item.piece, panel_left, queue_top + 16 + index*(2*ICON + 6))
        if len(items) > QUEUE_DRAWN:
            _text(draw, (panel_left, queue_top + 16 + QUEUE_DRAWN*(2*ICON + 6)),
                  f"+{len(items)-QUEUE_DRAWN} more", fill=MUTED)
        elif state.queue.end_observed:
            _text(draw, (panel_left, queue_top + 16 + len(items)*(2*ICON + 6)),
                  "end seen", fill=MUTED)

    cells = [] if board is None else [value for row in rows for value in row]
    unknown = sum(value.occupied is None for value in cells)
    untyped = sum(value.occupied is True and value.semantic is None for value in cells)
    footer = top + height*cell + 10
    slots = state.queue.items
    _text(draw, (PAD, footer), f"board {width}x{height} - {unknown} unknown, {untyped} untyped cells")
    _text(draw, (PAD, footer + 15),
          f"queue {len(slots)} shown - {sum(item.status != 'observed' for item in slots)} unnamed "
          f"- hold {state.hold.status}", fill=MUTED)
    _text(draw, (PAD, footer + 30),
          f"decision {state.decision} - state schema {state.schema_version} - {state.producer}",
          fill=MUTED)
    _text(draw, (PAD, footer + 45),
          f"model {state.model_id[:24] if state.model_id else 'none'}", fill=MUTED)
    _text(draw, (PAD, footer + 60),
          "a schematic of the document only: no pixel here is a measurement", fill=MUTED)
    return image


def draw(document, *, cell: int = CELL, path=None) -> Image.Image:
    """Draw a read document or its `state` block, and optionally save it as a PNG.

    `path` is a file path for the PNG; parent folders are created. The returned
    image is the same one that is written. Raises `ValueError` for a document this
    command cannot draw, so the caller can report it as a bad request.
    """
    image = render_state(state_of(document), cell=cell)
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, format="PNG")
    return image
