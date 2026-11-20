"""Render corpus v4: structural client UI first, pieces and labels second, effects last.

The v3 renderer varies palette and post-effects on one layout skeleton.  v4 keeps the same
label contract but gives each client a real screenshot grammar: side panels, a phone touch pad,
a handheld shell, an arcade cabinet, a TV frame, a battle layout or a stream overlay.  The board
lattice is still the only geometry the reader is given; every UI panel lives outside it unless it
is declared as an overlay, in which case per-cell coverage turns type or occupancy into
``unknown``.

The renderer owns the same three jobs as v3, kept separate:

1. draw the world;
2. report the lattice the pixels actually have;
3. report identifiability: shared ink, occlusion and perspective become ``unknown``, never a
   guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import math
import os
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .clients_v4 import (
    PIECES, ClientV4, ink_aliases_v4, palette_v4,
)
from .shapes import rotated_shape
from .state import Board, Cell, FallingPiece, Icon, Lattice, Queue, VisionState

TYPE_COVER_LIMIT = 0.35
OCCUPANCY_COVER_LIMIT = 0.90
MIN_TEXT_PX = 10.0

# Set for the duration of one render.  ``_font`` floors every request to a size that survives
# the final capture resize, so a small text run cannot silently become unreadable when the
# 1,100 px console canvas is saved at 960 px or the 480 px handheld at 384 px.
_TEXT_FLOOR = 10
_TEXT_CAPTURE = None

_FONT_DIRS = (
    "C:/Windows/Fonts",
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/truetype/liberation",
    "/System/Library/Fonts",
)


@dataclass(frozen=True)
class RenderedV4:
    image: Image.Image
    state: VisionState
    meta: dict


# --------------------------------------------------------------------------------------
# Colour and text helpers
# --------------------------------------------------------------------------------------

def _rgb(colour) -> tuple[int, int, int]:
    if isinstance(colour, str):
        return tuple(int(colour[index:index + 2], 16) for index in (1, 3, 5))
    return tuple(int(channel) for channel in colour[:3])


def _shade(colour, factor: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(channel * factor))) for channel in _rgb(colour))


def _mix(first, second, amount: float) -> tuple[int, int, int]:
    a, b = _rgb(first), _rgb(second)
    amount = max(0.0, min(1.0, amount))
    return tuple(int(a[index] * (1 - amount) + b[index] * amount) for index in range(3))


def _luminance(colour) -> float:
    def channel(value):
        value = max(0.0, min(1.0, value / 255.0))
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
    red, green, blue = (channel(value) for value in _rgb(colour))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast(first, second) -> float:
    a, b = _luminance(first), _luminance(second)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def _readable_ink(background, preferred, fallback) -> tuple[int, int, int, int]:
    """Choose the candidate that actually reads on the panel, not the palette's decoration."""
    candidates = (preferred, fallback, (0, 0, 0), (255, 255, 255))
    best = max(candidates, key=lambda colour: _contrast(colour, background))
    return (*_rgb(best), 255)


def _alpha(colour, value: int) -> tuple[int, int, int, int]:
    return (*_rgb(colour), max(0, min(255, int(value))))


@lru_cache(maxsize=1024)
def _font_cached(style: str, size: int, bold: bool = False):
    if style == "mono":
        names = ("consola.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf")
    elif style == "pixel":
        names = ("consola.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf")
    elif bold:
        names = ("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")
    else:
        names = ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")
    for directory in _FONT_DIRS:
        for name in names:
            path = os.path.join(directory, name)
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except OSError:
                    pass
    return ImageFont.load_default(size=size)


def _font(style: str, size: int, bold: bool = False):
    floor = max(8, int(_TEXT_FLOOR))
    size = max(floor, int(size))
    return _font_cached(style, size, bold)


def _font_size(font) -> int:
    return int(getattr(font, "size", _TEXT_FLOOR))


def _text(draw, xy, value, font, fill, anchor="la"):
    draw.text(xy, value, font=font, fill=fill, anchor=anchor)
    if _TEXT_CAPTURE is not None:
        _TEXT_CAPTURE.append({
            "text": value, "size": _font_size(font),
            "box": list(draw.textbbox(xy, value, font=font, anchor=anchor)),
        })


def _text_width(draw, value, font) -> int:
    box = draw.textbbox((0, 0), value, font=font)
    return box[2] - box[0]


def _fit_font(draw, value, style, size, max_width, bold=False):
    floor = max(8, int(_TEXT_FLOOR))
    size = max(floor, int(size))
    while size > floor:
        font = _font(style, size, bold)
        if _text_width(draw, value, font) <= max_width:
            return font
        size -= 1
    return _font(style, floor, bold)


# --------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LayoutV4:
    canvas: tuple[int, int]
    board: tuple[int, int, int, int]
    lattice: Lattice
    hold: tuple[int, int, int, int] | None
    next: tuple[int, int, int, int] | None
    stats: tuple[int, int, int, int] | None
    logo: tuple[int, int, int, int] | None
    garbage: tuple[int, int, int, int] | None
    players: tuple[tuple[int, int, int, int], ...]
    touch: tuple[tuple[str, tuple[int, int, int, int]], ...]
    webcam: tuple[int, int, int, int] | None
    chat: tuple[int, int, int, int] | None
    ad: tuple[int, int, int, int] | None
    overlays: tuple[tuple[int, int, int, int, int], ...]
    meta: dict


def _icon(cell: int) -> int:
    return max(6, min(18, cell // 2))


def _panel_height(kind: str, client: ClientV4, icon: int) -> int:
    if kind == "next":
        return 30 + client.queue_count * (3 * icon + 10)
    if kind == "hold":
        return 30 + 2 * icon + 14
    if kind == "stats":
        return 28 + len(client.stats) * max(24, int(client.cell * 0.95))
    raise ValueError(f"unknown panel: {kind}")


def _stack(x: int, y: int, width: int, kinds: list[str], client: ClientV4,
           icon: int, gap: int) -> tuple[dict, int]:
    rects = {}
    for kind in kinds:
        height = _panel_height(kind, client, icon)
        rects[kind] = (x, y, x + width, y + height)
        y += height + gap
    return rects, y


def _layout(client: ClientV4) -> LayoutV4:
    cell = client.cell
    aspect = client.aspect
    bw = int(round(10 * cell * aspect))
    bh = int(round(20 * cell / aspect))
    icon = _icon(cell)
    margin = max(12, cell // 2)
    gap = max(10, cell)
    side_w = max(112, int(cell * 4.8) + 18)
    stats_side = client.hold_side if client.hold else (
        "left" if client.queue_side == "right" else "right")

    if client.ui in ("side", "minimal", "custom", "accessibility"):
        top_h = 52 if client.logo else 0
        left_kinds: list[str] = []
        right_kinds: list[str] = []
        if client.queue_side == "left":
            left_kinds.append("next")
        if client.hold and client.hold_side == "left":
            left_kinds.append("hold")
        if stats_side == "left":
            left_kinds.append("stats")
        if client.queue_side == "right":
            right_kinds.append("next")
        if client.hold and client.hold_side == "right":
            right_kinds.append("hold")
        if stats_side == "right":
            right_kinds.append("stats")
        left_w = side_w if left_kinds else 0
        right_w = side_w if right_kinds else 0
        board_x = margin + (left_w + gap if left_w else 0)
        board_y = margin + (top_h + gap if top_h else 0)
        board = (board_x, board_y, board_x + bw, board_y + bh)
        left_rects, left_bottom = _stack(margin, board_y, side_w, left_kinds, client, icon, gap)
        right_x = board_x + bw + gap
        right_rects, right_bottom = _stack(right_x, board_y, side_w, right_kinds, client, icon, gap)
        canvas_w = board_x + bw + (gap + right_w if right_w else 0) + margin
        canvas_h = max(board_y + bh, left_bottom, right_bottom) + margin
        logo = (margin, margin, canvas_w - margin, margin + top_h - gap) if top_h else None
        overlays: tuple[tuple[int, int, int, int, int], ...] = ()
        return LayoutV4(
            canvas=(max(256, canvas_w), max(256, canvas_h)),
            board=board,
            lattice=Lattice((float(board[0]), float(board[3])),
                            (cell * aspect, 0.0), (0.0, -cell / aspect)),
            hold=left_rects.get("hold") or right_rects.get("hold"),
            next=left_rects.get("next") or right_rects.get("next"),
            stats=left_rects.get("stats") or right_rects.get("stats"),
            logo=logo,
            garbage=None,
            players=(),
            touch=(),
            webcam=None,
            chat=None,
            ad=None,
            overlays=overlays,
            meta={"kind": client.ui, "margin": margin, "gap": gap, "icon": icon},
        )

    if client.ui == "battle":
        top_h = 56
        left_w = 122
        right_w = 122
        board_x = margin + left_w + gap
        board_y = margin + top_h + gap
        board = (board_x, board_y, board_x + bw, board_y + bh)
        right_x = board_x + bw + gap
        hold_h = _panel_height("hold", client, icon)
        next_h = _panel_height("next", client, icon)
        hold = (margin, board_y, margin + left_w, board_y + hold_h)
        next_rect = (right_x, board_y, right_x + right_w, board_y + next_h)
        garbage = (board_x - 18, board_y, board_x - 8, board_y + bh)
        left_top = board_y + hold_h + 12
        right_top = board_y + next_h + 12
        players = (
            (margin, left_top, margin + left_w, min(board_y + bh - 10, left_top + 140)),
            (right_x, right_top, right_x + right_w, min(board_y + bh - 10, right_top + 140)),
        )
        canvas_w = right_x + right_w + margin
        canvas_h = max(board_y + bh, players[0][3], players[1][3], board_y + next_h) + margin
        stats = (margin, margin, canvas_w - margin, margin + top_h)
        return LayoutV4(
            canvas=(max(256, canvas_w), max(256, canvas_h)),
            board=board,
            lattice=Lattice((float(board[0]), float(board[3])),
                            (cell * aspect, 0.0), (0.0, -cell / aspect)),
            hold=hold, next=next_rect, stats=stats, logo=None, garbage=garbage,
            players=players, touch=(), webcam=None, chat=None, ad=None, overlays=(),
            meta={"kind": "battle", "margin": margin, "gap": gap, "icon": icon},
        )

    if client.ui == "handheld":
        # A real handheld has controls below the screen; the extra shell height also lets the
        # board keep its 10x20 aspect instead of shrinking into the middle of a blank slab.
        canvas_w, canvas_h = 480, 520
        board_x = 64 if cell >= 13 else 92
        board_y = 76 if cell >= 13 else 104
        board = (board_x, board_y, board_x + bw, board_y + bh)
        stats = (70, 18, 398, 62)
        next_rect = (258, 96, 386, 96 + _panel_height("next", client, icon))
        return LayoutV4(
            canvas=(canvas_w, canvas_h),
            board=board,
            lattice=Lattice((float(board[0]), float(board[3])),
                            (cell * aspect, 0.0), (0.0, -cell / aspect)),
            hold=None, next=next_rect, stats=stats, logo=None, garbage=None,
            players=(), touch=(), webcam=None, chat=None, ad=None, overlays=(),
            meta={"kind": "handheld", "margin": 18, "gap": 12, "icon": icon},
        )

    if client.ui == "arcade":
        canvas_w, canvas_h = 800, 880
        board_x, board_y = 260, 120
        board = (board_x, board_y, board_x + bw, board_y + bh)
        stats = (100, 28, 700, 108)
        hold = (80, 150, 240, 150 + _panel_height("hold", client, icon))
        next_rect = (556, 150, 716, 150 + _panel_height("next", client, icon))
        garbage = (240, 170, 250, board_y + bh - 20)
        return LayoutV4(
            canvas=(canvas_w, canvas_h),
            board=board,
            lattice=Lattice((float(board[0]), float(board[3])),
                            (cell * aspect, 0.0), (0.0, -cell / aspect)),
            hold=hold, next=next_rect, stats=stats, logo=None, garbage=garbage,
            players=(), touch=(), webcam=None, chat=None, ad=None, overlays=(),
            meta={"kind": "arcade", "margin": 20, "gap": 14, "icon": icon},
        )

    if client.ui == "mobile":
        canvas_w, canvas_h = 540, 960
        board_x = (canvas_w - bw) // 2
        board_y = 200
        board = (board_x, board_y, board_x + bw, board_y + bh)
        stats = (18, 16, 534, 80)
        hold = (18, 96, 150, 96 + _panel_height("hold", client, icon))
        next_rect = (360, 96, 522, 96 + 30 + 3 * icon + 18)
        ad = (394, 16, 534, 72) if client.ad else None
        if ad is not None:
            stats = (18, 16, 378, 80)
        touch = (
            ("left", (26, 806, 106, 880)),
            ("right", (126, 806, 206, 880)),
            ("rotate", (334, 806, 414, 880)),
            ("drop", (434, 806, 514, 880)),
            ("down", (76, 888, 156, 952)),
            ("hold", (384, 888, 464, 952)),
        )
        return LayoutV4(
            canvas=(canvas_w, canvas_h),
            board=board,
            lattice=Lattice((float(board[0]), float(board[3])),
                            (cell * aspect, 0.0), (0.0, -cell / aspect)),
            hold=hold, next=next_rect, stats=stats, logo=None, garbage=None,
            players=(), touch=touch, webcam=None, chat=None, ad=ad, overlays=(),
            meta={"kind": "mobile", "margin": 18, "gap": 12, "icon": icon},
        )

    if client.ui == "console":
        canvas_w, canvas_h = 1100, 700
        board_x, board_y = 410, 110
        board = (board_x, board_y, board_x + bw, board_y + bh)
        stats = (230, 20, 880, 88)
        hold = (230, 110, 380, 110 + _panel_height("hold", client, icon))
        next_rect = (730, 110, 880, 110 + _panel_height("next", client, icon))
        garbage = (700, 200, 712, board_y + bh - 20)
        players = ((230, 540, 380, 660), (730, 540, 880, 660))
        return LayoutV4(
            canvas=(canvas_w, canvas_h),
            board=board,
            lattice=Lattice((float(board[0]), float(board[3])),
                            (cell * aspect, 0.0), (0.0, -cell / aspect)),
            hold=hold, next=next_rect, stats=stats, logo=None, garbage=garbage,
            players=players, touch=(), webcam=None, chat=None, ad=None, overlays=(),
            meta={"kind": "console", "margin": 20, "gap": 14, "icon": icon},
        )

    if client.ui == "stream":
        canvas_w, canvas_h = 1280, 720
        board_x, board_y = 500, 90
        board = (board_x, board_y, board_x + bw, board_y + bh)
        stats = (500, 16, 990, 80)
        hold = (300, 110, 470, 110 + _panel_height("hold", client, icon))
        next_rect = (840, 110, 990, 110 + _panel_height("next", client, icon))
        chat = (18, 100, 280, 520)
        # Keep the camera and alert column entirely outside the playable well.  A stream
        # overlay is chrome, not a licence to hide the board: the old bottom-right camera
        # covered live cells and made every stream case an occlusion case.
        webcam = (1030, 210, 1240, 400) if client.webcam else None
        ad = (1030, 16, 1240, 70) if client.ad else None
        overlays = ()
        return LayoutV4(
            canvas=(canvas_w, canvas_h),
            board=board,
            lattice=Lattice((float(board[0]), float(board[3])),
                            (cell * aspect, 0.0), (0.0, -cell / aspect)),
            hold=hold, next=next_rect, stats=stats, logo=None, garbage=None,
            players=(), touch=(), webcam=webcam, chat=chat, ad=ad, overlays=overlays,
            meta={"kind": "stream", "margin": 18, "gap": 12, "icon": icon},
        )

    raise ValueError(f"unknown ui family: {client.ui}")


def _final_capture_size(layout: LayoutV4, client: ClientV4) -> tuple[int, int]:
    """The saved image size, before the final resize.

    The font floor is computed from this size, not from the native canvas: downsampling a 480 px
    handheld to 384 px is exactly where fixed 8 px labels become unreadable.
    """
    width, height = layout.canvas
    if client.crop:
        width = min(width, layout.board[2] + max(12, client.cell))
    if client.crop_fraction > 0.0:
        width = min(width, max(1, int(round(width * (1.0 - client.crop_fraction)))))
    if client.rotate:
        radians = math.radians(client.rotate)
        cosine, sine = math.cos(radians), math.sin(radians)
        corners = []
        for x, y in ((0, 0), (width, 0), (0, height), (width, height)):
            px, py = x - (width - 1) / 2, y - (height - 1) / 2
            corners.append((cosine * px - sine * py, sine * px + cosine * py))
        min_x = min(point[0] for point in corners)
        min_y = min(point[1] for point in corners)
        width = int(math.ceil(max(point[0] for point in corners) - min_x)) + 1
        height = int(math.ceil(max(point[1] for point in corners) - min_y)) + 1
    return width, height


def _final_scale(layout: LayoutV4, client: ClientV4) -> float:
    width, height = _final_capture_size(layout, client)
    return client.capture / max(1, max(width, height))


# --------------------------------------------------------------------------------------
# Background, panels and chrome
# --------------------------------------------------------------------------------------

def _background(client: ClientV4, size: tuple[int, int], rng: random.Random) -> Image.Image:
    pal = palette_v4(client)
    base = _rgb(pal["bg"])
    accent = _rgb(pal["accent"])
    width, height = size
    image = Image.new("RGBA", size, (*base, 255))
    draw = ImageDraw.Draw(image)
    style = client.background
    if style == "gradient":
        for y in range(height):
            mix = y / max(1, height - 1)
            colour = _mix(_mix(base, accent, 0.10), base, mix * 0.55)
            draw.line([(0, y), (width, y)], fill=(*colour, 255))
    elif style == "light":
        top = _mix(base, (255, 255, 255), 0.35)
        bottom = _mix(base, accent, 0.06)
        for y in range(height):
            mix = y / max(1, height - 1)
            colour = _mix(top, bottom, mix)
            draw.line([(0, y), (width, y)], fill=(*colour, 255))
    elif style == "stars":
        for _ in range(max(50, width * height // 3200)):
            x, y = rng.randrange(width), rng.randrange(height)
            brightness = rng.randint(70, 190)
            draw.point((x, y), fill=(brightness, brightness, min(255, brightness + 40), 255))
    elif style == "noise":
        noise = _noise_image(size, rng, 1.0).convert("RGB")
        image = Image.blend(image.convert("RGB"), noise, 0.20).convert("RGBA")
        draw = ImageDraw.Draw(image)
    elif style == "grid":
        for x in range(0, width, max(18, width // 24)):
            draw.line([(x, 0), (x, height)], fill=(*_mix(base, accent, 0.10), 255))
        for y in range(0, height, max(18, height // 18)):
            draw.line([(0, y), (width, y)], fill=(*_mix(base, accent, 0.10), 255))
    return image


def _panel(canvas, rect, client: ClientV4, label: str | None = None, *,
           scale: float = 1.0, fill=None, outline=None) -> int:
    draw = canvas.draw
    pal = palette_v4(client)
    x0, y0, x1, y1 = (int(value) for value in rect)
    if x1 <= x0 or y1 <= y0:
        return y0
    cell = client.cell
    pad = max(5, int(cell * 0.24))
    radius = 0 if client.panel == "pixel" else max(2, int(cell * 0.20))
    base = _mix(fill or pal["panel"], pal["ink"], 0.07)
    border = _mix(outline or pal["frame"], pal["accent"], 0.30)
    if client.panel == "glass":
        base = _mix(base, pal["bg"], 0.28)
        border = _mix(border, pal["accent"], 0.45)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=(*base, 255),
                               outline=(*border, 255), width=1)
        draw.line([(x0 + 2, y0 + 2), (x1 - 2, y0 + 2)],
                  fill=(*_mix(base, (255, 255, 255), 0.30), 255), width=1)
    elif client.panel == "pixel":
        draw.rectangle((x0, y0, x1, y1), fill=(*base, 255), outline=(*border, 255), width=2)
        for x, y in ((x0 + 2, y0 + 2), (x1 - 3, y0 + 2), (x0 + 2, y1 - 3)):
            draw.rectangle((x, y, x + 2, y + 2), fill=(*_mix(base, pal["ink"], 0.25), 255))
    elif client.panel == "flat":
        draw.rectangle((x0, y0, x1, y1), fill=(*base, 255), outline=(*border, 255), width=1)
    else:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=(*base, 255),
                               outline=(*border, 255), width=1)
    if label:
        font_size = max(10, int(cell * 0.42 * scale))
        font = _fit_font(draw, label, client.font, font_size, x1 - x0 - 2 * pad)
        _text(draw, (x0 + pad, y0 + pad), label, font,
              _readable_ink(base, pal["accent"], pal["panel_ink"]))
        return y0 + pad + _font_size(font) + pad
    return y0 + pad


def _panel_slot(canvas, rect, client: ClientV4) -> None:
    pal = palette_v4(client)
    draw = canvas.draw
    x0, y0, x1, y1 = (int(value) for value in rect)
    if x1 <= x0 or y1 <= y0:
        return
    if client.palette == "gameboy":
        fill = _mix(pal["bg"], pal["panel"], 0.18)
        outline = _mix(pal["panel_ink"], pal["panel"], 0.30)
    else:
        fill = _mix(pal["panel"], pal["ink"], 0.10)
        outline = _mix(pal["frame"], pal["accent"], 0.25)
    if client.panel == "pixel":
        draw.rectangle((x0, y0, x1, y1), fill=(*fill, 255),
                       outline=(*outline, 255), width=1)
    else:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=max(1, int(client.cell * 0.12)),
                               fill=(*fill, 255), outline=(*outline, 255), width=1)


# --------------------------------------------------------------------------------------
# Board, frame and pieces
# --------------------------------------------------------------------------------------

def _cell_box(layout: LayoutV4, client: ClientV4, column: int, row: int):
    x0 = layout.board[0] + column * client.cell * client.aspect
    y0 = layout.board[3] - (row + 1) * client.cell / client.aspect
    return (x0, y0, x0 + client.cell * client.aspect, y0 + client.cell / client.aspect)


def _well_colour(client: ClientV4):
    pal = palette_v4(client)
    if client.palette == "paper":
        return _shade(pal["panel"], 0.94)
    if client.palette == "gameboy":
        return _shade(pal["bg"], 0.94)
    if client.palette == "pastel" or client.background == "light":
        return _mix(pal["bg"], (18, 22, 30), 0.80)
    return _shade(pal["bg"], 0.58)


def _draw_frame_base(canvas, layout: LayoutV4, client: ClientV4) -> None:
    if client.frame == "none" or client.frame == "thin":
        return
    pal = palette_v4(client)
    draw = canvas.draw
    x0, y0, x1, y1 = layout.board
    thickness = {"bezel": 10, "tv": 26, "plastic": 18}[client.frame]
    radius = max(2, int(client.cell * (0.35 if client.frame == "plastic" else 0.22)))
    outer = (x0 - thickness, y0 - thickness, x1 + thickness, y1 + thickness)
    fill = _rgb(pal["frame"])
    if client.frame == "plastic":
        fill = _mix(pal["frame"], (255, 255, 255), 0.22)
    draw.rounded_rectangle(outer, radius=radius, fill=(*fill, 255),
                           outline=(*_shade(fill, 0.62), 255), width=2)
    if client.frame in ("tv", "bezel"):
        inner = (x0 - thickness // 2, y0 - thickness // 2,
                 x1 + thickness // 2, y1 + thickness // 2)
        draw.rounded_rectangle(inner, radius=max(1, radius // 2),
                               fill=(*_shade(fill, 0.55), 255),
                               outline=(*_shade(fill, 0.35), 255), width=1)


def _draw_frame_trim(canvas, layout: LayoutV4, client: ClientV4) -> None:
    if client.frame == "none":
        return
    pal = palette_v4(client)
    draw = canvas.draw
    x0, y0, x1, y1 = layout.board
    if client.frame == "thin":
        draw.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1),
                       outline=(*_mix(pal["frame"], pal["ink"], 0.40), 255), width=2)
        return
    thickness = {"bezel": 10, "tv": 26, "plastic": 18}[client.frame]
    outer = (x0 - thickness, y0 - thickness, x1 + thickness, y1 + thickness)
    draw.rounded_rectangle(outer, radius=max(2, int(client.cell * 0.22)),
                           outline=(*_shade(pal["frame"], 1.45), 255), width=1)
    draw.line([(outer[0] + 2, outer[1] + 2), (outer[2] - 2, outer[1] + 2)],
              fill=(*_shade(pal["frame"], 1.75), 255), width=2)
    draw.line([(outer[0] + 2, outer[1] + 2), (outer[0] + 2, outer[3] - 2)],
              fill=(*_shade(pal["frame"], 1.55), 255), width=2)
    draw.line([(outer[0] + 2, outer[3] - 2), (outer[2] - 2, outer[3] - 2)],
              fill=(*_shade(pal["frame"], 0.55), 255), width=2)
    draw.line([(outer[2] - 2, outer[1] + 2), (outer[2] - 2, outer[3] - 2)],
              fill=(*_shade(pal["frame"], 0.65), 255), width=2)
    draw.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2),
                   outline=(*_shade(pal["frame"], 0.45), 255), width=2)
    if client.frame == "tv" and not client.players:
        label = "BLOCKS"
        font = _font(client.font, max(8, int(client.cell * 0.34)), bold=True)
        _text(draw, ((outer[0] + outer[2]) // 2, outer[3] - 16), label, font,
              (*_mix(pal["frame"], pal["ink"], 0.55), 255), anchor="ma")
    if client.frame == "plastic":
        for px, py in ((outer[0] + 7, outer[1] + 7), (outer[2] - 7, outer[1] + 7),
                       (outer[0] + 7, outer[3] - 7), (outer[2] - 7, outer[3] - 7)):
            draw.ellipse((px - 3, py - 3, px + 3, py + 3),
                         fill=(*_shade(pal["frame"], 0.65), 255),
                         outline=(*_shade(pal["frame"], 0.40), 255))


def _draw_board(canvas, layout: LayoutV4, client: ClientV4) -> None:
    pal = palette_v4(client)
    draw = canvas.draw
    x0, y0, x1, y1 = layout.board
    well = _well_colour(client)
    radius = 0 if client.panel == "pixel" else max(2, int(client.cell * 0.18))
    draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=(*well, 255))
    draw.line([(x0 + 1, y0 + 1), (x1 - 1, y0 + 1)], fill=(*_shade(well, 1.18), 255), width=2)
    draw.line([(x0 + 1, y0 + 1), (x0 + 1, y1 - 1)], fill=(*_shade(well, 1.12), 255), width=2)
    draw.line([(x0 + 1, y1 - 1), (x1 - 1, y1 - 1)], fill=(*_shade(well, 0.68), 255), width=2)
    draw.line([(x1 - 1, y0 + 1), (x1 - 1, y1 - 1)], fill=(*_shade(well, 0.76), 255), width=2)
    grid_colour = _mix(well, pal["ink"], 0.10 if client.background != "light" else 0.12)
    if client.palette == "gameboy":
        grid_colour = _mix(well, pal["ink"], 0.18)
    if client.grid == "lines":
        for column in range(11):
            x = x0 + column * client.cell * client.aspect
            draw.line([(x, y0), (x, y1)], fill=(*grid_colour, 255), width=1)
        for row in range(21):
            y = y1 - row * client.cell / client.aspect
            draw.line([(x0, y), (x1, y)], fill=(*grid_colour, 255), width=1)
    elif client.grid == "dots":
        for column in range(11):
            for row in range(21):
                x = x0 + column * client.cell * client.aspect
                y = y1 - row * client.cell / client.aspect
                draw.rectangle((x - 1, y - 1, x + 1, y + 1), fill=(*grid_colour, 255))
    if client.garbage or client.ui in ("battle", "console"):
        danger_y = y1 - 4 * client.cell / client.aspect
        for x in range(int(x0) + 4, int(x1) - 4, max(8, client.cell // 2)):
            draw.line([(x, danger_y), (x + max(4, client.cell // 3), danger_y)],
                      fill=(*_mix(well, (255, 70, 70), 0.78), 255), width=1)
    # A top spawn fade makes the well read as depth rather than a flat rectangle.
    fade_h = max(8, int(2 * client.cell / client.aspect))
    for y in range(fade_h):
        amount = 0.26 * (1 - y / max(1, fade_h - 1))
        draw.line([(x0 + 2, y0 + y), (x1 - 2, y0 + y)],
                  fill=(*_mix(well, (0, 0, 0), amount), 255))


def _draw_mino(canvas, box, colour, style: str, cell: int, *,
               active: bool = False, well=None) -> None:
    draw = canvas.draw
    x0, y0, x1, y1 = (int(round(value)) for value in box)
    inset = max(1, int(min(x1 - x0, y1 - y0) * 0.07))
    x0, y0, x1, y1 = x0 + inset, y0 + inset, x1 - inset, y1 - inset
    if x1 <= x0 or y1 <= y0:
        return
    if active:
        # Lift the active fill away from the well, not merely toward white: on the light
        # Game Boy/paper wells a brighter fill would reduce contrast.
        light_board = well is not None and (
            0.2126 * well[0] + 0.7152 * well[1] + 0.0722 * well[2]) > 150
        base = _shade(colour, 0.78 if light_board else 1.16)
    else:
        base = _rgb(colour)
    radius = 0 if style == "pixel" else max(1, int(min(x1 - x0, y1 - y0) * 0.18))
    if active:
        dx, dy = max(2, cell // 8), max(2, cell // 8)
        canvas.blend.rounded_rectangle((x0 + dx, y0 + dy, x1 + dx, y1 + dy),
                                       radius=radius, fill=(0, 0, 0, 120))
        # A dark halo plus a bright inner edge makes the floating piece separable against
        # both a bright same-colour stack and a dark well, not only against the board fill.
        canvas.blend.rounded_rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3),
                                       radius=radius + 2,
                                       outline=(0, 0, 0, 150), width=3)
        canvas.blend.rounded_rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1),
                                       radius=radius + 1,
                                       outline=(*_mix(base, (255, 255, 255), 0.85), 235),
                                       width=2)
        # The halo/shadow layer is behind the mino, not over it.  Without this flush the
        # alpha layer would be composited after the base fill and dim the active piece.
        canvas.flush()
    width, height = x1 - x0, y1 - y0
    if style == "flat":
        draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=(*base, 255),
                               outline=(*_shade(base, 0.78), 255), width=1)
    elif style == "bevel":
        draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=(*base, 255))
        draw.rounded_rectangle((x0, y0, x1, y0 + max(2, height // 5)), radius=radius,
                               fill=(*_shade(base, 1.30), 255))
        draw.rectangle((x0, y0, x0 + max(2, width // 5), y1 - max(2, height // 5)),
                       fill=(*_shade(base, 1.14), 255))
        draw.rectangle((x0 + max(2, width // 6), y1 - max(2, height // 5),
                        x1 - max(2, width // 6), y1), fill=(*_shade(base, 0.70), 255))
        draw.rectangle((x1 - max(2, width // 5), y0 + max(2, height // 6),
                        x1, y1 - max(2, height // 5)), fill=(*_shade(base, 0.80), 255))
        draw.rounded_rectangle((x0, y0, x1, y1), radius=radius,
                               outline=(*_shade(base, 0.55), 255), width=1)
    elif style == "glossy":
        strips = max(4, height // 3)
        for index in range(strips):
            mix = index / max(1, strips - 1)
            shade = 1.42 - 0.78 * mix
            top = y0 + int(height * index / strips)
            bottom = y0 + int(height * (index + 1) / strips) + 1
            draw.rectangle((x0, top, x1, min(y1, bottom)), fill=(*_shade(base, shade), 255))
        draw.rounded_rectangle((x0, y0, x1, y0 + max(2, height // 5)), radius=radius,
                               fill=(*_shade(base, 1.55), 255))
        draw.rounded_rectangle((x0, y0, x1, y1), radius=radius,
                               outline=(*_shade(base, 0.48), 255), width=1)
    elif style == "pixel":
        draw.rectangle((x0, y0, x1, y1), fill=(*base, 255),
                       outline=(*_shade(base, 0.55), 255), width=1)
        step = max(2, min(width, height) // 4)
        for iy in range(4):
            for ix in range(4):
                if (ix + iy) % 3 == 0:
                    left = min(x1 - 1, x0 + ix * step)
                    top = min(y1 - 1, y0 + iy * step)
                    right = min(x1, x0 + (ix + 1) * step - 1)
                    bottom = min(y1, y0 + (iy + 1) * step - 1)
                    if right > left and bottom > top:
                        draw.rectangle((left, top, right, bottom),
                                       fill=(*_shade(base, 1.25 if (ix + iy) % 2 else 0.78), 255))
    elif style == "outline":
        draw.rectangle((x0, y0, x1, y1), fill=(*_shade(base, 0.28), 255),
                       outline=(*_shade(base, 0.18), 255), width=1)
        draw.rectangle((x0 + max(2, width // 6), y0 + max(2, height // 6),
                        x1 - max(2, width // 6), y1 - max(2, height // 6)),
                       fill=(*base, 255))
        draw.rectangle((x0, y0, x1, y1), outline=(*_shade(base, 1.55), 255), width=2)
    elif style == "tile":
        draw.rectangle((x0, y0, x1, y1), fill=(*base, 255),
                       outline=(*_shade(base, 0.58), 255), width=1)
        draw.line([(x0 + width // 2, y0), (x0 + width // 2, y1)],
                  fill=(*_shade(base, 0.62), 255), width=1)
        draw.line([(x0, y0 + height // 2), (x1, y0 + height // 2)],
                  fill=(*_shade(base, 0.68), 255), width=1)
        draw.rectangle((x0, y0, x0 + width // 2, y0 + height // 2),
                       fill=(*_shade(base, 1.20), 255))
        draw.rectangle((x0 + width // 2, y0, x1, y0 + max(2, height // 6)),
                       fill=(*_shade(base, 1.38), 255))
    elif style == "sticker":
        draw.rounded_rectangle((x0, y0, x1, y1), radius=radius,
                               fill=(*_mix(base, (255, 255, 255), 0.65), 255))
        draw.rounded_rectangle((x0 + 2, y0 + 2, x1 - 1, y1 - 1), radius=max(1, radius - 1),
                               fill=(*base, 255), outline=(*_shade(base, 0.55), 255), width=1)
        draw.line([(x0 + 3, y0 + 3), (x1 - 3, y0 + 3)],
                  fill=(*_shade(base, 1.45), 255), width=1)
    else:
        draw.rectangle((x0, y0, x1, y1), fill=(*base, 255))
    if active:
        # Two rings: a dark outer ring and a bright inner ring.  Either one is visible against
        # any stack colour, including a white sticker on a white sticker.
        dark_width = max(2, cell // 8)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=radius,
                               outline=(0, 0, 0, 210), width=dark_width)
        inset = dark_width + 1
        if x1 - inset > x0 + inset and y1 - inset > y0 + inset:
            draw.rounded_rectangle((x0 + inset, y0 + inset, x1 - inset, y1 - inset),
                                   radius=max(1, radius - 1),
                                   outline=(*_mix(base, (255, 255, 255), 0.92), 255),
                                   width=max(1, cell // 12))


def _draw_garbage_cell(canvas, box, pal) -> None:
    draw = canvas.draw
    x0, y0, x1, y1 = (int(round(value)) for value in box)
    base = _rgb(pal["garbage"])
    draw.rectangle((x0, y0, x1, y1), fill=(*_shade(base, 0.78), 255),
                   outline=(*_shade(base, 0.45), 255), width=1)
    for offset in range(-int(y1 - y0), int(x1 - x0), max(4, int((x1 - x0) * 0.45))):
        draw.line([(x0, y1 - offset), (x0 + offset, y1)],
                  fill=(*_shade(base, 1.22), 255), width=1)
        draw.line([(x1 - offset, y0), (x1, y0 + offset)],
                  fill=(*_shade(base, 0.62), 255), width=1)


def _draw_locked(canvas, layout: LayoutV4, client: ClientV4, world) -> None:
    pal = palette_v4(client)
    for row in range(20):
        for column in range(10):
            piece = world.locked[row][column]
            if piece is None:
                continue
            box = _cell_box(layout, client, column, row)
            if piece == "G":
                _draw_garbage_cell(canvas, box, pal)
            else:
                _draw_mino(canvas, box, pal["pieces"][PIECES.index(piece)],
                           client.piece, client.cell)


def _draw_ghost(canvas, layout: LayoutV4, client: ClientV4, world) -> None:
    if client.ghost == "none":
        return
    pal = palette_v4(client)
    colour = _rgb(pal["pieces"][PIECES.index(world.ghost.piece)])
    well = _well_colour(client)
    light_board = (0.2126 * well[0] + 0.7152 * well[1] + 0.0722 * well[2]) > 150
    # The ghost must contrast with the well, not with a generic dark page: the paper client
    # has a light board, where a white-mixed ghost disappears.
    edge = _mix(colour, (0, 0, 0), 0.55) if light_board else _mix(colour, (255, 255, 255), 0.75)
    fill = _mix(colour, (0, 0, 0), 0.25) if light_board else _mix(colour, (255, 255, 255), 0.25)
    for column, row in world.ghost.cells:
        if not (0 <= row < 20 and 0 <= column < 10):
            continue
        x0, y0, x1, y1 = _cell_box(layout, client, column, row)
        if client.ghost == "alpha":
            # A high-alpha fill reads as a settled mino, especially on a dark well.  Keep the
            # edge authoritative and let the interior stay visibly translucent.
            canvas.blend.rounded_rectangle((x0, y0, x1, y1),
                                           radius=max(1, int(client.cell * 0.18)),
                                           fill=(*fill, 118), outline=(*edge, 255), width=2)
        elif client.ghost == "outline":
            canvas.blend.rounded_rectangle((x0 + 1, y0 + 1, x1 - 1, y1 - 1),
                                           radius=max(1, int(client.cell * 0.18)),
                                           outline=(*edge, 245),
                                           width=max(2, client.cell // 9))
        elif client.ghost == "dotted":
            step = max(3, client.cell // 4)
            dot = max(2, client.cell // 8)
            canvas.blend.rounded_rectangle((x0 + 1, y0 + 1, x1 - 1, y1 - 1),
                                           radius=max(1, int(client.cell * 0.18)),
                                           outline=(*edge, 220), width=1)
            for x in range(int(x0) + 2, int(x1) - 2, step):
                for y in range(int(y0) + 2, int(y1) - 2, step):
                    canvas.blend.rectangle((x, y, x + dot, y + dot),
                                           fill=(*edge, 240))
        elif client.ghost == "shadow":
            canvas.blend.rounded_rectangle((x0 + 2, y0 + 3, x1 + 2, y1 + 3),
                                           radius=max(1, int(client.cell * 0.18)),
                                           fill=(0, 0, 0, 170))
            canvas.blend.rounded_rectangle((x0 + 1, y0 + 1, x1 - 1, y1 - 1),
                                           radius=max(1, int(client.cell * 0.18)),
                                           outline=(*edge, 245),
                                           width=max(2, client.cell // 9))
    canvas.flush()


def _draw_active(canvas, layout: LayoutV4, client: ClientV4, world) -> None:
    pal = palette_v4(client)
    colour = pal["pieces"][PIECES.index(world.active.piece)]
    for column, row in world.active.cells:
        if 0 <= row < 20 and 0 <= column < 10:
            _draw_mino(canvas, _cell_box(layout, client, column, row), colour,
                       client.piece, client.cell, active=True, well=_well_colour(client))
    canvas.flush()


# --------------------------------------------------------------------------------------
# Panels and UI
# --------------------------------------------------------------------------------------

def _mini_icon(canvas, rect, piece: str, colour, client: ClientV4, icon: int) -> None:
    cells = rotated_shape(piece, 0)
    max_c = max(column for column, _ in cells)
    max_r = max(row for _, row in cells)
    width = (max_c + 1) * icon
    height = (max_r + 1) * icon
    x0 = rect[0] + (rect[2] - rect[0] - width) // 2
    y0 = rect[1] + (rect[3] - rect[1] - height) // 2
    for column, row in cells:
        box = (x0 + column * icon, y0 + (max_r - row) * icon,
               x0 + (column + 1) * icon, y0 + (max_r - row + 1) * icon)
        _draw_mino(canvas, box, colour, client.piece, icon)
    canvas.flush()


def _draw_hold(canvas, rect, client: ClientV4, world) -> None:
    if rect is None or not client.hold:
        return
    pal = palette_v4(client)
    top = _panel(canvas, rect, client, "HOLD")
    x0, y0, x1, y1 = rect
    slot = (x0 + 6, top + 2, x1 - 6, y1 - 6)
    _panel_slot(canvas, slot, client)
    if world.hold is None:
        draw = canvas.draw
        font = _font(client.font, max(8, int(client.cell * 0.34)))
        _text(draw, ((slot[0] + slot[2]) // 2, (slot[1] + slot[3]) // 2), "EMPTY",
              font, _readable_ink(pal["panel"], pal["panel_ink"], pal["accent"]), anchor="mm")
    else:
        _mini_icon(canvas, slot, world.hold, pal["pieces"][PIECES.index(world.hold)],
                   client, max(6, min(14, _icon(client.cell))))


def _draw_next(canvas, rect, client: ClientV4, world) -> None:
    if rect is None:
        return
    pal = palette_v4(client)
    top = _panel(canvas, rect, client, "NEXT")
    x0, y0, x1, y1 = rect
    count = min(client.queue_count, len(world.queue))
    if count <= 0 or y1 <= top:
        return
    if client.ui == "mobile":
        slot_w = max(1, (x1 - x0 - 12) // max(1, count))
        slot_h = y1 - top - 6
        for index in range(count):
            slot = (x0 + 6 + index * slot_w, top + 2,
                    min(x1 - 6, x0 + 6 + (index + 1) * slot_w - 2), y1 - 4)
            _panel_slot(canvas, slot, client)
            piece = world.queue[index]
            icon = max(6, min(_icon(client.cell), slot_w // 4, slot_h // 3))
            _mini_icon(canvas, slot, piece, pal["pieces"][PIECES.index(piece)], client, icon)
    else:
        slot_h = max(3 * _icon(client.cell) + 10, (y1 - top - 6) // max(1, count))
        for index in range(count):
            slot = (x0 + 6, top + index * slot_h, x1 - 6,
                    min(y1 - 4, top + (index + 1) * slot_h - 3))
            _panel_slot(canvas, slot, client)
            piece = world.queue[index]
            _mini_icon(canvas, slot, piece, pal["pieces"][PIECES.index(piece)], client,
                       max(6, min(14, _icon(client.cell))))


def _stat_values(seed: int) -> dict[str, str]:
    return {
        "score": f"{seed % 9_999_999:07d}",
        "level": f"{1 + (seed // 7) % 20:02d}",
        "lines": f"{(seed // 13) % 200:03d}",
        "time": f"{(seed // 17) % 600 // 60}:{(seed // 17) % 60:02d}",
        "combo": f"{(seed // 19) % 8}x",
    }


def _draw_stats(canvas, rect, client: ClientV4, seed: int) -> None:
    if rect is None or not client.stats:
        return
    pal = palette_v4(client)
    draw = canvas.draw
    top = _panel(canvas, rect, client, "STATS")
    x0, y0, x1, y1 = rect
    pad = max(6, int(client.cell * 0.22))
    row_h = max(14, (y1 - top - pad) // max(1, len(client.stats)))
    values = _stat_values(seed)
    scale = 1.22 if client.ui == "accessibility" else 1.0
    label_size = max(9, min(int(row_h * 0.48 * scale), int(client.cell * 0.62)))
    value_size = max(11, min(int(row_h * 0.68 * scale), int(client.cell * 0.90)))
    label_font = _font(client.font, label_size)
    value_font = _font(client.font, value_size, bold=True)
    panel_base = _mix(pal["panel"], pal["ink"], 0.07)
    label_colour = _readable_ink(panel_base, _mix(pal["panel_ink"], pal["panel"], 0.18),
                                 pal["panel_ink"])
    value_colour = _readable_ink(panel_base, pal["panel_ink"], pal["ink"])
    for index, stat in enumerate(client.stats):
        y = top + index * row_h
        if y + row_h > y1:
            break
        _text(draw, (x0 + pad, y), stat.upper(), label_font, label_colour)
        _text(draw, (x1 - pad, y), values[stat], value_font, value_colour, anchor="ra")
        if index < len(client.stats) - 1:
            draw.line([(x0 + pad, y + row_h - 2), (x1 - pad, y + row_h - 2)],
                      fill=(*_mix(pal["panel"], pal["frame"], 0.6), 255), width=1)


def _draw_logo(canvas, rect, client: ClientV4) -> None:
    if rect is None:
        return
    pal = palette_v4(client)
    draw = canvas.draw
    x0, y0, x1, y1 = rect
    _panel(canvas, rect, client, None)
    block = max(6, int(client.cell * 0.45))
    bx, by = x0 + 8, (y0 + y1) // 2 - block // 2
    for index, piece in enumerate(("I", "O", "T")):
        draw.rectangle((bx + index * (block + 3), by, bx + index * (block + 3) + block, by + block),
                       fill=(*_rgb(pal["pieces"][PIECES.index(piece)]), 255),
                       outline=(*_shade(pal["pieces"][PIECES.index(piece)], 0.7), 255))
    text_x = bx + 3 * (block + 3) + 8
    font = _font(client.font, max(13, int(client.cell * 0.72)), bold=True)
    _text(draw, (text_x, (y0 + y1) // 2), "BLOCKS", font, (*_rgb(pal["ink"]), 255), anchor="lm")
    if x1 - text_x > 180:
        sub = _font(client.font, max(8, int(client.cell * 0.32)))
        _text(draw, (x1 - 10, (y0 + y1) // 2), "GUIDELINE" if client.ui == "side" else "LIVE",
              sub, (*_mix(pal["ink"], pal["bg"], 0.35), 255), anchor="rm")


def _draw_garbage_meter(canvas, rect, client: ClientV4, seed: int) -> None:
    if rect is None:
        return
    pal = palette_v4(client)
    draw = canvas.draw
    x0, y0, x1, y1 = (int(value) for value in rect)
    draw.rounded_rectangle((x0, y0, x1, y1), radius=max(1, int(client.cell * 0.10)),
                           fill=(*_shade(pal["panel"], 0.65), 255),
                           outline=(*_rgb(pal["frame"]), 255), width=1)
    segments = 10
    height = y1 - y0 - 4
    seg_h = max(2, height // segments)
    filled = 4 + (seed // 11) % 5
    for index in range(segments):
        sy = y1 - 2 - (index + 1) * seg_h
        colour = (235, 70, 70) if index < 4 else ((245, 190, 50) if index < 6 else (70, 170, 100))
        if index < filled:
            draw.rectangle((x0 + 2, sy, x1 - 2, sy + seg_h - 1), fill=(*colour, 255))
    if x1 - x0 >= 28:
        font = _font(client.font, max(8, int(client.cell * 0.30)))
        _text(draw, ((x0 + x1) // 2, y1 + 4), "GARBAGE", font,
              (*_rgb(pal["ink"]), 255), anchor="ma")


def _draw_players(canvas, rects, client: ClientV4, seed: int) -> None:
    if not rects:
        return
    pal = palette_v4(client)
    draw = canvas.draw
    for index, rect in enumerate(rects):
        top = _panel(canvas, rect, client, f"P{index + 1}")
        x0, y0, x1, y1 = rect
        centre = ((x0 + x1) // 2, top + max(12, int(client.cell * 0.7)))
        radius = max(9, int(client.cell * 0.45))
        draw.ellipse((centre[0] - radius, centre[1] - radius,
                      centre[0] + radius, centre[1] + radius),
                     fill=(*_mix(pal["panel"], pal["accent"], 0.35), 255),
                     outline=(*_rgb(pal["frame"]), 255), width=1)
        font = _font(client.font, max(8, int(client.cell * 0.32)))
        _text(draw, (centre[0], centre[1]), f"P{index + 1}", font,
              (*_rgb(pal["panel_ink"]), 255), anchor="mm")
        lines = 12 + (seed // (7 + index)) % 80
        ko = (seed // (11 + index)) % 4
        row = y1 - max(18, int(client.cell * 0.65))
        _text(draw, (x0 + 7, row), f"LINES {lines}", font,
              _readable_ink(pal["panel"], pal["panel_ink"], pal["ink"]))
        _text(draw, (x1 - 7, row), f"KO {ko}", font,
              _readable_ink(pal["panel"], pal["panel_ink"], pal["ink"]), anchor="ra")


def _draw_touch(canvas, buttons, client: ClientV4) -> None:
    if not buttons:
        return
    pal = palette_v4(client)
    draw = canvas.draw
    for kind, rect in buttons:
        x0, y0, x1, y1 = rect
        draw.rounded_rectangle(rect, radius=max(6, int(client.cell * 0.55)),
                               fill=(*_mix(pal["panel"], pal["bg"], 0.18), 255),
                               outline=(*_mix(pal["accent"], pal["panel"], 0.25), 255), width=2)
        label = {"left": "<", "right": ">", "down": "v", "rotate": "R",
                 "drop": "DROP", "hold": "HOLD"}[kind]
        font = _font(client.font, max(10, int(client.cell * 0.48)), bold=True)
        _text(draw, ((x0 + x1) // 2, (y0 + y1) // 2), label, font,
              (*_rgb(pal["panel_ink"]), 255), anchor="mm")


def _draw_webcam(canvas, rect, client: ClientV4) -> None:
    if rect is None:
        return
    pal = palette_v4(client)
    draw = canvas.draw
    x0, y0, x1, y1 = rect
    draw.rounded_rectangle(rect, radius=max(4, int(client.cell * 0.35)),
                           fill=(*_mix(pal["bg"], (0, 0, 0), 0.35), 255),
                           outline=(*_mix(pal["accent"], pal["bg"], 0.25), 255), width=2)
    draw.ellipse((x0 + 8, y0 + 8, x0 + 18, y0 + 18), fill=(235, 50, 60, 255))
    font = _font(client.font, max(8, int(client.cell * 0.30)), bold=True)
    _text(draw, (x0 + 24, y0 + 8), "LIVE", font, (255, 230, 230, 255))
    head = ((x0 + x1) // 2, y0 + int((y1 - y0) * 0.42))
    radius = max(8, int((y1 - y0) * 0.16))
    draw.ellipse((head[0] - radius, head[1] - radius, head[0] + radius, head[1] + radius),
                 fill=(*_mix(pal["bg"], pal["ink"], 0.25), 255))
    draw.pieslice((head[0] - radius * 2, head[1] + radius // 2,
                   head[0] + radius * 2, head[1] + radius * 4),
                  180, 360, fill=(*_mix(pal["bg"], pal["ink"], 0.20), 255))


def _draw_chat(canvas, rect, client: ClientV4) -> None:
    if rect is None:
        return
    pal = palette_v4(client)
    top = _panel(canvas, rect, client, "CHAT")
    draw = canvas.draw
    x0, y0, x1, y1 = rect
    font = _font(client.font, max(10, int(client.cell * 0.48)))
    lines = ("gg", "nice stack", "clutch hold", "one more", "lag?", "wp",
             "t-spin!", "go again")
    for index, line in enumerate(lines):
        y = top + index * max(22, int(client.cell * 1.1))
        if y > y1 - 8:
            break
        _text(draw, (x0 + 7, y), line, font, (*_rgb(pal["panel_ink"]), 255))


def _draw_ad(canvas, rect, client: ClientV4) -> None:
    if rect is None:
        return
    draw = canvas.draw
    x0, y0, x1, y1 = rect
    draw.rounded_rectangle(rect, radius=max(2, int(client.cell * 0.16)),
                           fill=(250, 208, 48, 255), outline=(120, 90, 10, 255), width=1)
    font = _fit_font(draw, "PLAY NOW", client.font, max(9, int(client.cell * 0.38)),
                     x1 - x0 - 12, bold=True)
    _text(draw, ((x0 + x1) // 2, (y0 + y1) // 2), "PLAY NOW", font, (32, 24, 0, 255), anchor="mm")


def _draw_handheld_chrome(canvas, layout: LayoutV4, client: ClientV4) -> None:
    if client.ui != "handheld":
        return
    pal = palette_v4(client)
    draw = canvas.draw
    screen = (28, 16, 452, 436)
    draw.rounded_rectangle(screen, radius=8, outline=(*_shade(pal["frame"], 0.55), 255),
                           width=2)
    # The right half of the screen is deliberately a battery/speaker strip: it keeps the
    # layout from reading as a board floating in an empty green slab.
    grille = (250, 222, 430, 372)
    draw.rounded_rectangle(grille, radius=6, fill=(*_shade(pal["panel"], 0.62), 255),
                           outline=(*_shade(pal["frame"], 0.55), 255), width=1)
    for y in range(grille[1] + 12, grille[3] - 6, 12):
        draw.line([(grille[0] + 10, y), (grille[2] - 10, y)],
                  fill=(*_shade(pal["frame"], 0.72), 255), width=2)
    battery = (268, 190, 412, 210)
    draw.rounded_rectangle(battery, radius=3, fill=(*_shade(pal["panel"], 0.55), 255),
                           outline=(*_rgb(pal["accent"]), 255), width=1)
    for index in range(3):
        draw.rectangle((battery[0] + 5 + index * 9, battery[1] + 4,
                        battery[0] + 11 + index * 9, battery[3] - 4),
                       fill=(*_rgb(pal["accent"]), 255))
    font = _font(client.font, 10, bold=True)
    _text(draw, (battery[2] - 5, battery[1] + 10), "BATTERY", font,
          (*_rgb(pal["panel_ink"]), 255), anchor="rm")
    draw.ellipse((438, 406, 446, 414), fill=(220, 50, 50, 255))
    _text(draw, (30, 420), "DOT MATRIX", font,
          _readable_ink(pal["bg"], pal["panel_ink"], pal["ink"]))
    # Controls live on the shell below the screen, where a handheld's controls actually are.
    # A flat panel shade disappears on the mono body, so lift it toward the panel ink just
    # enough to separate the D-pad and buttons while keeping a dark control face.
    control = _mix(pal["panel"], pal["panel_ink"], 0.22)
    control_edge = _mix(control, pal["panel_ink"], 0.30)
    control_ink = _readable_ink(control, pal["panel_ink"], pal["ink"])
    centre = (68, 468)
    draw.rectangle((centre[0] - 7, centre[1] - 30, centre[0] + 7, centre[1] + 30),
                   fill=(*control, 255), outline=(*control_edge, 255), width=2)
    draw.rectangle((centre[0] - 30, centre[1] - 7, centre[0] + 30, centre[1] + 7),
                   fill=(*control, 255), outline=(*control_edge, 255), width=2)
    for label, button in (("B", (350, 480)), ("A", (400, 452))):
        radius = 15
        draw.ellipse((button[0] - radius, button[1] - radius,
                      button[0] + radius, button[1] + radius),
                     fill=(*_mix(control, pal["accent"], 0.18), 255),
                     outline=(*control_edge, 255), width=2)
        _text(draw, button, label, font, control_ink, anchor="mm")


def _draw_mobile_chrome(canvas, layout: LayoutV4, client: ClientV4) -> None:
    if client.ui != "mobile":
        return
    pal = palette_v4(client)
    draw = canvas.draw
    width = layout.canvas[0]
    bar = _mix(pal["bg"], (0, 0, 0), 0.16)
    draw.rectangle((0, 0, width, 14), fill=(*bar, 255))
    font = _font(client.font, max(8, int(client.cell * 0.30)), bold=True)
    ink = _rgb(pal["ink"])
    _text(draw, (8, 1), "9:41", font, (*ink, 255))
    draw.rectangle((width - 34, 4, width - 10, 11), outline=(*ink, 255), width=1)
    draw.rectangle((width - 32, 6, width - 16, 9), fill=(*ink, 255))
    draw.rectangle((width - 9, 6, width - 7, 9), fill=(*ink, 255))
    for index in range(3):
        draw.rectangle((width - 58 + index * 5, 10 - index * 2, width - 55 + index * 5, 11),
                       fill=(*ink, 255))


def _draw_stream_chrome(canvas, layout: LayoutV4, client: ClientV4) -> None:
    if client.ui != "stream":
        return
    pal = palette_v4(client)
    draw = canvas.draw
    alert = (1010, 88, 1240, 168)
    draw.rounded_rectangle(alert, radius=8, fill=(*_mix(pal["panel"], pal["accent"], 0.16), 255),
                           outline=(*_rgb(pal["accent"]), 255), width=2)
    title_font = _font(client.font, max(10, int(client.cell * 0.38)), bold=True)
    body_font = _font(client.font, max(9, int(client.cell * 0.34)))
    _text(draw, (alert[0] + 10, alert[1] + 9), "NEW FOLLOWER", title_font,
          (*_rgb(pal["accent"]), 255))
    _text(draw, (alert[0] + 10, alert[1] + 34), "thanks for the sub", body_font,
          (*_rgb(pal["panel_ink"]), 255))
    _text(draw, (alert[0] + 10, alert[1] + 56), "+250 bits", body_font,
          (*_mix(pal["panel_ink"], pal["panel"], 0.30), 255))
    _text(draw, (1240, 184), "2.4K WATCHING", body_font,
          (*_mix(pal["panel_ink"], pal["bg"], 0.35), 255), anchor="ra")


def _draw_console_chrome(canvas, layout: LayoutV4, client: ClientV4) -> None:
    """Fill the console cabinet's side slabs with the controls a real set would have."""
    if client.ui != "console":
        return
    pal = palette_v4(client)
    draw = canvas.draw
    width, height = canvas.image.size
    draw.rounded_rectangle((8, 8, width - 8, height - 8), radius=18,
                           outline=(*_mix(pal["frame"], pal["accent"], 0.35), 255), width=3)
    for rect, title in (((34, 110, 200, 660), "STEREO"), ((900, 110, 1066, 660), "VOLUME")):
        x0, y0, x1, y1 = rect
        draw.rounded_rectangle(rect, radius=10, fill=(*_shade(pal["panel"], 0.82), 255),
                               outline=(*_mix(pal["frame"], pal["accent"], 0.30), 255), width=2)
        font = _font(client.font, 10, bold=True)
        _text(draw, ((x0 + x1) // 2, y0 + 12), title, font,
              _readable_ink(_shade(pal["panel"], 0.82), pal["accent"], pal["panel_ink"]),
              anchor="ma")
        for y in range(y0 + 50, y1 - 50, 13):
            draw.line([(x0 + 14, y), (x1 - 14, y)],
                      fill=(*_shade(pal["frame"], 0.70), 255), width=2)
    draw.ellipse((76, 606, 102, 632), fill=(*_shade(pal["panel"], 0.65), 255),
                 outline=(*_rgb(pal["accent"]), 255), width=1)
    _text(draw, (116, 619), "POWER", _font(client.font, 10, bold=True),
          _readable_ink(_shade(pal["panel"], 0.82), pal["panel_ink"], pal["accent"]), anchor="lm")
    draw.ellipse((964, 570, 1004, 610), fill=(*_shade(pal["panel"], 0.65), 255),
                 outline=(*_rgb(pal["accent"]), 255), width=2)
    draw.line([(984, 574), (984, 586)], fill=(*_rgb(pal["panel_ink"]), 255), width=3)
    _text(draw, (984, 620), "CH 03", _font(client.font, 10, bold=True),
          _readable_ink(_shade(pal["panel"], 0.82), pal["panel_ink"], pal["accent"]),
          anchor="ma")
    if not client.hold:
        badge = (230, 110, 380, 180)
        draw.rounded_rectangle(badge, radius=6, fill=(*_shade(pal["panel"], 0.86), 255),
                               outline=(*_mix(pal["frame"], pal["accent"], 0.30), 255), width=1)
        _text(draw, (305, 132), "MONO", _font(client.font, 12, bold=True),
              _readable_ink(_shade(pal["panel"], 0.86), pal["panel_ink"], pal["accent"]),
              anchor="mm")
        _text(draw, (305, 158), "60 Hz", _font(client.font, 10),
              _readable_ink(_shade(pal["panel"], 0.86), pal["accent"], pal["panel_ink"]),
              anchor="mm")


def _draw_arcade_chrome(canvas, layout: LayoutV4, client: ClientV4, seed: int) -> None:
    if client.ui != "arcade":
        return
    pal = palette_v4(client)
    draw = canvas.draw
    panels = (
        ((18, 300, 240, 660), "PLAY", "1UP"),
        ((556, 460, 780, 660), "VS", "2UP"),
    )
    for rect, title, subtitle in panels:
        draw.rounded_rectangle(rect, radius=10, fill=(*_mix(pal["panel"], pal["bg"], 0.10), 255),
                               outline=(*_rgb(pal["accent"]), 255), width=2)
        draw.rounded_rectangle((rect[0] + 6, rect[1] + 6, rect[2] - 6, rect[3] - 6),
                               radius=8, outline=(*_mix(pal["accent"], pal["panel"], 0.45), 255),
                               width=1)
        for y in range(rect[1] + 22, rect[3] - 40, 28):
            draw.line([(rect[0] + 12, y), (rect[2] - 12, y)],
                      fill=(*_mix(pal["panel"], pal["accent"], 0.16), 255), width=2)
        title_font = _font(client.font, max(16, client.cell), bold=True)
        _text(draw, ((rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2), title,
              title_font, (*_rgb(pal["accent"]), 255), anchor="mm")
        sub_font = _font(client.font, max(9, client.cell // 2), bold=True)
        _text(draw, ((rect[0] + rect[2]) // 2, rect[3] - 22), subtitle,
              sub_font, (*_mix(pal["panel_ink"], pal["panel"], 0.30), 255), anchor="mm")
    deck = (40, 700, 760, 860)
    draw.rounded_rectangle(deck, radius=12, fill=(*_mix(pal["panel"], pal["bg"], 0.18), 255),
                           outline=(*_rgb(pal["accent"]), 255), width=2)
    draw.ellipse((150, 770, 210, 830), fill=(*_mix(pal["panel"], (0, 0, 0), 0.35), 255),
                 outline=(*_rgb(pal["accent"]), 255), width=2)
    draw.line([(180, 770), (180, 742)], fill=(*_rgb(pal["panel_ink"]), 255), width=7)
    draw.ellipse((162, 732, 198, 768), fill=(*_mix(pal["accent"], (255, 255, 255), 0.25), 255),
                 outline=(*_shade(pal["accent"], 0.55), 255), width=2)
    for index, piece in enumerate(("I", "O", "T", "S")):
        cx = 480 + index * 60
        cy = 790
        colour = pal["pieces"][PIECES.index(piece)]
        draw.ellipse((cx - 18, cy - 18, cx + 18, cy + 18), fill=(*_rgb(colour), 255),
                     outline=(*_shade(colour, 0.50), 255), width=2)
        draw.ellipse((cx - 12, cy - 14, cx + 4, cy + 2),
                     fill=(*_shade(colour, 1.40), 255))
    font = _font(client.font, max(10, client.cell // 2), bold=True)
    _text(draw, (76, 716), "1UP", font, (*_rgb(pal["accent"]), 255))
    _text(draw, (724, 716), "CREDIT 1", font, (*_rgb(pal["accent"]), 255), anchor="ra")
    draw.rectangle((660, 812, 724, 840), fill=(*_mix(pal["panel"], (0, 0, 0), 0.25), 255),
                   outline=(*_rgb(pal["accent"]), 255), width=1)
    _text(draw, (692, 826), "COIN", _font(client.font, 9, bold=True),
          (*_mix(pal["panel_ink"], pal["panel"], 0.25), 255), anchor="mm")
    _ = seed


# --------------------------------------------------------------------------------------
# Effects and geometry
# --------------------------------------------------------------------------------------

def _noise_image(size, rng: random.Random, sigma: float = 0.0) -> Image.Image:
    width, height = size
    image = Image.frombytes("L", size, rng.randbytes(width * height))
    return image.filter(ImageFilter.GaussianBlur(sigma)) if sigma else image


def _effects(image: Image.Image, client: ClientV4, rng: random.Random) -> Image.Image:
    width, height = image.size
    if "bloom" in client.effects:
        image = Image.blend(image, image.filter(ImageFilter.GaussianBlur(2.2)), 0.16)
    if "aberration" in client.effects:
        red, green, blue = image.convert("RGB").split()
        red = red.transform(image.size, Image.Transform.AFFINE, (1, 0, 1.2, 0, 1, 0))
        blue = blue.transform(image.size, Image.Transform.AFFINE, (1, 0, -1.2, 0, 1, 0))
        image = Image.merge("RGB", (red, green, blue)).convert("RGBA")
    if "scanlines" in client.effects:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for y in range(0, height, 3):
            draw.line([(0, y), (width, y)], fill=(0, 0, 0, 28))
        image.alpha_composite(overlay)
    if "vignette" in client.effects:
        mask = Image.radial_gradient("L").resize((width, height))
        dark = Image.new("RGBA", image.size, (0, 0, 0, 70))
        image.paste(dark, (0, 0), mask)
    if "grain" in client.effects:
        noise = _noise_image(image.size, rng).convert("RGBA")
        noise.putalpha(14)
        image.alpha_composite(noise)
    return image


def _find_coefficients(destination, source):
    matrix, result = [], []
    for (x, y), (u, v) in zip(destination, source):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        result.append(u)
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        result.append(v)
    size = 8
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(matrix[row][column]))
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        result[column], result[pivot] = result[pivot], result[column]
        divisor = matrix[column][column] or 1e-9
        for index in range(column, size):
            matrix[column][index] /= divisor
        result[column] /= divisor
        for row in range(size):
            if row == column:
                continue
            factor = matrix[row][column]
            if factor:
                for index in range(column, size):
                    matrix[row][index] -= factor * matrix[column][index]
                result[row] -= factor * result[column]
    return result


def _perspective(image: Image.Image, degrees: float, fill=(0, 0, 0, 0)) -> Image.Image:
    width, height = image.size
    inset = width * math.tan(math.radians(degrees)) / 5
    destination = [(0, 0), (width, 0), (width, height), (0, height)]
    source = [(inset, 0), (width - inset, 0), (width, height), (0, height)]
    coefficients = _find_coefficients(destination, source)
    return image.transform((width, height), Image.Transform.PERSPECTIVE, coefficients,
                           resample=Image.Resampling.BICUBIC, fillcolor=fill)


def _rotate(image: Image.Image, degrees: float, fill=(0, 0, 0, 0)):
    if not degrees:
        return image, lambda point: point
    width, height = image.size
    radians = math.radians(degrees)
    cosine, sine = math.cos(radians), math.sin(radians)

    def forward(point):
        x, y = point[0] - (width - 1) / 2, point[1] - (height - 1) / 2
        return (cosine * x - sine * y, sine * x + cosine * y)

    corners = [forward(point) for point in ((0, 0), (width, 0), (0, height), (width, height))]
    min_x = min(point[0] for point in corners)
    min_y = min(point[1] for point in corners)
    out_w = int(math.ceil(max(point[0] for point in corners) - min_x)) + 1
    out_h = int(math.ceil(max(point[1] for point in corners) - min_y)) + 1
    centre_in = ((width - 1) / 2, (height - 1) / 2)
    offset_x, offset_y = -min_x + 1, -min_y + 1

    def to_output(point):
        x, y = point[0] - centre_in[0], point[1] - centre_in[1]
        return (cosine * x - sine * y + offset_x, sine * x + cosine * y + offset_y)

    a, b, d, e = cosine, sine, -sine, cosine
    c = centre_in[0] - (a * offset_x + b * offset_y)
    f = centre_in[1] - (d * offset_x + e * offset_y)
    rotated = image.transform((out_w, out_h), Image.Transform.AFFINE, (a, b, c, d, e, f),
                              resample=Image.Resampling.BICUBIC, fillcolor=fill)
    return rotated, to_output


class _Canvas:
    def __init__(self, image: Image.Image):
        self.image = image
        self.draw = ImageDraw.Draw(image)
        self.overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        self.blend = ImageDraw.Draw(self.overlay)

    def flush(self) -> None:
        self.image.alpha_composite(self.overlay)
        self.overlay = Image.new("RGBA", self.image.size, (0, 0, 0, 0))
        self.blend = ImageDraw.Draw(self.overlay)


# --------------------------------------------------------------------------------------
# Render
# --------------------------------------------------------------------------------------

def _photometric(image: Image.Image, gamma: float, contrast: float) -> Image.Image:
    """The declared continuous gamma/contrast capture layer.

    A pointwise monotone map cannot make two distinct declared inks equal, so the identifiability
    block computed from the resolved palette stays exact under it.
    """
    table = []
    for value in range(256):
        scaled = max(0.0, min(1.0, (value / 255.0 - 0.5) * contrast + 0.5))
        table.append(max(0, min(255, int(round((scaled ** gamma) * 255)))))
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image.point(table * 3).convert("RGBA")


def _cropped_components(layout: LayoutV4, limit: int) -> list[str]:
    """Declared panels the capture crop removes, so coverage and labels cannot claim them."""
    cut = []

    def outside(rect) -> bool:
        return rect is not None and rect[2] > limit

    for name, rect in (("next", layout.next), ("hold", layout.hold), ("stats", layout.stats),
                       ("logo", layout.logo), ("garbage_meter", layout.garbage),
                       ("webcam", layout.webcam), ("chat", layout.chat),
                       ("ad_banner", layout.ad)):
        if outside(rect):
            cut.append(name)
    if any(outside(rect) for rect in layout.players):
        cut.append("players")
    if any(outside(rect) for _, rect in layout.touch):
        cut.extend(("touch_controls", "buttons"))
    return cut


def declared_effective_cell(client: ClientV4) -> float:
    """The effective cell in saved-capture pixels, computed from geometry without drawing."""
    return client.cell * _final_scale(_layout(client), client)


def render_case_v4(world, client: ClientV4, seed: int) -> RenderedV4:
    global _TEXT_FLOOR, _TEXT_CAPTURE
    rng = random.Random(seed)
    layout = _layout(client)
    _TEXT_FLOOR = max(8, int(math.ceil(MIN_TEXT_PX / _final_scale(layout, client))))
    _TEXT_CAPTURE = []
    image = _background(client, layout.canvas, rng)
    canvas = _Canvas(image)
    pal = palette_v4(client)
    aliases = set(ink_aliases_v4(client))

    _draw_frame_base(canvas, layout, client)
    _draw_handheld_chrome(canvas, layout, client)
    _draw_board(canvas, layout, client)
    _draw_locked(canvas, layout, client, world)
    _draw_ghost(canvas, layout, client, world)
    _draw_active(canvas, layout, client, world)
    _draw_frame_trim(canvas, layout, client)

    _draw_mobile_chrome(canvas, layout, client)
    _draw_logo(canvas, layout.logo, client)
    _draw_hold(canvas, layout.hold, client, world)
    _draw_next(canvas, layout.next, client, world)
    _draw_stats(canvas, layout.stats, client, seed)
    _draw_garbage_meter(canvas, layout.garbage, client, seed)
    _draw_players(canvas, layout.players, client, seed)
    _draw_touch(canvas, layout.touch, client)
    _draw_webcam(canvas, layout.webcam, client)
    _draw_chat(canvas, layout.chat, client)
    _draw_ad(canvas, layout.ad, client)
    _draw_stream_chrome(canvas, layout, client)
    _draw_console_chrome(canvas, layout, client)
    _draw_arcade_chrome(canvas, layout, client, seed)
    canvas.flush()

    # Coverage is measured after all declared overlays exist and before any capture transform.
    cover = [[0.0] * 10 for _ in range(20)]
    if not client.perspective:
        origin = layout.lattice.origin
        u, v = layout.lattice.u, layout.lattice.v
        for row in range(20):
            for column in range(10):
                hits = 0
                for a in range(5):
                    for b in range(5):
                        px = origin[0] + (column + 0.1 + 0.2 * a) * u[0] + \
                            (row + 0.1 + 0.2 * b) * v[0]
                        py = origin[1] + (column + 0.1 + 0.2 * a) * u[1] + \
                            (row + 0.1 + 0.2 * b) * v[1]
                        if any(alpha >= 200 and x0 <= px <= x2 and y0 <= py <= y2
                               for x0, y0, x2, y2, alpha in layout.overlays):
                            hits += 1
                cover[row][column] = hits / 25

    image = _effects(image, client, rng)
    if client.gamma != 1.0 or client.contrast != 1.0:
        image = _photometric(image, client.gamma, client.contrast)
    # One crop declaration serves both axes: the committed boolean edge crop and the continuous
    # margin crop.  Neutral values reproduce the committed v4 pipeline exactly.
    limit = image.size[0]
    if client.crop:
        limit = min(limit, layout.board[2] + max(12, client.cell))
    if client.crop_fraction > 0.0:
        limit = min(limit, max(1, int(round(image.size[0] * (1.0 - client.crop_fraction)))))
    crop = None
    cropped_components = []
    if limit < image.size[0]:
        crop = (0, 0, limit, image.size[1])
        image = image.crop(crop)
        cropped_components = _cropped_components(layout, limit)
    if client.perspective:
        image = _perspective(image, client.perspective, (*_rgb(pal["bg"]), 255))
    image, to_output = _rotate(image, client.rotate, (*_rgb(pal["bg"]), 255))

    origin = to_output(layout.lattice.origin)
    u_end = to_output((layout.lattice.origin[0] + layout.lattice.u[0],
                       layout.lattice.origin[1] + layout.lattice.u[1]))
    v_end = to_output((layout.lattice.origin[0] + layout.lattice.v[0],
                       layout.lattice.origin[1] + layout.lattice.v[1]))
    u = (u_end[0] - origin[0], u_end[1] - origin[1])
    v = (v_end[0] - origin[0], v_end[1] - origin[1])
    if crop is not None:
        origin = (origin[0] - crop[0], origin[1] - crop[1])
    final_lattice = Lattice(origin, u, v)

    if client.blur:
        image = image.filter(ImageFilter.GaussianBlur(client.blur))
    if client.noise:
        noise = _noise_image(image.size, rng).convert("RGB")
        image = Image.blend(image.convert("RGB"), noise, min(0.35, client.noise * 6)).convert("RGBA")
    if client.jpeg:
        buffer = BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=client.jpeg)
        image = Image.open(BytesIO(buffer.getvalue())).convert("RGBA")

    text_runs = tuple(_TEXT_CAPTURE or ())
    _TEXT_CAPTURE = None
    source_canvas = list(image.size)
    scale = client.capture / max(1, max(image.size))
    if abs(scale - 1.0) > 1e-9:
        image = image.resize((max(1, int(round(image.width * scale))),
                              max(1, int(round(image.height * scale)))),
                             Image.Resampling.LANCZOS)
        final_lattice = final_lattice.transformed(scale, scale)
    resample = ("downsample" if scale < 1.0 - 1e-9 else
                "upsample" if scale > 1.0 + 1e-9 else "identity")

    unknown_alias = unknown_type_cover = unknown_cover = unknown_geometry = 0
    rows = []
    for row in range(20):
        cells = []
        for column in range(10):
            piece = world.locked[row][column]
            if client.perspective:
                unknown_geometry += 1
                cells.append(Cell(None, visibility="hidden"))
                continue
            if piece is None:
                if cover[row][column] >= OCCUPANCY_COVER_LIMIT:
                    unknown_cover += 1
                    cells.append(Cell(None, visibility="hidden"))
                else:
                    cells.append(Cell(False))
                continue
            if cover[row][column] >= OCCUPANCY_COVER_LIMIT:
                unknown_cover += 1
                cells.append(Cell(None, visibility="hidden"))
                continue
            if piece == "G":
                cells.append(Cell(True, "G"))
                continue
            semantic = piece
            if piece in aliases:
                semantic = None
                unknown_alias += 1
            elif cover[row][column] > TYPE_COVER_LIMIT:
                semantic = None
                unknown_type_cover += 1
            cells.append(Cell(True, semantic))
        rows.append(tuple(cells))
    board = None if client.perspective else Board(tuple(rows), final_lattice)

    def visible(layer):
        if client.perspective:
            return False
        if not all(0 <= row < 20 and 0 <= column < 10 for column, row in layer.cells):
            return False
        return all(cover[row][column] < OCCUPANCY_COVER_LIMIT for column, row in layer.cells)

    active = (FallingPiece("observed", world.active.piece, world.active.cells)
              if visible(world.active) else FallingPiece("unknown"))
    ghost = (FallingPiece("observed", world.ghost.piece, world.ghost.cells)
             if visible(world.ghost) and client.ghost != "none" else FallingPiece("unknown"))

    # A crop that removes the next panel removes the evidence for the queue: the state may not
    # claim a component the saved image no longer shows (DIRECTION section 1, condition 3).
    queue_cropped = "next" in cropped_components
    queue_items = []
    for piece in world.queue[:client.queue_count]:
        if client.perspective or queue_cropped or piece in aliases:
            queue_items.append(Icon("unknown"))
        else:
            queue_items.append(Icon("observed", piece))
    queue = Queue(tuple(queue_items), visibility="cropped" if queue_cropped else "visible",
                  end_observed=not queue_cropped,
                  start_observed=False if queue_cropped else True)

    if not client.hold:
        hold = Icon("absent")
    elif "hold" in cropped_components:
        hold = Icon("unknown")
    elif world.hold is None:
        hold = Icon("empty")
    elif client.perspective or world.hold in aliases:
        hold = Icon("unknown")
    else:
        hold = Icon("observed", world.hold)

    accepted = (
        board is not None
        and all(cell.occupied is not None for row in rows for cell in row)
        and active.status == "observed"
        and ghost.status in ("observed", "absent")
        and hold.status in ("observed", "empty", "absent")
        and queue.visibility == "visible"
        and all(item.status == "observed" for item in queue.items)
    )

    state = VisionState(
        board=board, active=active, ghost=ghost, queue=queue, hold=hold,
        decision="accepted" if accepted else "needs_review", producer="corpus-v4",
    )
    meta = {
        "client": client.name, "family": client.family, "held_out": client.held_out,
        "ui": client.ui, "palette": client.palette, "piece": client.piece,
        "ghost": client.ghost, "grid": client.grid, "frame": client.frame,
        "panel": client.panel, "font": client.font, "effects": list(client.effects),
        "background": client.background, "queue_count": client.queue_count,
        "hold": client.hold, "stats": list(client.stats), "touch": client.touch,
        "webcam": client.webcam, "chat": client.chat, "ad": client.ad,
        "garbage": client.garbage, "players": client.players,
        "rotation": client.rotate, "rotate": client.rotate, "aspect": client.aspect,
        "perspective": client.perspective, "blur": client.blur, "noise": client.noise,
        "jpeg": client.jpeg, "crop": client.crop,
        "gamma": client.gamma, "contrast": client.contrast,
        "crop_fraction": client.crop_fraction,
        "capture_crop": list(crop) if crop is not None else None,
        "cropped_components": list(cropped_components),
        "source_cell": client.cell, "effective_cell": client.cell * scale,
        "canvas": list(image.size), "capture": client.capture,
        "source_canvas": source_canvas, "resample": resample,
        "resample_scale": scale, "text_scale": scale,
        "text_runs": [dict(run) for run in text_runs],
        "layout": {
            "canvas": list(layout.canvas), "board": list(layout.board),
            "lattice": {"origin": list(layout.lattice.origin),
                        "u": list(layout.lattice.u), "v": list(layout.lattice.v)},
            "hold": list(layout.hold) if layout.hold else None,
            "next": list(layout.next) if layout.next else None,
            "stats": list(layout.stats) if layout.stats else None,
            "logo": list(layout.logo) if layout.logo else None,
            "garbage": list(layout.garbage) if layout.garbage else None,
            "players": [list(rect) for rect in layout.players],
            "touch": [[kind, list(rect)] for kind, rect in layout.touch],
            "webcam": list(layout.webcam) if layout.webcam else None,
            "chat": list(layout.chat) if layout.chat else None,
            "ad": list(layout.ad) if layout.ad else None,
            "overlays": [list(rect) for rect in layout.overlays],
        },
        "type_known_cells": sum(1 for row in rows for cell in row
                                if cell.occupied and cell.semantic not in (None, "G")),
        "type_unknown_alias": unknown_alias,
        "type_unknown_cover": unknown_type_cover,
        "occupancy_unknown": unknown_cover + unknown_geometry,
        "cells_occluded": sum(1 for row_cover in cover for value in row_cover if value > 0),
        "max_cell_cover": max((max(row_cover) for row_cover in cover), default=0.0),
        "identifiability": {
            "known_types": [piece for piece in PIECES if piece not in aliases],
            "ambiguous": {piece: sorted(aliases) for piece in PIECES if piece in aliases},
        },
        "admitted": client.admitted,
    }
    return RenderedV4(image.convert("RGB"), state, meta)
