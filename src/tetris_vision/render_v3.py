"""Render a played world through a client's visual grammar, with image-supported labels.

The renderer owns three jobs and keeps them separate:

1. draw the world (board, active piece, ghost, queue, hold, HUD, effects, capture artifacts);
2. report the geometry the pixels actually have (a single affine lattice);
3. report per-cell identifiability: a cell's type is known only when its ink names one piece
   type and enough of the cell is visible. Ambiguity becomes ``semantic=None``, never a guess.

The reader never sees this module's latent world. It sees the image, the lattice and the
labels, exactly as the training path consumes them.
"""

from dataclasses import dataclass
import math
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .clients import PIECES, ink_aliases, palette
from .state import Board, Cell, FallingPiece, Icon, Lattice, Queue, VisionState

PIECE_FONT = ImageFont.load_default()
TYPE_COVER_LIMIT = 0.35   # above this, the fill is not read confidently
OCCUPANCY_COVER_LIMIT = 0.90


@dataclass(frozen=True)
class RenderedV3:
    image: Image.Image
    state: VisionState
    meta: dict


def _rgb(colour):
    return tuple(int(colour[index:index + 2], 16) for index in (1, 3, 5))


def _shade(colour, factor):
    r, g, b = _rgb(colour)
    return (min(255, int(r * factor)), min(255, int(g * factor)), min(255, int(b * factor)))


def _alpha(colour, value):
    return (*_rgb(colour), max(0, min(255, int(value))))


def _panel_size(flow, count, icon):
    if flow == "vertical":
        return 4 * icon + 40, 40 + count * (3 * icon + 4)
    if flow == "horizontal":
        return 41 + count * (4 * icon + 8) + max(0, count - 1) * (icon + 2), 40 + 3 * icon
    columns = max(1, min(count, 3))
    rows = max(1, (count + columns - 1) // columns)
    return (41 + columns * (4 * icon + 8) + (columns - 1) * (icon + 2),
            40 + rows * (3 * icon + 4))


def _layout(client, cell, icon, queue_length):
    margin = max(6, cell // 3)
    queue_w, queue_h = _panel_size(client.queue_flow, queue_length, icon)
    hold_w, hold_h = 4 * icon + 7, 2 * icon + 45
    gap = max(8, cell // 2)
    board_w = int(math.ceil(10 * cell * client.aspect))
    board_h = int(math.ceil(20 * cell / client.aspect))
    side = client.queue_side
    if side == "left":
        queue_origin = (margin, 0)
        board_left = margin + queue_w + gap
    elif side == "right":
        board_left = margin
        queue_origin = (board_left + board_w + gap, 0)
    else:
        board_left = margin
        queue_origin = (board_left + max(0, (board_w - queue_w) // 2), 0)
    board_top = margin + (hold_h + gap if side in ("left", "right", "bottom") else 0)
    if side == "top":
        board_top = margin + queue_h + gap
    board_bottom = board_top + board_h
    if side == "top":
        queue_y = margin
    elif side == "bottom":
        queue_y = board_bottom + gap
    else:
        queue_y = board_top + max(0, (board_h - queue_h) // 2)
    queue_origin = (queue_origin[0], queue_y)
    if side == "top":
        hold_origin = (board_left, board_bottom + gap)
    else:
        hold_origin = (board_left, margin)
    canvas_w = max(board_left + board_w, queue_origin[0] + queue_w,
                   hold_origin[0] + hold_w) + margin
    canvas_h = max(board_bottom, queue_origin[1] + queue_h, hold_origin[1] + hold_h) + margin
    return {
        "canvas": [max(128, min(1536, canvas_w)), max(128, min(1536, canvas_h))],
        "board_left": board_left, "board_bottom": board_bottom, "cell_size": cell,
        "board_width": board_w, "board_height": board_h,
        "queue_origin": list(queue_origin), "hold_origin": list(hold_origin),
        "icon_size": icon, "queue_flow": client.queue_flow, "queue_side": side,
    }


def _noise_image(size, rng, sigma=0.0):
    """Deterministic noise: PIL's effect_noise advances a process-global generator."""
    width, height = size
    image = Image.frombytes("L", size, rng.randbytes(width * height))
    return image.filter(ImageFilter.GaussianBlur(sigma)) if sigma else image


def _background(size, kind, rng):
    width, height = size
    if kind == "light":
        return Image.new("RGBA", size, (232, 232, 220, 255))
    if kind == "solid":
        return Image.new("RGBA", size, (36, 40, 52, 255))
    if kind == "gradient":
        image = Image.new("RGBA", size, (18, 20, 40, 255))
        draw = ImageDraw.Draw(image)
        for y in range(height):
            mix = y / max(1, height - 1)
            draw.line([(0, y), (width, y)],
                      fill=(int(20 + 40 * mix), int(18 + 10 * mix), int(52 + 60 * mix), 255))
        return image
    if kind == "stars":
        image = Image.new("RGBA", size, (10, 12, 26, 255))
        draw = ImageDraw.Draw(image)
        for _ in range(max(40, width * height // 4000)):
            x, y = rng.randrange(width), rng.randrange(height)
            draw.point((x, y), fill=(200, 210, 255, 255))
        return image
    grey = _noise_image(size, rng, 1.0).convert("RGB")
    return Image.blend(Image.new("RGBA", size, (30, 32, 40, 255)),
                       grey.convert("RGBA"), 0.55)


class _Canvas:
    def __init__(self, image):
        self.image = image
        self.draw = ImageDraw.Draw(image)
        self.overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        self.blend = ImageDraw.Draw(self.overlay)

    def flush(self):
        self.image.alpha_composite(self.overlay)
        self.overlay = Image.new("RGBA", self.image.size, (0, 0, 0, 0))
        self.blend = ImageDraw.Draw(self.overlay)


def _poly(lattice, column, row):
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v

    def point(a, b):
        return (ox + a * ux + b * vx, oy + a * uy + b * vy)
    return [point(column, row), point(column + 1, row),
            point(column + 1, row + 1), point(column, row + 1)]


def _sub(lattice, column, row, a0, b0, a1, b1):
    ox, oy = lattice.origin
    ux, uy = lattice.u
    vx, vy = lattice.v

    def point(a, b):
        return (ox + a * ux + b * vx, oy + a * uy + b * vy)
    return [point(column + a0, row + b0), point(column + a1, row + b0),
            point(column + a1, row + b1), point(column + a0, row + b1)]


def _draw_mino(canvas, lattice, column, row, colour, skin, rng):
    draw = canvas.draw
    base = _rgb(colour)
    draw.polygon(_poly(lattice, column, row), fill=base)
    if skin == "bevel":
        draw.polygon(_sub(lattice, column, row, 0.0, 0.78, 1.0, 1.0), fill=_shade(colour, 1.28))
        draw.polygon(_sub(lattice, column, row, 0.0, 0.0, 0.18, 0.82), fill=_shade(colour, 1.12))
        draw.polygon(_sub(lattice, column, row, 0.82, 0.0, 1.0, 0.82), fill=_shade(colour, 0.72))
        draw.polygon(_sub(lattice, column, row, 0.18, 0.0, 0.82, 0.14), fill=_shade(colour, 0.80))
    elif skin == "glossy":
        draw.polygon(_sub(lattice, column, row, 0.0, 0.55, 1.0, 1.0), fill=_shade(colour, 1.30))
        draw.polygon(_sub(lattice, column, row, 0.0, 0.86, 1.0, 1.0), fill=_shade(colour, 1.50))
        draw.polygon(_sub(lattice, column, row, 0.0, 0.0, 1.0, 0.18), fill=_shade(colour, 0.70))
    elif skin == "outline":
        draw.polygon(_poly(lattice, column, row), fill=_shade(colour, 0.30))
        draw.polygon(_sub(lattice, column, row, 0.16, 0.16, 0.84, 0.84), fill=base)
        draw.line(_poly(lattice, column, row) + [_poly(lattice, column, row)[0]],
                  fill=_shade(colour, 1.45), width=max(1, int(lattice.u[0] // 6)))
    elif skin == "noise":
        for _ in range(4):
            a, b = rng.uniform(0.05, 0.6), rng.uniform(0.05, 0.6)
            draw.polygon(_sub(lattice, column, row, a, b, a + 0.3, b + 0.3),
                         fill=_shade(colour, rng.choice((0.78, 0.86, 1.16, 1.24))))
    elif skin == "tile":
        draw.polygon(_sub(lattice, column, row, 0.0, 0.42, 1.0, 0.58), fill=_shade(colour, 0.72))
        draw.polygon(_sub(lattice, column, row, 0.42, 0.0, 0.58, 1.0), fill=_shade(colour, 0.80))
        draw.polygon(_sub(lattice, column, row, 0.0, 0.0, 0.42, 0.42), fill=_shade(colour, 1.18))


def _draw_cell(canvas, lattice, column, row, piece, colours, client, rng):
    if piece == "G":
        draw = canvas.draw
        polygon = _poly(lattice, column, row)
        draw.polygon(polygon, fill=_rgb(colours["G"]))
        draw.polygon(_sub(lattice, column, row, 0.0, 0.42, 1.0, 0.58), fill=_shade(colours["G"], 1.35))
        draw.polygon(_sub(lattice, column, row, 0.42, 0.0, 0.58, 1.0), fill=_shade(colours["G"], 0.72))
        return
    _draw_mino(canvas, lattice, column, row, colours[piece], client.skin, rng)


def _mini_icon(canvas, x, y, piece, colour, skin, icon):
    draw = canvas.draw
    from .shapes import rotated_shape
    cells = rotated_shape(piece, 0)
    for c, r in cells:
        box = (x + c * icon, y + (1 - r) * icon, x + (c + 1) * icon - 1, y + (2 - r) * icon - 1)
        draw.rounded_rectangle(box, radius=max(1, icon // 4), fill=_rgb(colour),
                               outline=_shade(colour, 1.2) if skin != "flat" else None)


def _hud(canvas, layout, client, rng, score):
    draw = canvas.draw
    width, height = canvas.image.size
    cell = layout["cell_size"]
    ink = (236, 236, 240, 255) if client.background != "light" else (30, 30, 36, 255)
    x = layout["board_left"] + 10 * cell + 8
    y = layout["board_bottom"] - 20 * cell
    lines = []
    if "score" in client.distractors:
        lines.append(f"SCORE {score:07d}")
    if "level" in client.distractors:
        lines.append(f"LEVEL {7 + score % 9}")
    if "timer" in client.distractors:
        lines.append(f"TIME {score % 600:03d}")
    if "combo" in client.distractors:
        lines.append(f"COMBO {score % 7}")
    for index, text in enumerate(lines):
        draw.text((min(x, width - 9 * len(text) - 2), y + 4 + index * 12), text, fill=ink,
                  font=PIECE_FONT)
    if "garbage_meter" in client.distractors:
        bar = (layout["board_left"] - 12, layout["board_bottom"] - 20 * cell, layout["board_left"] - 6,
               layout["board_bottom"])
        draw.rectangle(bar, outline=ink)
        draw.rectangle((bar[0], bar[1] + int((bar[3] - bar[1]) * .4), bar[2], bar[3]),
                       fill=(220, 80, 80, 255))
    if "chat" in client.distractors:
        box = (2, height - 46, min(width - 2, 120), height - 4)
        draw.rounded_rectangle(box, radius=4, fill=(16, 16, 24, 210), outline=(90, 90, 120, 255))
        for index, text in enumerate(("gg", "nice tspin", "lag?")):
            draw.text((6, height - 43 + index * 11), text, fill=(210, 210, 230, 255), font=PIECE_FONT)
    if "webcam" in client.distractors:
        box = (width - 58, height - 44, width - 4, height - 4)
        draw.rounded_rectangle(box, radius=4, fill=(10, 10, 14, 230), outline=(200, 60, 60, 255))
        draw.ellipse((box[0] + 18, box[1] + 8, box[0] + 36, box[3] - 10), fill=(90, 80, 70, 255))
        draw.text((box[0] + 4, box[1] + 4), "LIVE", fill=(240, 90, 90, 255), font=PIECE_FONT)
    if "ad" in client.distractors:
        box = (width - 92, 4, width - 4, 30)
        draw.rounded_rectangle(box, radius=3, fill=(250, 210, 40, 255))
        draw.text((box[0] + 6, box[1] + 9), "PLAY NOW", fill=(40, 30, 0, 255), font=PIECE_FONT)
    if "tutorial_arrow" in client.distractors:
        tip = (layout["board_left"] + 4 * cell, layout["board_bottom"] - 6 * cell)
        draw.polygon([tip, (tip[0] - 14, tip[1] - 8), (tip[0] - 14, tip[1] + 8)],
                     fill=(250, 230, 80, 230))
    if "cursor" in client.distractors:
        point = (layout["board_left"] + 8 * cell + cell // 2,
                 layout["board_bottom"] - 12 * cell)
        draw.polygon([point, (point[0] + 8, point[1] + 12), (point[0] + 3, point[1] + 12)],
                     fill=(255, 255, 255, 240), outline=(20, 20, 20, 255))


def _occluders(canvas, layout, client, rng, queue_origin):
    """Draw opaque distractors over the board and return their rectangles."""
    draw = canvas.draw
    cell = layout["cell_size"]
    left, bottom = layout["board_left"], layout["board_bottom"]
    board = (left, bottom - layout["board_height"], left + layout["board_width"], bottom)
    # An admitted case may hide part of a cell's fill (type becomes unknown) but never a
    # cell's occupancy: the banner and cursor stay below OCCUPANCY_COVER_LIMIT by geometry.
    alpha = 238 if not client.admitted else 215
    translucent = 185 if client.admitted else 238
    rects = []
    for kind in client.occluders:
        if kind == "banner":
            # Low over the playfield, where stacks actually are: the banner hides part of a
            # cell's fill, so its type becomes unknown while its occupancy stays observable.
            y = board[3] - int(5.1 * cell)
            box = (board[0] + cell, y, board[2] - cell, y + max(6, int(cell * 0.8)))
            draw.rounded_rectangle(box, radius=3, fill=(12, 12, 18, alpha))
            draw.text((box[0] + 6, box[1] + 4), "TOURNAMENT", fill=(240, 220, 120, 255),
                      font=PIECE_FONT)
            rects.append((*box, alpha))
        elif kind == "chat":
            box = (board[0] + 2, board[3] - int(3.2 * cell), board[0] + int(4.5 * cell), board[3] - 2)
            draw.rounded_rectangle(box, radius=3, fill=(14, 14, 22, translucent))
            rects.append((*box, translucent))
        elif kind == "ad":
            box = (board[2] - int(3.6 * cell), board[1] + 2, board[2] - 4, board[1] + int(2.4 * cell))
            draw.rectangle(box, fill=(245, 200, 40, translucent))
            draw.text((box[0] + 3, box[1] + 6), "AD", fill=(20, 16, 0, 255), font=PIECE_FONT)
            rects.append((*box, translucent))
        elif kind == "cursor":
            point = (board[0] + int(6.4 * cell), board[1] + int(13.2 * cell))
            draw.polygon([point, (point[0] + 10, point[1] + 14), (point[0] + 4, point[1] + 14)],
                         fill=(255, 255, 255, alpha))
            rects.append((point[0], point[1], point[0] + 10, point[1] + 14, alpha))
        elif kind == "piece_overlay":
            from .shapes import rotated_shape
            for c, r in rotated_shape("T", 2):
                box = (board[0] + (c + 3) * cell, board[1] + (r + 12) * cell,
                       board[0] + (c + 4) * cell, board[1] + (r + 13) * cell)
                draw.rectangle(box, outline=(240, 240, 240, 90))
            rects.append((board[0] + 3 * cell, board[1] + 12 * cell,
                          board[0] + 6 * cell, board[1] + 14 * cell, 90))
        elif kind == "panel_overlap":
            x, y = queue_origin
            box = (x, y, x + 3 * cell, y + 4 * cell)
            draw.rounded_rectangle(box, radius=3, fill=(20, 22, 30, translucent))
            draw.text((box[0] + 4, box[1] + 4), "NEXT", fill=(220, 220, 235, 255), font=PIECE_FONT)
            rects.append((*box, translucent))
    return rects


def _effects(image, client, rng):
    width, height = image.size
    if "bloom" in client.effects or "glow" in client.effects:
        radius = 2.4 if "bloom" in client.effects else 1.4
        image = Image.blend(image, image.filter(ImageFilter.GaussianBlur(radius)), 0.28)
    if "aberration" in client.effects:
        red, green, blue = image.convert("RGB").split()
        red = red.transform(image.size, Image.Transform.AFFINE, (1, 0, 1.2, 0, 1, 0))
        blue = blue.transform(image.size, Image.Transform.AFFINE, (1, 0, -1.2, 0, 1, 0))
        image = Image.merge("RGB", (red, green, blue)).convert("RGBA")
    if "scanlines" in client.effects:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for y in range(0, height, 3):
            draw.line([(0, y), (width, y)], fill=(0, 0, 0, 46))
        image.alpha_composite(overlay)
    if "particles" in client.effects:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for _ in range(26):
            x, y = rng.randrange(width), rng.randrange(height)
            size = rng.randint(1, 3)
            draw.ellipse((x, y, x + size, y + size), fill=(255, 235, 170, rng.randint(40, 120)))
        image.alpha_composite(overlay)
    if "vignette" in client.effects:
        mask = Image.radial_gradient("L").resize((width, height))
        dark = Image.new("RGBA", image.size, (0, 0, 0, 110))
        image.paste(dark, (0, 0), mask)
    if "grain" in client.effects:
        noise = _noise_image(image.size, rng).convert("RGBA")
        noise.putalpha(18)
        image.alpha_composite(noise)
    if "motion_blur" in client.effects:
        frames = [image] + [image.transform(image.size, Image.Transform.AFFINE,
                                            (1, 0, shift, 0, 1, 0)) for shift in (1, 2)]
        image = Image.blend(frames[0], Image.blend(frames[1], frames[2], 0.5), 0.35)
    return image


def _find_coefficients(destination, source):
    """Perspective coefficients mapping output points to input points."""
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


def _perspective(image, degrees):
    width, height = image.size
    inset = width * math.tan(math.radians(degrees)) / 5
    destination = [(0, 0), (width, 0), (width, height), (0, height)]
    source = [(inset, 0), (width - inset, 0), (width, height), (0, height)]
    coefficients = _find_coefficients(destination, source)
    return image.transform((width, height), Image.Transform.PERSPECTIVE, coefficients,
                           resample=Image.Resampling.BICUBIC)


def _rotate(image, degrees):
    """Rotate about the image centre and return the transform for image-space points."""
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

    # out = R(in - c) + t  =>  in = R^T(out - t) + c
    a, b, d, e = cosine, sine, -sine, cosine
    c = centre_in[0] - (a * offset_x + b * offset_y)
    f = centre_in[1] - (d * offset_x + e * offset_y)
    rotated = image.transform((out_w, out_h), Image.Transform.AFFINE, (a, b, c, d, e, f),
                              resample=Image.Resampling.BICUBIC)
    return rotated, to_output


def render_case(world, client, seed, *, queue_length=5):
    rng = random.Random(seed)
    cell = rng.randint(*client.cells)
    icon = max(6, min(16, cell // 2))
    layout = _layout(client, cell, icon, queue_length)
    canvas_size = tuple(layout["canvas"])
    image = _background(canvas_size, client.background, rng)
    canvas = _Canvas(image)
    colours = palette(client)
    aliases = ink_aliases(client)
    aspect = client.aspect
    lattice = Lattice((float(layout["board_left"]), float(layout["board_bottom"])),
                      (cell * aspect, 0.0), (0.0, -cell / aspect))
    board_box = (layout["board_left"], layout["board_bottom"] - layout["board_height"],
                 layout["board_left"] + layout["board_width"], layout["board_bottom"])
    panel = (12, 12, 20, 255) if client.background != "light" else (246, 246, 236, 255)
    if client.rounded:
        canvas.draw.rounded_rectangle(board_box, radius=max(2, cell // 3),
                                      fill=(*panel[:3], int(255 * client.glass)))
    else:
        canvas.draw.rectangle(board_box, fill=(*panel[:3], int(255 * client.glass)))
    if client.shadow:
        canvas.draw.rectangle((board_box[0] + 3, board_box[1] + 3, board_box[2] + 3,
                               board_box[3] + 3), outline=(0, 0, 0, 120), width=2)
    if client.grid:
        for column in range(11):
            canvas.draw.line([_poly(lattice, column, 0)[0], _poly(lattice, column, 20)[0]],
                             fill=(120, 120, 140, 70), width=1)
        for row in range(21):
            canvas.draw.line([_poly(lattice, 0, row)[0], _poly(lattice, 10, row)[0]],
                             fill=(120, 120, 140, 70), width=1)
    for row in range(20):
        for column in range(10):
            piece = world.locked[row][column]
            if piece is not None:
                _draw_cell(canvas, lattice, column, row, piece, colours, client, rng)
    if client.border:
        canvas.draw.rectangle(board_box, outline=(150, 150, 170, 200), width=2)
    canvas.flush()

    ghost_alpha = 70
    for column, row in world.ghost.cells:
        if 0 <= row < 20:
            canvas.blend.polygon(_poly(lattice, column, row),
                                 fill=_alpha(colours[world.ghost.piece], ghost_alpha))
    for column, row in world.active.cells:
        if 0 <= row < 20:
            canvas.blend.polygon(_poly(lattice, column, row),
                                 fill=_alpha(colours[world.active.piece], 235))
            canvas.blend.line(_poly(lattice, column, row) + [_poly(lattice, column, row)[0]],
                              fill=(255, 255, 255, 170), width=max(1, cell // 8))
    canvas.flush()

    queue_origin = tuple(layout["queue_origin"])
    queue_w, queue_h = _panel_size(client.queue_flow, queue_length, icon)
    canvas.draw.rounded_rectangle((queue_origin[0], queue_origin[1],
                                   queue_origin[0] + queue_w, queue_origin[1] + queue_h),
                                  radius=4, fill=(18, 18, 26, 220), outline=(80, 80, 100, 200))
    canvas.draw.text((queue_origin[0] + 6, queue_origin[1] + 4), "NEXT",
                     fill=(210, 210, 225, 255), font=PIECE_FONT)
    for index, piece in enumerate(world.queue[:queue_length]):
        if client.queue_flow == "vertical":
            column, row = 0, index
        elif client.queue_flow == "horizontal":
            column, row = index, 0
        else:
            column, row = index % 3, index // 3
        x = queue_origin[0] + 10 + column * (5 * icon + 8)
        y = queue_origin[1] + 22 + row * (3 * icon + 4)
        _mini_icon(canvas, x, y, piece, colours[piece], client.skin, icon)
    hold_origin = tuple(layout["hold_origin"])
    canvas.draw.rounded_rectangle((hold_origin[0], hold_origin[1], hold_origin[0] + 4 * icon + 7,
                                   hold_origin[1] + 2 * icon + 45), radius=4,
                                  fill=(18, 18, 26, 220), outline=(80, 80, 100, 200))
    canvas.draw.text((hold_origin[0] + 6, hold_origin[1] + 4), "HOLD",
                     fill=(210, 210, 225, 255), font=PIECE_FONT)
    if world.hold is not None:
        _mini_icon(canvas, hold_origin[0] + 10, hold_origin[1] + 22, world.hold,
                   colours[world.hold], client.skin, icon)
    canvas.flush()

    _hud(canvas, layout, client, rng, seed % 9_999_999)
    occluder_rects = _occluders(canvas, layout, client, rng, queue_origin) if client.occluders else []
    canvas.flush()

    image = _effects(canvas.image, client, rng)
    if client.perspective:
        image = _perspective(image, client.perspective)
    image, to_output = _rotate(image, client.rotation)
    origin = to_output(lattice.origin)
    u = (to_output((lattice.origin[0] + lattice.u[0], lattice.origin[1] + lattice.u[1]))[0] - origin[0],
         to_output((lattice.origin[0] + lattice.u[0], lattice.origin[1] + lattice.u[1]))[1] - origin[1])
    v = (to_output((lattice.origin[0] + lattice.v[0], lattice.origin[1] + lattice.v[1]))[0] - origin[0],
         to_output((lattice.origin[0] + lattice.v[0], lattice.origin[1] + lattice.v[1]))[1] - origin[1])
    final_lattice = Lattice(origin, u, v)

    crop = None
    if client.crop:
        limit = min(image.size[0], queue_origin[0] + int(queue_w * 0.55))
        keep = layout["board_left"] + layout["board_width"] + max(8, cell // 2)
        crop = (0, 0, min(image.size[0], max(keep, limit)), image.size[1])
        image = image.crop(crop)
        final_lattice = Lattice((origin[0] - crop[0], origin[1] - crop[1]), u, v)
    if client.blur:
        image = image.filter(ImageFilter.GaussianBlur(client.blur))
    if client.noise:
        noise = _noise_image(image.size, rng).convert("RGB")
        image = Image.blend(image.convert("RGB"), noise, min(0.35, client.noise * 6)).convert("RGBA")
    if client.jpeg:
        from io import BytesIO
        buffer = BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=client.jpeg)
        image = Image.open(BytesIO(buffer.getvalue())).convert("RGBA")

    cover = [[0.0] * 10 for _ in range(20)]
    if not client.perspective:
        base_x, base_y = lattice.origin
        for row in range(20):
            for column in range(10):
                hits = 0
                for a in range(5):
                    for b in range(5):
                        a_point = column + 0.1 + 0.2 * a
                        b_point = row + 0.1 + 0.2 * b
                        point_x = base_x + a_point * lattice.u[0] + b_point * lattice.v[0]
                        point_y = base_y + a_point * lattice.u[1] + b_point * lattice.v[1]
                        if any(rect[4] >= 200 and rect[0] <= point_x <= rect[2] and
                               rect[1] <= point_y <= rect[3] for rect in occluder_rects):
                            hits += 1
                cover[row][column] = hits / 25

    # Three different unknowns, three counters (V-198): a cell's occupancy can be hidden by a
    # fully covering occluder, its type can be hidden by a partially covering one while the
    # occupancy stays observable, and a perspective client has no affine board at all. Merging
    # the first two made `occupancy_unknown` overstate hidden occupancy.
    unknown_alias = unknown_cover = unknown_type_cover = unknown_geometry = 0
    rows = []
    for row in range(20):
        cells = []
        for column in range(10):
            piece = world.locked[row][column]
            if piece is None:
                cells.append(Cell(False))
                continue
            if client.perspective:
                unknown_geometry += 1
                cells.append(Cell(None, visibility="hidden"))
                continue
            if cover[row][column] >= OCCUPANCY_COVER_LIMIT:
                unknown_cover += 1
                cells.append(Cell(None, visibility="hidden"))
                continue
            semantic = piece
            if piece != "G":
                aliased = len(aliases[piece]) > 1
                if aliased or cover[row][column] > TYPE_COVER_LIMIT:
                    semantic = None
                    if aliased:
                        unknown_alias += 1
                    else:
                        unknown_type_cover += 1
            cells.append(Cell(True, semantic))
        rows.append(tuple(cells))
    board = None if client.perspective else Board(tuple(rows), final_lattice)

    def visible(layer):
        return all(0 <= row < 20 and 0 <= column < 10 for column, row in layer.cells) and all(
            cover[row][column] < OCCUPANCY_COVER_LIMIT for column, row in layer.cells)

    active = (FallingPiece("observed", world.active.piece, world.active.cells)
              if visible(world.active) and not client.perspective else FallingPiece("unknown"))
    ghost = (FallingPiece("observed", world.ghost.piece, world.ghost.cells)
             if visible(world.ghost) and not client.perspective else FallingPiece("unknown"))
    items = []
    for index, piece in enumerate(world.queue[:queue_length]):
        known = len(aliases[piece]) == 1 and not client.perspective
        if client.queue_visibility == "cropped" and index >= 3:
            items.append(Icon("cropped"))
        elif client.queue_visibility == "occluded" and index in (1, 2):
            items.append(Icon("unknown"))
        else:
            items.append(Icon("observed", piece) if known else Icon("unknown"))
    if client.queue_visibility == "cropped":
        queue = Queue(tuple(items[:3]), visibility="cropped", end_observed=False,
                      start_observed=False)
    else:
        queue = Queue(tuple(items), visibility="visible", end_observed=True, start_observed=True)
    if world.hold is None:
        hold = Icon("empty")
    elif client.perspective or len(aliases[world.hold]) > 1:
        hold = Icon("unknown")
    else:
        hold = Icon("observed", world.hold)
    accepted = (not client.perspective and all(cell.occupied is not None for row in rows for cell in row)
                and active.status in ("observed", "absent") and ghost.status in ("observed", "absent")
                and hold.status in ("observed", "empty")
                and queue.visibility == "visible" and all(item.status == "observed" for item in queue.items))
    state = VisionState(board=board, active=active, ghost=ghost, queue=queue, hold=hold,
                        decision="accepted" if accepted else "needs_review", producer="corpus-v3")
    meta = {
        "client": client.name, "family": client.family, "held_out": client.held_out,
        "palette": client.palette, "skin": client.skin, "background": client.background,
        "grid": client.grid, "border": client.border, "rounded": client.rounded,
        "shadow": client.shadow, "glass": client.glass, "effects": list(client.effects),
        "distractors": list(client.distractors), "occluders": list(client.occluders),
        "jpeg": client.jpeg, "blur": client.blur, "noise": client.noise,
        "rotation": client.rotation, "aspect": client.aspect,
        "perspective": client.perspective, "cell": cell, "icon": icon,
        "layout": layout, "queue_visibility": client.queue_visibility, "crop": crop,
        "dpr": client.dpr, "admitted": client.admitted,
        "canvas": list(image.size), "source_cell": cell,
        "effective_cell": cell,
        "type_known_cells": sum(1 for row in rows for cell_value in row
                                if cell_value.occupied and cell_value.semantic not in (None, "G")),
        "type_unknown_alias": unknown_alias, "type_unknown_cover": unknown_type_cover,
        "occupancy_unknown": unknown_cover + unknown_geometry,
        "cells_occluded": sum(1 for row_cover in cover for value in row_cover if value > 0),
        "max_cell_cover": max((max(row_cover) for row_cover in cover), default=0.0),
        "identifiability": {"known_types": [piece for piece in PIECES if len(aliases[piece]) == 1],
                            "ambiguous": {piece: aliases[piece] for piece in PIECES
                                          if len(aliases[piece]) > 1}},
    }
    return RenderedV3(image.convert("RGB"), state, meta)
