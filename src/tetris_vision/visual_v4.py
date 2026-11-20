"""Per-image usability checks for corpus v4.

The labels can be perfect while a screenshot is unusable.  These checks measure the things a
reader actually needs from the raster, on the rendered image rather than on the layout alone:

* every HUD/panel text run survives the capture resize at ``MIN_TEXT_PX`` or larger;
* no declared panel, overlay, player card or touch control intersects the playable board;
* every locked/active mino and every ghost has contrast against the *actual* board fill;
* the floating active piece has a separable edge where it touches settled cells.

The geometry comes from the same lattice the renderer reports, so rotation, crop and scale are
included.  For the one perspective client the board state is intentionally unknown; its check
uses the pre-perspective layout scaled to the saved image and is labelled approximate.
"""

from __future__ import annotations

import math
from statistics import median

from .clients_v4 import ClientV4
from .render_v4 import MIN_TEXT_PX, _well_colour

MIN_CONTRAST = 2.0
BOARD_PANELS = ("hold", "next", "stats", "logo", "garbage", "webcam", "chat", "ad")


def _channel(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def relative_luminance(colour) -> float:
    red, green, blue = (value / 255.0 for value in colour[:3])
    return 0.2126 * _channel(red) + 0.7152 * _channel(green) + 0.0722 * _channel(blue)


def contrast_ratio(first, second) -> float:
    a, b = relative_luminance(first), relative_luminance(second)
    high, low = max(a, b), min(a, b)
    return (high + 0.05) / (low + 0.05)


def _intersects(first, second) -> bool:
    return not (first[2] <= second[0] or second[2] <= first[0] or
                first[3] <= second[1] or second[3] <= first[1])


def _pixel(image, x: float, y: float):
    px = int(round(x))
    py = int(round(y))
    if not (0 <= px < image.width and 0 <= py < image.height):
        return None
    return image.getpixel((px, py))[:3]


def _samples(image, lattice, column: int, row: int, fractions):
    origin, u, v = lattice
    result = []
    for a in fractions:
        for b in fractions:
            point = (origin[0] + (column + a) * u[0] + (row + b) * v[0],
                     origin[1] + (column + a) * u[1] + (row + b) * v[1])
            value = _pixel(image, *point)
            if value is not None:
                result.append(value)
    return result


def _median_colour(colours):
    if not colours:
        return (0, 0, 0)
    return tuple(int(round(median(colour[index] for colour in colours)))
                 for index in range(3))


def _counter(colours) -> int:
    return len(colours) if colours else 0


def _cell_samples(image, lattice, column: int, row: int):
    return _samples(image, lattice, column, row, (0.12, 0.30, 0.50, 0.70, 0.88))


def _edge_samples(image, lattice, column: int, row: int):
    # The active piece's separation is carried by its two rings at the cell edge.  Sampling
    # only the centre would call a valid ring design a failure when the fills are similar.
    return _samples(image, lattice, column, row, (0.04, 0.10, 0.50, 0.90, 0.96))


def _centre_colour(image, lattice, column: int, row: int):
    return _median_colour(_samples(image, lattice, column, row, (0.32, 0.50, 0.68)))


def _max_contrast(colours, reference) -> float:
    return max((contrast_ratio(colour, reference) for colour in colours), default=0.0)


def _lattice_for(rendered):
    """Return (origin, u, v, approximate) in the saved image's coordinates."""
    meta = rendered.meta
    state = rendered.state
    if state.board is not None:
        lattice = state.board.lattice
        return lattice.origin, lattice.u, lattice.v, False
    native = meta["layout"]["lattice"]
    scale = float(meta.get("text_scale", 1.0))
    origin = (native["origin"][0] * scale, native["origin"][1] * scale)
    u = (native["u"][0] * scale, native["u"][1] * scale)
    v = (native["v"][0] * scale, native["v"][1] * scale)
    return origin, u, v, True


def check_rendered_v4(rendered, client: ClientV4, world, *,
                      sample_id: str = "", min_text_px: float = MIN_TEXT_PX,
                      min_contrast: float = MIN_CONTRAST) -> dict:
    """Measure one rendered case and return a serializable pass/defect record."""
    image = rendered.image
    meta = rendered.meta
    state = rendered.state
    layout = meta["layout"]
    board = layout["board"]
    defects: list[str] = []
    metrics: dict = {
        "min_text_px": None, "min_piece_contrast": None,
        "min_ghost_contrast": None, "min_active_separation": None,
        "text_runs": len(meta.get("text_runs", [])),
        "pieces": 0, "ghosts": 0, "active_boundaries": 0,
        "panels_checked": 0, "perspective_approximate": False,
        "text_over_board": [],
    }

    # 1. Declared chrome must stay outside the playable well.  This is the same rectangle the
    # renderer uses for labels, so a layout edit cannot pass by silently moving the board.
    panels = [(key, layout.get(key)) for key in BOARD_PANELS]
    panels += [(f"player{index}", rect) for index, rect in enumerate(layout.get("players", ()))]
    panels += [(f"touch:{kind}", rect) for kind, rect in layout.get("touch", ())]
    overlaps = []
    for name, rect in panels:
        if rect is None:
            continue
        metrics["panels_checked"] += 1
        if _intersects(rect, board):
            overlaps.append(name)
    if overlaps:
        defects.append(f"panels intersect board: {overlaps}")

    # 2. Text survives the final resize.  The renderer records every text run at native size;
    # text_scale is the exact final capture scale (rotation included).
    text_scale = float(meta.get("text_scale", 1.0))
    text_sizes = [float(run.get("size", 0)) * text_scale
                  for run in meta.get("text_runs", ())]
    if text_sizes:
        metrics["min_text_px"] = round(min(text_sizes), 3)
        if metrics["min_text_px"] + 1e-6 < min_text_px:
            defects.append(
                f"text below {min_text_px:g}px: {metrics['min_text_px']:.2f}px")
    else:
        defects.append("no text runs were recorded")
    text_over_board = [run.get("text", "") for run in meta.get("text_runs", ())
                       if _intersects(run.get("box", (0, 0, 0, 0)), board)]
    if text_over_board:
        defects.append(f"text intersects board: {text_over_board}")

    origin, u, v, approximate = _lattice_for(rendered)
    metrics["perspective_approximate"] = approximate
    lattice = (origin, u, v)
    well = _well_colour(client)
    empty = []
    piece_contrasts = []
    occupied = {(column, row) for row in range(20) for column in range(10)
                if world.locked[row][column] is not None}
    layered = occupied | set(world.active.cells) | set(world.ghost.cells)
    for row in range(20):
        for column in range(10):
            if (column, row) in layered:
                continue
            colours = _samples(image, lattice, column, row, (0.32, 0.50, 0.68))
            if colours:
                empty.extend(colours)
    if empty:
        board_fill = _median_colour(empty)
    else:
        board_fill = well
    metrics["board_fill"] = list(board_fill)

    # 3. Locked and active minos must be visible against the actual board fill.
    for row in range(20):
        for column in range(10):
            if world.locked[row][column] is None:
                continue
            colours = _samples(image, lattice, column, row, (0.32, 0.50, 0.68))
            if not colours:
                defects.append(f"piece cell outside image: {(column, row)}")
                continue
            value = contrast_ratio(_median_colour(colours), board_fill)
            piece_contrasts.append(value)
            metrics["pieces"] += 1
    active_contrasts = []
    for column, row in world.active.cells:
        if not (0 <= row < 20 and 0 <= column < 10):
            continue
        colours = _samples(image, lattice, column, row, (0.32, 0.50, 0.68))
        if colours:
            active_contrasts.append(contrast_ratio(_median_colour(colours), board_fill))
    if piece_contrasts or active_contrasts:
        metrics["min_piece_contrast"] = round(min(piece_contrasts + active_contrasts), 3)
        if metrics["min_piece_contrast"] < min_contrast:
            defects.append(
                f"piece contrast below {min_contrast:g}: {metrics['min_piece_contrast']:.2f}")

    # 4. Ghosts are often outlines or dots, so use the strongest visible sample in the cell,
    # not the median, and compare it with the same actual board fill.
    ghost_contrasts = []
    if client.ghost != "none":
        for column, row in world.ghost.cells:
            if not (0 <= row < 20 and 0 <= column < 10):
                continue
            colours = _edge_samples(image, lattice, column, row)
            if not colours:
                continue
            ghost_contrasts.append(_max_contrast(colours, board_fill))
            metrics["ghosts"] += 1
    if ghost_contrasts:
        metrics["min_ghost_contrast"] = round(min(ghost_contrasts), 3)
        if metrics["min_ghost_contrast"] < min_contrast:
            defects.append(
                f"ghost contrast below {min_contrast:g}: {metrics['min_ghost_contrast']:.2f}")

    # 5. Where the active piece touches a settled cell, at least one pixel of its cell must
    # remain visibly separated from that neighbour.  The dark halo + bright edge makes this
    # true for same-colour and opposite-contrast stacks alike.
    separations = []
    locked = {(column, row) for row in range(20) for column in range(10)
              if world.locked[row][column] is not None}
    for column, row in world.active.cells:
        if not (0 <= row < 20 and 0 <= column < 10):
            continue
        for neighbour in ((column + 1, row), (column - 1, row),
                          (column, row + 1), (column, row - 1)):
            if neighbour not in locked:
                continue
            nc, nr = neighbour
            reference = _centre_colour(image, lattice, nc, nr)
            colours = _edge_samples(image, lattice, column, row)
            if colours:
                separations.append(_max_contrast(colours, reference))
                metrics["active_boundaries"] += 1
    if separations:
        metrics["min_active_separation"] = round(min(separations), 3)
        if metrics["min_active_separation"] < min_contrast:
            defects.append(
                f"active piece touches stack without contrast: "
                f"{metrics['min_active_separation']:.2f}")

    metrics["overlaps"] = overlaps
    metrics["text_over_board"] = text_over_board
    metrics["text_scale"] = round(text_scale, 4)
    return {
        "sample_id": sample_id,
        "client": client.name,
        "checks": {
            "text_legible": not any(item.startswith("text") for item in defects),
            "text_clear": not text_over_board,
            "panels_clear": not overlaps,
            "piece_contrast": metrics["min_piece_contrast"] is None or
                              metrics["min_piece_contrast"] >= min_contrast,
            "ghost_contrast": metrics["min_ghost_contrast"] is None or
                              metrics["min_ghost_contrast"] >= min_contrast,
            "active_separable": metrics["min_active_separation"] is None or
                                metrics["min_active_separation"] >= min_contrast,
        },
        "metrics": metrics,
        "defects": defects,
        "passed": not defects,
        "thresholds": {"min_text_px": min_text_px, "min_contrast": min_contrast},
    }
