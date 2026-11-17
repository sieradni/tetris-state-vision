"""World-validity instruments for the synthetic corpus.

Label integrity and world validity are separate contracts. ``observe.py`` must report exactly
what the pixels support even for an authored, physically impossible board; the *training
sampler* must emit boards a real game can reach. These helpers measure only the second
contract: they read a locked board and a pose, and they never touch labels, visibility or the
observer. See ``docs/SYNTHETIC_CORPUS.md``.
"""

from .render import SHAPES
from .shapes import rotated_shape

VISIBLE_ROWS = 20
COLUMNS = 10


def occupied_cells(locked):
    """The occupied set of a 20x10 locked board."""
    return {(c, r) for r, row in enumerate(locked) for c, piece in enumerate(row) if piece}


def support_stats(locked):
    """Connected components of locked material and whether each has a path to the floor.

    A component is supported when one of its cells sits on row 0 or has locked material
    directly below it. Real play cannot leave a component unsupported, so an unsupported
    component is a board the sampler invented.
    """
    cells = occupied_cells(locked)
    seen = set()
    components = []
    for cell in sorted(cells):
        if cell in seen:
            continue
        stack = [cell]
        seen.add(cell)
        component = []
        while stack:
            c, r = stack.pop()
            component.append((c, r))
            for neighbour in ((c - 1, r), (c + 1, r), (c, r - 1), (c, r + 1)):
                if neighbour in cells and neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        components.append(tuple(sorted(component)))
    unsupported = [component for component in components
                   if not any(r == 0 or (c, r - 1) in cells for c, r in component)]
    return {
        "components": len(components),
        "unsupported_components": len(unsupported),
        "floating_cells": sum(len(component) for component in unsupported),
        "floating_cells_by_row": sorted({r for component in unsupported for _, r in component}),
    }


def hard_drop_cells(locked, piece, column, row, rotation=0):
    """Where a piece at (column, row, rotation) lands in this board, and how far it fell.

    Rows are bottom-first, so falling subtracts from the row index. The spawn margin above
    row 19 is empty space, not a collision.
    """
    cells = tuple((c + column, r + row) for c, r in rotated_shape(piece, rotation))
    material = occupied_cells(locked)
    drop = 0
    while True:
        candidate = tuple((c, r - drop - 1) for c, r in cells)
        if any(r < 0 or (c, r) in material for c, r in candidate):
            break
        drop += 1
    return tuple((c, r - drop) for c, r in cells), drop


def ghost_is_hard_drop(locked, active, ghost):
    """Whether the scene's ghost is exactly the active piece's landing position.

    In every real client the ghost is the hard-drop preview of the active piece. A sampler
    that authors the ghost independently trains a relationship the game does not have.
    """
    if active is None or ghost is None:
        return None
    landing, _ = hard_drop_cells(locked, active.piece, active.column, active.row, active.rotation)
    return tuple(sorted(landing)) == tuple(sorted(ghost.cells))


def bag_prefix_valid(queue):
    """Whether a preview queue is a prefix of 7-bag shuffles.

    Every complete seven-slot chunk must be a permutation of the seven tetrominoes, and a
    trailing partial chunk must not repeat within itself. A partially seen queue is still
    valid; an inferred hidden length is never produced here.
    """
    if any(piece not in SHAPES for piece in queue):
        return False
    for start in range(0, len(queue), 7):
        chunk = tuple(queue[start:start + 7])
        if len(set(chunk)) != len(chunk):
            return False
    return True
