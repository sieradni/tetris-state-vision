"""Boards are produced by playing a game, never authored.

Every emitted stack is the result of spawning, dropping and locking real tetrominoes with a
seven-bag randomizer, a hold rule, line clears and garbage. Physical validity is therefore a
consequence of the simulator: a floating cell is not representable, because the only way a
cell becomes occupied is a piece falling until it rests on the floor or on existing material.

Rows are bottom-first everywhere. ``Placement.row`` is the bottom row of the piece's
normalized shape, so a piece occupies rows ``row .. row+h-1``.

Declared simplifications (see ``docs/SYNTHETIC_CORPUS.md``): the spawn is the top visible
row rather than a hidden row above the board, rotation is a pure four-state rotation without
a full SRS kick table, and garbage holes may be wider than one cell. These change which
stacks are reachable, not whether a stack is physically valid.
"""

from dataclasses import dataclass
import random

from .shapes import rotated_shape
from .state import check

COLUMNS, ROWS = 10, 20
PIECES = ("I", "O", "T", "S", "Z", "J", "L")

# Stack archetypes are policies, not post-hoc board edits. Each entry declares how many
# pieces to play, how much garbage to send and how the placement cost is biased.
ARCHETYPES = {
    "empty": {"pieces": (0, 0)},
    "sparse": {"pieces": (2, 5)},
    "flat": {"pieces": (12, 20)},
    "dense": {"pieces": (26, 40)},
    "tower": {"pieces": (14, 22), "height": -0.55},
    "well": {"pieces": (14, 24), "reserve": (9,)},
    "four_wide": {"pieces": (14, 24), "reserve": (0, 1, 2, 3)},
    "parity": {"pieces": (12, 20), "parity": 0.55},
    "cheese": {"pieces": (6, 12), "garbage": (2, 4), "hole_width": (2, 3)},
    "garbage": {"pieces": (2, 6), "garbage": (5, 9), "hole_width": (1, 3)},
    "combo": {"pieces": (18, 26), "lines": 1.8},
    "overhang": {"pieces": (14, 20), "overhang": 1.4},
    "tspin": {"pieces": (6, 10), "tspin": True},
    "messy": {"pieces": (16, 28), "bump": -0.10, "holes": 0.25},
}


@dataclass(frozen=True)
class Placement:
    piece: str
    column: int
    row: int
    rotation: int

    def __post_init__(self):
        check(self.piece in PIECES, "invalid placement piece")
        check(type(self.column) is int and type(self.row) is int, "integer placement required")
        check(type(self.rotation) is int and 0 <= self.rotation < 4, "rotation must be 0..3")

    @property
    def cells(self):
        return tuple((c + self.column, r + self.row)
                     for c, r in rotated_shape(self.piece, self.rotation))


@dataclass(frozen=True)
class World:
    locked: tuple[tuple[str | None, ...], ...]
    active: Placement
    ghost: Placement
    queue: tuple[str, ...]
    hold: str | None
    archetype: str
    stats: dict


class _Board:
    """A 10x20 grid of locked piece letters, bottom row first."""

    __slots__ = ("rows",)

    def __init__(self, rows=None):
        self.rows = ([list(row) for row in rows] if rows is not None
                     else [[None] * COLUMNS for _ in range(ROWS)])

    def copy(self):
        return _Board(self.rows)

    def fits(self, piece, column, rotation, row):
        if row < 0:
            return False
        for c, r in rotated_shape(piece, rotation):
            cc, rr = c + column, r + row
            if not (0 <= cc < COLUMNS and 0 <= rr < ROWS):
                return False
            if self.rows[rr][cc] is not None:
                return False
        return True

    def landing(self, piece, column, rotation):
        """The hard-drop row for this column and rotation, or None if it cannot spawn."""
        height = max(r for _, r in rotated_shape(piece, rotation)) + 1
        row = ROWS - height
        if not self.fits(piece, column, rotation, row):
            return None
        while row > 0 and self.fits(piece, column, rotation, row - 1):
            row -= 1
        return row

    def lock(self, placement):
        for c, r in placement.cells:
            check(0 <= c < COLUMNS and 0 <= r < ROWS, "placement left the board")
            check(self.rows[r][c] is None, "placement overlaps locked material")
            self.rows[r][c] = placement.piece

    def clear(self):
        """Remove full rows, shift, then drop only components that lost their support.

        Shifting rows is standard play and preserves holes. A clear can split a piece and
        leave a lone cell hovering above a hole, which some real clients do leave behind;
        the declared variant here drops such an unsupported component until it rests. Only
        genuinely floating material moves, so ordinary stacks and garbage holes survive.
        """
        full = [row for row in range(ROWS) if all(self.rows[row])]
        if not full:
            return 0
        kept = [row for index, row in enumerate(self.rows) if index not in full]
        self.rows = kept + [[None] * COLUMNS for _ in full]
        self._settle()
        return len(full)

    def _settle(self):
        while True:
            material = {(c, r): self.rows[r][c] for r in range(ROWS)
                        for c in range(COLUMNS) if self.rows[r][c] is not None}
            seen = set()
            floating = None
            for cell in sorted(material):
                if cell in seen:
                    continue
                stack, component = [cell], []
                seen.add(cell)
                while stack:
                    column, row = stack.pop()
                    component.append((column, row))
                    for neighbour in ((column - 1, row), (column + 1, row),
                                      (column, row - 1), (column, row + 1)):
                        if neighbour in material and neighbour not in seen:
                            seen.add(neighbour)
                            stack.append(neighbour)
                if not any(row == 0 or (column, row - 1) in material
                           for column, row in component):
                    floating = component
                    break
            if floating is None:
                return
            letters = [(c, r, material[(c, r)]) for c, r in floating]
            for c, r, _ in letters:
                self.rows[r][c] = None
            for c, r, letter in letters:
                self.rows[r - 1][c] = letter

    def insert_garbage(self, hole_column, hole_width=1):
        """Send one garbage row from the bottom. Top-out leaves the stack unchanged."""
        check(1 <= hole_width < COLUMNS, "garbage needs a hole narrower than the board")
        row = ["G"] * COLUMNS
        for offset in range(hole_width):
            row[(hole_column + offset) % COLUMNS] = None
        if any(cell is not None for cell in self.rows[-1]):
            return False
        self.rows = [row] + self.rows[:-1]
        return True

    def heights(self):
        heights = []
        for column in range(COLUMNS):
            top = 0
            for row in range(ROWS - 1, -1, -1):
                if self.rows[row][column] is not None:
                    top = row + 1
                    break
            heights.append(top)
        return heights

    def holes(self):
        holes = 0
        for column in range(COLUMNS):
            covered = False
            for row in range(ROWS - 1, -1, -1):
                if self.rows[row][column] is not None:
                    covered = True
                elif covered:
                    holes += 1
        return holes

    def overhangs(self):
        holes = 0
        for column in range(COLUMNS):
            covered = 0
            for row in range(ROWS - 1, -1, -1):
                if self.rows[row][column] is not None:
                    covered += 1
                elif covered and row + 1 < ROWS:
                    left = column > 0 and self.rows[row + 1][column - 1] is not None
                    right = column + 1 < COLUMNS and self.rows[row + 1][column + 1] is not None
                    if left or right:
                        holes += 1
        return holes

    def occupied(self, column, row):
        return 0 <= column < COLUMNS and 0 <= row < ROWS and self.rows[row][column] is not None


class _Bag:
    """Seven-bag randomizer. Every chunk is a permutation, so every queue is a bag prefix."""

    def __init__(self, rng):
        self.rng = rng
        self.bag = []

    def next(self):
        if not self.bag:
            self.bag = list(PIECES)
            self.rng.shuffle(self.bag)
        return self.bag.pop()


def _candidates(board, piece):
    seen = set()
    for rotation in range(4):
        for column in range(COLUMNS):
            row = board.landing(piece, column, rotation)
            if row is None:
                continue
            placement = Placement(piece, column, row, rotation)
            key = (placement.column, placement.row, placement.rotation)
            if key not in seen:
                seen.add(key)
                yield placement


def _cost(board, placement, spec):
    trial = board.copy()
    trial.lock(placement)
    lines = trial.clear()
    heights = trial.heights()
    holes = trial.holes()
    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(COLUMNS - 1))
    cost = (spec.get("holes", 0.9) * holes + spec.get("height", 0.55) * max(heights) +
            spec.get("bump", 0.30) * bumpiness - spec.get("lines", 1.1) * lines)
    reserve = spec.get("reserve")
    if reserve:
        cost += 2.5 * sum(heights[column] for column in reserve)
    if spec.get("parity"):
        cost += spec["parity"] * sum(abs(heights[c] - heights[c + 1]) for c in range(COLUMNS - 1))
    if spec.get("overhang"):
        cost -= spec["overhang"] * trial.overhangs()
    return cost, lines


def _tspin_corners(board, placement):
    """The standard three-corner test, applied after the piece locks."""
    cells = set(placement.cells)
    if placement.piece != "T" or len(cells) != 4:
        return False
    centre = None
    for c, r in cells:
        neighbours = sum((c + dc, r + dr) in cells for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        if neighbours == 3:
            centre = (c, r)
            break
    if centre is None:
        return False
    corners = [(centre[0] + dc, centre[1] + dr) for dc, dr in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
    return sum(board.occupied(c, r) for c, r in corners) >= 3


def _all_positions(board, piece):
    """Every legal placement, including rotation-in positions that a pure drop cannot reach."""
    for rotation in range(4):
        for column in range(COLUMNS):
            for row in range(ROWS):
                if board.fits(piece, column, rotation, row):
                    yield Placement(piece, column, row, rotation)


def _tspin_slot(board):
    """A two-row garbage pocket that only a rotation can fill, if the board can host it."""
    bottom, top = board.rows[0], board.rows[1]
    gaps = [c for c in range(COLUMNS) if bottom[c] is None]
    if len(gaps) != 3 or gaps != list(range(gaps[0], gaps[0] + 3)):
        return None
    if top[gaps[1]] is not None or top[gaps[0]] is None or top[gaps[2]] is None:
        return None
    return gaps[1]


def simulate(seed, archetype="flat", *, queue_length=5):
    """Play one game and return the resulting board, active piece, ghost and queue."""
    check(type(seed) is int and seed >= 0, "finite seed required")
    check(archetype in ARCHETYPES, "unknown archetype")
    spec = ARCHETYPES[archetype]
    rng = random.Random(seed)
    board = _Board()
    bag = _Bag(rng)
    hold = None
    can_hold = True
    stats = {"pieces": 0, "draws": 0, "lines": 0, "tspins": 0, "combos": 0,
             "max_combo": 0, "garbage": 0, "clears": [], "top_out": False}
    combo = 0
    draws = 0

    def next_piece():
        nonlocal draws
        draws += 1
        stats["draws"] = draws
        return bag.next()

    def play(piece, placement, *, force=False):
        nonlocal combo
        trial = board.copy()
        trial.lock(placement)
        tspin = _tspin_corners(trial, placement)
        lines = trial.clear()
        board.rows = trial.rows
        stats["pieces"] += 1
        stats["lines"] += lines
        if lines:
            combo += 1
            stats["combos"] += 1
            stats["max_combo"] = max(stats["max_combo"], combo)
            stats["clears"].append(lines)
        else:
            combo = 0
        if tspin:
            stats["tspins"] += 1
        return lines

    if archetype == "tspin":
        # Send a three-wide bottom gap with a one-wide roof above it. The resulting pocket
        # cannot be entered by a drop, so filling it with a T is a genuine T-spin.
        if board.insert_garbage(4, 1):
            stats["garbage"] += 1
            if board.insert_garbage(3, 3):
                stats["garbage"] += 1
                # Keep playing (without touching the pocket) until a T is drawn, then spin it in.
                for _ in range(7):
                    piece = next_piece()
                    if piece == "T":
                        slot = _tspin_slot(board)
                        if slot is not None:
                            best = None
                            for placement in _all_positions(board, "T"):
                                trial = board.copy()
                                trial.lock(placement)
                                if not _tspin_corners(trial, placement):
                                    continue
                                trial.clear()
                                if best is None or trial.holes() < best[0]:
                                    best = (trial.holes(), placement)
                            if best is not None:
                                play("T", best[1])
                                can_hold = False
                                break
                    # Fill away from the pocket columns.
                    options = [p for p in _candidates(board, piece)
                               if p.column not in (3, 4, 5) and p.column + 2 >= 0]
                    if options:
                        costs = sorted((_cost(board, p, spec)[0], p.column, p.row, p.rotation, p)
                                       for p in options)
                        play(piece, costs[0][4])
            else:
                board.insert_garbage(4, 1)

    if archetype in ("cheese", "garbage", "flat", "dense") and spec.get("garbage"):
        low, high = spec["garbage"]
        count = rng.randint(low, high)
        width_low, width_high = spec.get("hole_width", (1, 1))
        hole = rng.randrange(COLUMNS)
        for _ in range(count):
            width = rng.randint(width_low, width_high)
            if max(board.heights()) >= 14 or not board.insert_garbage(hole, width):
                stats["top_out"] = True
                break
            stats["garbage"] += 1
            hole = (hole + rng.randrange(-2, 3)) % COLUMNS

    low, high = spec["pieces"]
    # Stop where the next five draws are one bag's tail (draws % 7 in {0, 1}). Then the
    # emitted preview is a bag prefix even under the strict bag-aligned instrument, and the
    # active piece is still the piece that genuinely follows the last lock.
    hard_cap = draws + high + 10
    # A bag boundary is where the preview can be a strict bag prefix. Remember the latest
    # boundary so a game that tops out mid-bag can still emit a truthful earlier moment.
    snapshot = None
    while True:
        if draws % 7 in (0, 1):
            snapshot = (board.copy(), list(bag.bag), hold, can_hold,
                        {**stats, "clears": list(stats["clears"])})
        if stats["pieces"] >= low and draws % 7 in (0, 1):
            break
        if draws >= hard_cap or stats["top_out"]:
            break
        piece = next_piece()
        if can_hold and hold is None and rng.random() < 0.18:
            hold, piece = piece, next_piece()
            can_hold = False
        elif can_hold and hold is not None and rng.random() < 0.08:
            hold, piece = piece, hold
            can_hold = False
        options = list(_candidates(board, piece))
        if not options:
            stats["top_out"] = True
            break
        scored = sorted((_cost(board, p, spec)[0], rng.random(), p.column, p.row, p.rotation, p)
                        for p in options)
        chosen = scored[0][5]
        # A T-spin is never forced here; it is detected when the policy happens to create one.
        play(piece, chosen)
        # Leave two empty rows so the next piece can spawn at the top of the visible board.
        if max(board.heights()) >= ROWS - 2:
            stats["top_out"] = True
            break

    if draws % 7 not in (0, 1) and snapshot is not None:
        board, bag_items, hold, can_hold, stats = snapshot
        bag.bag = bag_items
        draws = stats["draws"]
    active_piece = next_piece()
    queue = tuple(bag.next() for _ in range(queue_length))
    height = max(r for _, r in rotated_shape(active_piece, 0)) + 1
    spawn_column, spawn_row = None, ROWS - height
    for column in (3, 4, 2, 5, 1, 6, 0, 7, 8, 9):
        if board.fits(active_piece, column, 0, spawn_row):
            spawn_column = column
            break
    check(spawn_column is not None, "active piece must spawn on an empty row")
    active = Placement(active_piece, spawn_column, spawn_row, 0)
    drop_row = board.landing(active_piece, spawn_column, 0)
    check(drop_row is not None, "ghost must exist for a spawned piece")
    ghost = Placement(active_piece, spawn_column, drop_row, 0)
    return World(tuple(tuple(row) for row in board.rows), active, ghost,
                 queue, hold, archetype, stats)
