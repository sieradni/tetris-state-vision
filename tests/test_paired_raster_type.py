"""The paired-raster equivalence contract, extended to type and visibility.

The standing visibility contract says two hidden states that render to identical
pixels must produce identical image-supported labels.  For corpus v3 this file
closes the **type** half on the aliasing axis and pins what the **visibility** half
can and cannot reach:

* any two locked pieces that share one ink render byte-identically, so their cells
  must carry identical labels - both ``unknown``, never two different types
  (``test_alias_swap_is_pixel_identical_and_label_identical``);
* the same swap on a palette whose inks are distinct *does* change the pixels and
  does name the piece, so the first test is not vacuous
  (``test_distinct_palette_swap_changes_pixels_and_names_the_type``);
* every client's labels follow its own palette: a type is named exactly when its ink
  names exactly one piece, and only a covered fill may hide a nameable type
  (``test_every_client_labels_a_type_only_when_its_ink_is_unique``);
* v3's occluders hide part of a cell's fill and never a cell's occupancy, so the
  occlusion axis cannot create an unlabelled hidden cell - pinned here so raising an
  occluder's size cannot silently break that
  (``test_v3_occluders_never_hide_occupancy``);
* where the board is not observable at all (perspective), the label is ``board=None``,
  not an empty board: unknown is not empty
  (``test_unobservable_board_is_unknown_not_empty``).

Each test checks its own premise (the pixels really are identical, or really differ)
before it checks the label, so a renderer change that made the pair distinguishable
would fail loudly instead of passing on a stale assumption.
"""

import dataclasses
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tetris_vision.clients import ALL_CLIENTS, TRAIN_CLIENTS, ink_aliases  # noqa: E402
from tetris_vision.play import PIECES, simulate  # noqa: E402
from tetris_vision.render_v3 import (OCCUPANCY_COVER_LIMIT, TYPE_COVER_LIMIT,  # noqa: E402
                                     render_case)

SCENE = 1000
SALT = 7


def _rendered(client, world=None, seed=SCENE):
    world = simulate(seed, "flat", queue_length=5) if world is None else world
    return world, render_case(world, client, SALT, queue_length=5)


def _swap(world, row, column, piece):
    rows = [list(values) for values in world.locked]
    rows[row][column] = piece
    return dataclasses.replace(world, locked=tuple(tuple(values) for values in rows))


def _drawn_over(world):
    return set(world.active.cells) | set(world.ghost.cells)


def _occupied(world):
    return [(row, column, world.locked[row][column])
            for row in range(20) for column in range(10)
            if world.locked[row][column] is not None]


def _aliased_client():
    for client in TRAIN_CLIENTS:
        aliases = ink_aliases(client)
        if any(len(group) > 1 for group in aliases.values()):
            return client
    raise AssertionError("the training zoo no longer contains an aliasing palette")


def _distinct_client():
    for client in TRAIN_CLIENTS:
        aliases = ink_aliases(client)
        if all(len(group) == 1 for group in aliases.values()) and not client.occluders:
            return client
    raise AssertionError("the training zoo no longer contains a distinct-ink palette")


class PairedRasterTypeTests(unittest.TestCase):
    def test_alias_swap_is_pixel_identical_and_label_identical(self):
        client = _aliased_client()
        aliases = ink_aliases(client)
        world, rendered = _rendered(client)
        self.assertIsNotNone(rendered.state.board)
        covered = _drawn_over(world)
        checked = 0
        for row, column, piece in _occupied(world):
            if piece == "G" or (column, row) in covered:
                continue
            alternatives = [other for other in aliases[piece]
                            if other != piece and other != "G"]
            if not alternatives:
                continue
            _, swapped = _rendered(client, _swap(world, row, column, alternatives[0]))
            original = rendered.state.board.rows[row][column]
            twin = swapped.state.board.rows[row][column]
            # Premise first: two different hidden states, one image.
            self.assertEqual(swapped.image.tobytes(), rendered.image.tobytes(),
                             (row, column, piece, alternatives[0]))
            # Then the contract: identical image-supported labels, and unknown type.
            self.assertEqual(original, twin, (row, column, piece))
            self.assertIsNone(original.semantic, (row, column, piece))
            self.assertTrue(original.occupied, (row, column, piece))
            self.assertEqual(original.visibility, "visible", (row, column, piece))
            checked += 1
        self.assertGreater(checked, 0, "no interchangeable locked cell was exercised")

    def test_distinct_palette_swap_changes_pixels_and_names_the_type(self):
        client = _distinct_client()
        aliases = ink_aliases(client)
        world, rendered = _rendered(client)
        covered = _drawn_over(world)
        checked = 0
        for row, column, piece in _occupied(world):
            if piece == "G" or (column, row) in covered:
                continue
            replacement = "I" if piece != "I" else "O"
            if aliases[piece] != (piece,) or aliases[replacement] != (replacement,):
                continue
            _, swapped = _rendered(client, _swap(world, row, column, replacement))
            self.assertNotEqual(swapped.image.tobytes(), rendered.image.tobytes(),
                                (row, column, piece))
            self.assertEqual(rendered.state.board.rows[row][column].semantic, piece)
            self.assertEqual(swapped.state.board.rows[row][column].semantic, replacement)
            checked += 1
        self.assertGreater(checked, 0, "no distinguishable locked cell was exercised")

    def test_every_client_labels_a_type_only_when_its_ink_is_unique(self):
        for client in ALL_CLIENTS:
            aliases = ink_aliases(client)
            world, rendered = _rendered(client)
            if client.perspective:
                self.assertIsNone(rendered.state.board, client.name)
                continue
            named = unknown = empty = 0
            for row in range(20):
                for column in range(10):
                    piece = world.locked[row][column]
                    cell = rendered.state.board.rows[row][column]
                    if piece is None:
                        self.assertFalse(cell.occupied, (client.name, row, column))
                        self.assertIsNone(cell.semantic, (client.name, row, column))
                        empty += 1
                        continue
                    if cell.semantic is None:
                        self.assertTrue(len(aliases[piece]) > 1 or client.occluders,
                                        (client.name, row, column, piece))
                        unknown += 1
                    else:
                        self.assertEqual(cell.semantic, piece, (client.name, row, column))
                        self.assertEqual(len(aliases[piece]), 1, (client.name, piece))
                        self.assertEqual(cell.visibility, "visible",
                                         (client.name, row, column))
                        named += 1
            self.assertEqual(named + unknown + empty, 200, client.name)
            if not client.occluders and not any(len(group) > 1
                                                for group in aliases.values()):
                self.assertEqual(unknown, 0, client.name)

    def test_v3_occluders_never_hide_occupancy(self):
        # Two different reasons make occupancy unknown, and they are separated here: a
        # perspective client's board has no affine lattice at all, so every occupied cell
        # is unknown for geometry; an occluder may only ever hide a cell's *fill*.
        # The counts below are taken from the labels themselves, not from the
        # ``occupancy_unknown`` meta key, which V-198 records as over-counting type-hidden
        # cells as occupancy-unknown until its counter is split.
        exercised = cells_covered = perspectives = unadmitted = 0
        for client in ALL_CLIENTS:
            if not client.occluders:
                continue
            world, rendered = _rendered(client)
            occupied = len(_occupied(world))
            if client.perspective:
                self.assertIsNone(rendered.state.board, client.name)
                # No affine board at all: every occupied cell is unknown for geometry.
                self.assertEqual(rendered.meta["occupancy_unknown"], occupied, client.name)
                if not client.admitted:
                    self.assertNotEqual(rendered.state.decision, "accepted", client.name)
                    unadmitted += 1
                perspectives += 1
                continue
            hidden_cells = [(row, column) for row in range(20) for column in range(10)
                            if rendered.state.board.rows[row][column].occupied is None]
            unnamed = sum(1 for row in rendered.state.board.rows for cell in row
                          if cell.occupied and cell.semantic is None)
            # V-198's standing check: the published occupancy-unknown total is the labels' own
            # count, so a counter merged back with the type-cover branch fails here.
            self.assertEqual(rendered.meta["occupancy_unknown"], len(hidden_cells), client.name)
            if not client.admitted:
                # Review configs are audit-only by construction: their occluders may be
                # opaque enough to hide occupancy, which is one reason they carry no model
                # claim. Whatever they hide must still be labelled unknown, never empty.
                self.assertNotEqual(rendered.state.decision, "accepted", client.name)
                for row, column in hidden_cells:
                    cell = rendered.state.board.rows[row][column]
                    self.assertEqual(cell.visibility, "hidden", (client.name, row, column))
                    self.assertIsNone(cell.semantic, (client.name, row, column))
                unadmitted += 1
                continue
            # An admitted client's occluders hide a fill, never a cell.
            self.assertEqual(hidden_cells, [], client.name)
            self.assertLessEqual(rendered.meta["max_cell_cover"], OCCUPANCY_COVER_LIMIT,
                                 client.name)
            for row in rendered.state.board.rows:
                for cell in row:
                    self.assertNotEqual(cell.visibility, "hidden", client.name)
            self.assertEqual(unnamed,
                             rendered.meta["type_unknown_alias"] +
                             rendered.meta["type_unknown_cover"], client.name)
            exercised += 1
            cells_covered += rendered.meta["cells_occluded"]
        self.assertGreater(exercised, 0, "no obscured affine client was exercised")
        self.assertGreater(perspectives, 0, "the geometry axis is no longer exercised")
        self.assertGreater(unadmitted, 0, "the audit-only review configs vanished")
        # The axis is not vacuous: something is covered, just never a whole cell.
        self.assertGreater(cells_covered, 0)
        self.assertGreater(TYPE_COVER_LIMIT, 0.0)
        self.assertLess(TYPE_COVER_LIMIT, OCCUPANCY_COVER_LIMIT)

    def test_unobservable_board_is_unknown_not_empty(self):
        perspectives = [client for client in ALL_CLIENTS if client.perspective]
        self.assertTrue(perspectives, "the zoo no longer contains a perspective client")
        for client in perspectives:
            _, rendered = _rendered(client)
            self.assertIsNone(rendered.state.board, client.name)
            self.assertNotEqual(rendered.state.decision, "accepted", client.name)
            self.assertEqual(rendered.meta["identifiability"]["known_types"],
                             [piece for piece in PIECES
                              if len(ink_aliases(client)[piece]) == 1], client.name)


if __name__ == "__main__":
    unittest.main()
