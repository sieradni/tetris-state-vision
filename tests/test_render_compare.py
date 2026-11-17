"""Contracts for the EXP-003 render-and-compare instrument.

The instrument is only admissible if its three load-bearing conventions are pinned: the
canonical raster's top-down rows map back to bottom-first board rows, the residual is zero for an
identical image and charges exactly the cell that differs, and recovery is scored against the
*image-supported* labels so an aliased client is never charged for a type its pixels cannot name.
The search is checked against a synthetic renderer, so the loop's convergence is a contract that
does not depend on the real renderer's speed.
"""

import random
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.clients import PIECES, TRAIN_CLIENTS, ink_aliases  # noqa: E402
from tetris_vision.render_compare import (CANONICAL_TOP, CELL_VALUES, COLUMNS,  # noqa: E402
                                          PIECE_ORDER, PIXELS_PER_CELL, ROWS, board_interior,
                                          cell_matches, cell_residuals, distinguishable,
                                          gradient_search, label_rows, perturbation, residual,
                                          site_matches)
from tetris_vision.refine import canonical_shape  # noqa: E402
from tetris_vision.state import Board, Cell, Lattice  # noqa: E402

ROW_STRIDE = COLUMNS * PIXELS_PER_CELL


def raster(painter=None):
    """A blank canonical raster, optionally painted cell by cell in board coordinates."""
    height, width = canonical_shape()
    image = torch.zeros((1, 3, height, width), dtype=torch.float32)
    if painter is not None:
        painter(image)
    return image


def paint(image, column, row, value):
    """Paint board cell ``(column, row)`` - bottom-first - in the raster's own top-down rows."""
    top = CANONICAL_TOP + (ROWS - 1 - row) * PIXELS_PER_CELL
    left = CANONICAL_TOP + column * PIXELS_PER_CELL
    image[..., top:top + PIXELS_PER_CELL, left:left + PIXELS_PER_CELL] = value


def labels_from(rows):
    return tuple(tuple((value is not None, value) for value in row) for row in rows)


class DeclarationContractTests(unittest.TestCase):
    def test_the_declared_value_space_mirrors_the_generator_order(self):
        # The read path may not import a generation module, so the order is written out; the
        # order is part of the receipt's declaration and must not drift silently.
        self.assertEqual(PIECE_ORDER, PIECES)
        self.assertEqual(CELL_VALUES, (None,) + PIECES)
        self.assertEqual(len(set(CELL_VALUES)), 8)


class GeometryContractTests(unittest.TestCase):
    def test_board_interior_is_the_declared_board_size(self):
        interior = board_interior(raster())
        self.assertEqual(tuple(interior.shape[-2:]), (ROWS * PIXELS_PER_CELL,
                                                      COLUMNS * PIXELS_PER_CELL))

    def test_identical_images_are_zero_residual(self):
        image = raster(lambda canvas: paint(canvas, 3, 5, 1.0))
        self.assertEqual(residual(image, raster(None)) > 0.0, True)
        self.assertEqual(residual(image, image.clone()), 0.0)

    def test_per_cell_residuals_use_bottom_first_board_rows(self):
        # One painted cell must localize at its board coordinate, not its raster row: the
        # raster is top-down, so a bug here would report row 19 - 5.
        capture = raster(lambda canvas: paint(canvas, 3, 5, 1.0))
        grid = cell_residuals(capture, raster(None))
        self.assertEqual(len(grid), ROWS)
        self.assertEqual(len(grid[0]), COLUMNS)
        hottest = max((grid[row][column], column, row)
                      for row in range(ROWS) for column in range(COLUMNS))
        self.assertEqual((hottest[1], hottest[2]), (3, 5))
        self.assertAlmostEqual(hottest[0], 1.0, places=6)
        self.assertEqual(sum(1 for row in grid for value in row if value > 0), 1)

    def test_one_painted_cell_moves_the_global_residual_by_one_two_hundredth(self):
        capture = raster(lambda canvas: paint(canvas, 0, 0, 1.0))
        self.assertAlmostEqual(residual(capture, raster(None)), 1.0 / 200.0, places=9)


class LabelContractTests(unittest.TestCase):
    def test_site_matches_accept_any_piece_where_the_client_aliases_the_type(self):
        labels = (((True, None), (True, "T"), (False, None)),)
        rows = (("Z", "T", None),)
        sites = [{"column": 0, "row": 0, "kind": "removed"},
                 {"column": 1, "row": 0, "kind": "retyped"},
                 {"column": 2, "row": 0, "kind": "removed"}]
        self.assertEqual(site_matches(rows, labels, sites), [True, True, True])
        rows = (("Z", "L", "I"),)
        self.assertEqual(site_matches(rows, labels, sites), [True, False, False])

    def test_cell_matches_counts_all_two_hundred_cells(self):
        rows = (("T", None, "G"),)
        labels = (((True, None), (False, None), (True, "G")),)
        self.assertEqual(cell_matches(rows, labels), 3)

    def test_named_types_are_the_single_ink_types_of_the_client(self):
        for client in TRAIN_CLIENTS:
            aliases = ink_aliases(client)
            named = distinguishable(aliases)
            for piece in ("I", "O", "T", "S", "Z", "J", "L"):
                self.assertEqual(piece in named, len(aliases[piece]) == 1)
        # A monochrome palette names no type at all, and a distinct palette names every type.
        by_name = {client.name: client for client in TRAIN_CLIENTS}
        self.assertEqual(distinguishable(ink_aliases(by_name["handheld_dmg"])), ())
        self.assertEqual(len(distinguishable(ink_aliases(by_name["web_clean"]))), 7)


class PerturbationContractTests(unittest.TestCase):
    def board(self, rows):
        return Board(tuple(tuple(Cell(value is not None, value) for value in row)
                           for row in rows), None)

    def test_perturbation_removes_one_observable_cell_and_retypes_one_named_cell(self):
        rows = [[None] * COLUMNS for _ in range(ROWS)]
        rows[0][0] = "T"
        rows[0][1] = "L"
        rows[1][0] = "O"
        labels = labels_from(rows)
        for seed in range(16):
            perturbed, sites = perturbation(rows, labels, random.Random(seed), {"T", "L", "O"})
            self.assertEqual(len(sites), 2)
            self.assertEqual(sites[0]["kind"], "removed")
            self.assertIsNone(perturbed[sites[0]["row"]][sites[0]["column"]])
            self.assertEqual(sites[1]["kind"], "retyped")
            site = sites[1]
            self.assertIn(perturbed[site["row"]][site["column"]], {"T", "L", "O"})
            self.assertNotEqual(perturbed[site["row"]][site["column"]],
                                rows[site["row"]][site["column"]])
            # Nothing else moves.
            self.assertEqual(sum(1 for row in rows for value in row if value),
                             sum(1 for row in perturbed for value in row if value) + 1)

    def test_perturbation_is_a_function_of_its_random_stream(self):
        rows = [[None] * COLUMNS for _ in range(ROWS)]
        rows[0][0], rows[0][1], rows[2][3] = "T", "L", "O"
        labels = labels_from(rows)
        first = perturbation(rows, labels, random.Random(7), {"T", "L", "O"})
        second = perturbation(rows, labels, random.Random(7), {"T", "L", "O"})
        self.assertEqual(first, second)

    def test_aliased_client_carries_the_removal_site_only(self):
        rows = [[None] * COLUMNS for _ in range(ROWS)]
        rows[0][0], rows[0][1] = "T", "L"
        labels = tuple(tuple((value is not None, None) for value in row) for row in rows)
        _, sites = perturbation(rows, labels, random.Random(3), set())
        self.assertEqual([site["kind"] for site in sites], ["removed"])

    def test_garbage_cells_are_never_perturbed(self):
        rows = [[None] * COLUMNS for _ in range(ROWS)]
        rows[0][0] = "G"
        labels = labels_from(rows)
        with self.assertRaises(ValueError):
            perturbation(rows, labels, random.Random(0), {"T"})


class SearchContractTests(unittest.TestCase):
    def synthetic_renderer(self):
        colours = {value: index / 8.0 for index, value in enumerate(CELL_VALUES)}

        def render(rows):
            image = raster()
            for row in range(ROWS):
                for column in range(COLUMNS):
                    value = rows[row][column]
                    if value is not None:
                        paint(image, column, row, colours[value])
            return image

        return render

    def test_the_loop_recovers_two_moved_cells_without_reading_the_truth(self):
        truth = [[None] * COLUMNS for _ in range(ROWS)]
        truth[0][0], truth[0][1], truth[1][0], truth[2][4] = "T", "O", "I", "S"
        start = [list(row) for row in truth]
        start[0][0] = None          # removed cell
        start[2][4] = "L"           # wrong piece
        render = self.synthetic_renderer()
        capture = render(truth)
        self.assertGreater(residual(capture, render(start)), 0.0)
        result = gradient_search(render, capture, start, steps=2, propose=4)
        self.assertEqual(result["rows"], truth)
        self.assertEqual(residual(capture, render(result["rows"])), 0.0)
        self.assertEqual(len(result["trace"]), 2)
        self.assertLessEqual(result["renders"], 1 + 2 * 4 * 7)

    def test_the_loop_stops_when_no_scan_improves(self):
        truth = [[None] * COLUMNS for _ in range(ROWS)]
        truth[0][0] = "T"
        render = self.synthetic_renderer()
        result = gradient_search(render, render(truth), truth, steps=2, propose=4)
        self.assertEqual(result["trace"], [])
        # A scan that finds nothing still paid for its proposals.
        self.assertEqual(result["renders"], 1 + 4 * 7)


if __name__ == "__main__":
    unittest.main()
