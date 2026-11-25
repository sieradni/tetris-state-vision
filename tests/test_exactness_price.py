"""The EXP-047 instrument, controlled before it is trusted.

Three claims are load-bearing and each is checked directly: the support decoder preserves a legal
board untouched, repairs a provably illegal one, and the column-prefix control cannot represent a
covered hole. If any of these failed the price list would be measuring its own bug.
"""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT/"src", ROOT/"scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from exp047_exactness_price import (CELLS, COLUMNS, ROWS, components, decode_prefix,
                                    decode_support, draw_margins, exact, holes, index,
                                    supported, unsupported_components)


def clean_margins(truth, strength=1.5):
    return [(strength if truth[cell] else -strength) for cell in range(CELLS)]


def stack_board(height=6, columns=10):
    """A hole-free column stack of `height` rows over the floor."""
    board = [False]*CELLS
    for row in range(height):
        for column in range(columns):
            board[index(row, column)] = True
    return board


class SupportDecoderTests(unittest.TestCase):
    def test_zero_noise_margins_reproduce_the_truth(self):
        truth = stack_board()
        known = [True]*CELLS
        margins = draw_margins(truth, known, 0.0, 1.0, "s")
        self.assertEqual([value > 0 for value in margins], truth)
        self.assertTrue(exact(margins_to_board(margins), truth, known))

    def test_a_legal_board_is_untouched(self):
        truth = stack_board()
        board = decode_support(clean_margins(truth), [True]*CELLS)
        self.assertEqual(board, truth)
        self.assertTrue(supported(board))

    def test_a_covered_hole_survives_the_support_rule(self):
        # A hole is legal: the cell above it is occupied, so the component reaches the floor.
        truth = stack_board()
        truth[index(2, 4)] = False
        self.assertEqual(holes(truth, [True]*CELLS), 1)
        board = decode_support(clean_margins(truth), [True]*CELLS)
        self.assertEqual(board, truth)
        self.assertFalse(board[index(2, 4)])

    def test_an_illegal_floating_cell_is_repaired(self):
        truth = stack_board()
        truth[index(12, 5)] = True  # nothing beneath it: provably not a play state
        self.assertEqual(len(unsupported_components(truth)), 1)
        board = decode_support(clean_margins(truth), [True]*CELLS)
        self.assertTrue(supported(board))
        self.assertNotEqual(board, truth)

    def test_a_weak_floating_cell_is_removed_when_removal_is_cheaper(self):
        truth = stack_board()
        truth[index(12, 5)] = True
        margins = clean_margins(truth)
        margins[index(12, 5)] = 0.2   # barely occupied, so removal is the cheaper repair
        board = decode_support(margins, [True]*CELLS)
        self.assertFalse(board[index(12, 5)])
        self.assertTrue(supported(board))

    def test_a_confident_floating_cell_is_supported_when_that_is_cheaper(self):
        truth = stack_board()
        truth[index(12, 5)] = True
        margins = clean_margins(truth)
        for row in range(6, 12):
            margins[index(row, 5)] = 0.05   # near-empty but cheap to fill
        board = decode_support(margins, [True]*CELLS)
        self.assertTrue(board[index(12, 5)])
        self.assertTrue(supported(board))

    def test_unknown_cells_are_never_changed(self):
        truth = stack_board()
        truth[index(12, 5)] = True
        margins = clean_margins(truth)
        known = [True]*CELLS
        known[index(7, 5)] = False
        margins[index(7, 5)] = 0.0
        board = decode_support(margins, known)
        self.assertFalse(board[index(7, 5)])


class PrefixControlTests(unittest.TestCase):
    def test_the_prefix_decoder_erases_a_covered_hole(self):
        truth = stack_board()
        truth[index(2, 4)] = False
        board = decode_prefix(clean_margins(truth))
        self.assertFalse(exact(board, truth, [True]*CELLS))
        self.assertTrue(board[index(2, 4)])

    def test_the_prefix_decoder_reproduces_a_hole_free_stack(self):
        truth = stack_board()
        board = decode_prefix(clean_margins(truth))
        self.assertEqual(board, truth)


class NoiseModelTests(unittest.TestCase):
    def test_the_declared_rate_is_the_measured_rate(self):
        truth = stack_board()
        known = [True]*CELLS
        rate, width, trials = 0.10, 1.0, 400
        errors = 0
        for trial in range(trials):
            margins = draw_margins(truth, known, rate, width, f"r{rate}|{trial}")
            errors += sum(1 for cell in range(CELLS)
                          if (margins[cell] > 0) != truth[cell])
        observed = errors/(trials*CELLS)
        # Four standard errors of a binomial at this size, so the check cannot flake.
        self.assertLess(abs(observed-rate), 4*math.sqrt(rate*(1-rate)/(trials*CELLS)))

    def test_noise_is_confined_to_known_cells(self):
        truth = stack_board()
        known = [True]*CELLS
        known[index(3, 3)] = False
        margins = draw_margins(truth, known, 0.15, 1.0, "k")
        self.assertEqual(margins[index(3, 3)], 0.0)


def margins_to_board(margins):
    return [value > 0 for value in margins]


if __name__ == "__main__":
    unittest.main()


class PairedDrawTests(unittest.TestCase):
    """EXP-048's paired design: the same standard draws, scaled to every rate."""

    def setUp(self):
        from exp048_exactness_price import paired_margins, standards_for
        self.paired_margins = paired_margins
        self.standards = standards_for("board|1.0", CELLS, 8)

    def test_lower_rate_shrinks_the_noise_term_monotonically(self):
        truth = stack_board()
        known = [True]*CELLS
        standards = self.standards[0]
        previous = None
        for rate in (0.15, 0.10, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001):
            margins = self.paired_margins(truth, known, rate, 1.0, standards)
            if previous is not None:
                for cell in range(CELLS):
                    if truth[cell]:
                        self.assertGreaterEqual(margins[cell], previous[cell]-1e-12)
                    else:
                        self.assertLessEqual(margins[cell], previous[cell]+1e-12)
            previous = margins

    def test_the_paired_rate_is_the_measured_rate(self):
        truth = stack_board()
        known = [True]*CELLS
        from exp048_exactness_price import standards_for
        rate, trials = 0.05, 300
        errors = 0
        for draw in range(trials):
            # Independent standard draws per trial: reusing a fixed pool would make the check's own
            # samples dependent and its tolerance meaningless.
            standards = standards_for(f"rate-check|{draw}", CELLS, 1)[0]
            margins = self.paired_margins(truth, known, rate, 1.0, standards)
            errors += sum(1 for cell in range(CELLS) if (margins[cell] > 0) != truth[cell])
        observed = errors/(trials*CELLS)
        self.assertLess(abs(observed-rate), 4*math.sqrt(rate*(1-rate)/(trials*CELLS)))


class CrossingSelectorTests(unittest.TestCase):
    """V-281: the crossing is the LAST error still reaching the gate, never the first."""

    def setUp(self):
        from exp049_exactness_price import crossing
        self.crossing = crossing

    def test_the_crossing_is_the_last_passing_point_not_the_first(self):
        block = self.crossing([(0.0001, 0.99), (0.0002, 0.96), (0.0003, 0.94)])
        self.assertTrue(block["reaches"] and block["localised"])
        self.assertGreater(block["per_cell_error"], 0.0002)
        self.assertLess(block["per_cell_error"], 0.0003)

    def test_a_curve_that_never_falls_through_is_unlocalised(self):
        block = self.crossing([(0.0001, 0.99), (0.0002, 0.97)])
        self.assertTrue(block["reaches"])
        self.assertFalse(block["localised"])

    def test_a_curve_that_never_reaches_reports_no_crossing(self):
        block = self.crossing([(0.001, 0.90), (0.002, 0.80)])
        self.assertFalse(block["reaches"])
        self.assertIsNone(block["per_cell_error"])

    def test_the_interpolation_is_monotone_in_the_target(self):
        points = [(0.0001, 0.99), (0.0002, 0.96), (0.0003, 0.94)]
        high = self.crossing(points, 0.98)["per_cell_error"]
        low = self.crossing(points, 0.95)["per_cell_error"]
        self.assertLess(high, low)
