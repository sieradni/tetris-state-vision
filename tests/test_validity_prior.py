"""EXP-054's units: the negation families, the crossing rule, the bands and the prior decoder.

The instrument's deciding numbers are read from a bounded run; these tests fix the parts that must
be right before it is allowed to decide anything: a negative family really is a negative, the
crossing selector is the last passing point rather than the first (V-281's lesson), the four bands
are reachable and exhaustive, and the hill climb is deterministic and inert at zero weight.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp054_validity_prior as prior  # noqa: E402

COLUMNS = prior.basis.COLUMNS


def stack(heights):
    """A support-legal board with the declared column heights, bottom-first."""
    board = [False]*prior.basis.CELLS
    for column, height in enumerate(heights):
        for row in range(height):
            board[prior.basis.index(row, column)] = True
    return board


class NegationFamilyTests(unittest.TestCase):
    def test_flips_toggle_between_one_and_six_cells(self):
        import random
        board = stack([4]*COLUMNS)
        for seed in range(20):
            negative = prior.negate(board, "flips", random.Random(seed))
            changed = sum(1 for cell in range(prior.basis.CELLS) if negative[cell] != board[cell])
            self.assertGreaterEqual(changed, 1)
            self.assertLessEqual(changed, 6)

    def test_floating_removes_floor_contact_and_leaves_a_floating_component(self):
        import random
        board = stack([3]*COLUMNS)
        negative = prior.negate(board, "floating", random.Random(3))
        self.assertIsNotNone(negative)
        self.assertFalse(prior.basis.supported(negative))
        self.assertTrue(any(negative))

    def test_floating_refuses_a_board_with_no_components(self):
        import random
        self.assertIsNone(prior.negate([False]*prior.basis.CELLS, "floating", random.Random(1)))

    def test_cluster_toggles_one_contiguous_block(self):
        import random
        board = stack([6]*COLUMNS)
        negative = prior.negate(board, "cluster", random.Random(5))
        changed = [cell for cell in range(prior.basis.CELLS) if negative[cell] != board[cell]]
        self.assertGreaterEqual(len(changed), 4)
        self.assertLessEqual(len(changed), 16)
        rows = {cell//COLUMNS for cell in changed}
        self.assertEqual(len(rows), len(changed)//(len(changed)//len(rows)))
        self.assertEqual(max(rows)-min(rows)+1, len(rows))

    def test_an_unknown_family_is_refused(self):
        import random
        with self.assertRaises(ValueError):
            prior.negate(stack([2]*COLUMNS), "hover", random.Random(0))

    def test_played_boards_are_support_legal(self):
        boards = prior.play_boards([prior.SEED], ("flat",))
        self.assertEqual(len(boards), 1)
        self.assertTrue(prior.basis.supported(boards[0]["occupied"]))


class CrossingAndBandTests(unittest.TestCase):
    def test_the_crossing_is_the_last_point_that_still_passes(self):
        # A decreasing curve through 0.95 between 0.0002 (0.99) and 0.0005 (0.90).
        block = prior.crossing([(0.0002, 0.99), (0.0005, 0.90)])
        self.assertTrue(block["reaches"])
        self.assertTrue(block["localised"])
        self.assertGreater(block["per_cell_error"], 0.0002)
        self.assertLess(block["per_cell_error"], 0.0005)

    def test_a_curve_that_never_reaches_the_target_is_not_extrapolated(self):
        block = prior.crossing([(0.001, 0.5), (0.002, 0.2)])
        self.assertFalse(block["reaches"])
        self.assertIsNone(block["per_cell_error"])

    def test_a_curve_still_passing_at_the_grid_edge_is_unlocalised(self):
        block = prior.crossing([(0.001, 0.99), (0.002, 0.97)])
        self.assertTrue(block["reaches"])
        self.assertFalse(block["localised"])

    def test_the_four_bands_are_reachable(self):
        cases = {
            "prior-reaches-target": 0.006,
            "prior-beats-support": 0.002,
            "prior-below-support": 0.0005,
            "prior-inert": 0.0001,
        }
        identity = {"reaches": True, "per_cell_error": 0.000244949}
        support = {"reaches": True, "per_cell_error": 0.000870657}
        for band, crossing in cases.items():
            block = {"reaches": True, "per_cell_error": crossing}
            self.assertEqual(prior.verdict(block, identity, support)[0], band)

    def test_a_prior_that_never_reaches_is_inert(self):
        band, rule, gains = prior.verdict({"reaches": False, "per_cell_error": None},
                                          {"per_cell_error": 0.000244949},
                                          {"per_cell_error": 0.000870657})
        self.assertEqual(band, "prior-inert")
        self.assertEqual(gains, {})


class DecoderTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(11)
        self.model = prior.build_model()

    def test_zero_weight_reproduces_the_identity_board(self):
        import random
        rng = random.Random(2)
        margins = [rng.gauss(0.0, 2.0) for _ in range(prior.basis.CELLS)]
        known = [True]*prior.basis.CELLS
        decoded = prior.decode_prior(margins, known, self.model, 0.0)
        self.assertEqual(decoded, [value > 0 for value in margins])

    def test_the_decoder_is_deterministic(self):
        import random
        rng = random.Random(7)
        margins = [rng.gauss(0.0, 2.0) for _ in range(prior.basis.CELLS)]
        known = [True]*prior.basis.CELLS
        first = prior.decode_prior(margins, known, self.model, 0.05)
        second = prior.decode_prior(margins, known, self.model, 0.05)
        self.assertEqual(first, second)

    def test_unknown_cells_are_never_flipped(self):
        import random
        rng = random.Random(3)
        margins = [rng.gauss(0.0, 2.0) for _ in range(prior.basis.CELLS)]
        known = [cell % 2 == 0 for cell in range(prior.basis.CELLS)]
        decoded = prior.decode_prior(margins, known, self.model, 0.5)
        for cell in range(prior.basis.CELLS):
            if not known[cell]:
                self.assertEqual(decoded[cell], margins[cell] > 0)

    def test_the_digest_separates_models_and_repeats_for_one(self):
        import torch
        torch.manual_seed(3)
        other = prior.build_model()
        self.assertNotEqual(prior.digest(self.model), prior.digest(other))
        self.assertEqual(prior.digest(self.model), prior.digest(self.model))


class DiscriminationTests(unittest.TestCase):
    def test_auc_is_one_for_a_perfect_separation_and_half_for_a_tie(self):
        self.assertEqual(prior.auc([2.0, 3.0], [0.0, 1.0]), 1.0)
        self.assertEqual(prior.auc([1.0, 1.0], [1.0, 1.0]), 0.5)


if __name__ == "__main__":
    unittest.main()
