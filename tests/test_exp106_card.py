"""EXP-106's pre-registration, pinned as a contract rather than as prose.

The card is only a promise until something fails when it is weakened, so these tests read the committed
card and the instrument it names and fail if a declared section, the band, a bar or a verdict disappears
from either side. They do not run the trial: no fit, no receipt, no metric.
"""
import inspect
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import exp083_pixel_channel as channel  # noqa: E402
import exp106_frame_robust as trial  # noqa: E402

CARDS = (ROOT / "docs" / "EXPERIMENT_CARDS.md").read_text(encoding="utf-8")
REQUIRED_SECTIONS = (
    "- Question:", "- Mechanism:", "- Information:", "- Generalization:", "- Population:",
    "- Arms and controls:", "- Metric:", "- Kill:", "- Cheapest instrument:", "- Cost:",
    "- Disk:", "- Learning-path:", "- Expected outcome,",
)


def card_text():
    start = CARDS.index("## EXP-106 ")
    rest = CARDS[start + 3:]
    end = rest.find("\n## EXP-")
    return CARDS[start:] if end < 0 else CARDS[start:start + 3 + end]


class CardTests(unittest.TestCase):
    def test_the_card_exists_once(self):
        self.assertEqual(CARDS.count("## EXP-106 "), 1)

    def test_every_required_section_is_present(self):
        text = card_text()
        for section in REQUIRED_SECTIONS:
            with self.subTest(section=section):
                self.assertIn(section, text)

    def test_the_card_is_pre_registered_and_declares_its_verdicts(self):
        text = card_text()
        self.assertIn("pre-registered before any EXP-106 receipt exists", text)
        for verdict in ("`frame-robust-carries`", "`frame-robust-moves`",
                        "`frame-robust-trades-read`", "`frame-robust-inert`",
                        "`frame-robust-refusal`"):
            with self.subTest(verdict=verdict):
                self.assertIn(verdict, text)

    def test_the_card_states_the_bands_and_bars_the_code_uses(self):
        text = card_text()
        self.assertIn(f"`{trial.BAND_ORIGIN}`", text)
        self.assertIn(f"`{trial.BAND_PITCH * 100:.1f}%`", text)
        self.assertIn(f"`{trial.MOVE_BOARDS}`", text)
        self.assertIn(f"`{trial.CARRY_BOARDS}`", text)
        self.assertIn(f"`{trial.GRANTED_FLOOR}`", text)
        self.assertIn("`--memory-mib 3072 --wall-seconds 2400 --work-items 446`", text)


class ArithmeticTests(unittest.TestCase):
    def test_the_bars_are_the_declared_fractions_of_the_gate_gap(self):
        # 95% of 446 boards is 423.7, so the gate is 424 and the gap from the control's 34 is 390.
        self.assertEqual(trial.GATE_BOARDS, int(math.ceil(0.95 * 446)))
        self.assertEqual(trial.GAP, trial.GATE_BOARDS - trial.CONTROL_STAGE)
        self.assertEqual(trial.MOVE_BOARDS,
                         trial.CONTROL_STAGE + int(math.ceil(0.10 * trial.GAP)))
        self.assertEqual(trial.CARRY_BOARDS,
                         trial.CONTROL_STAGE + int(math.ceil(0.50 * trial.GAP)))
        self.assertEqual(trial.MOVE_BOARDS, 73)
        self.assertEqual(trial.CARRY_BOARDS, 229)

    def test_the_no_loss_check_is_the_records_own_margin(self):
        self.assertEqual(trial.GRANTED_FLOOR, 301 - 15)
        self.assertEqual(trial.GRANTED_ERROR_CEILING, round(0.003845 * 1.15, 6))

    def test_exactness_and_error_are_the_declared_quantities(self):
        block = {"true_positive": 2, "false_positive": 0, "false_negative": 0,
                 "true_negative": 198, "known_cells": 200}
        self.assertTrue(trial.exact_from_counts(block))
        self.assertEqual(trial.wrong_of(block), 0.0)
        self.assertFalse(trial.exact_from_counts({**block, "false_negative": 1}))
        self.assertAlmostEqual(trial.wrong_of({**block, "true_negative": 197,
                                               "false_negative": 1}), 1 / 200)


class BandTests(unittest.TestCase):
    def lattice(self):
        return channel.Lattice(np.array([3.0, 5.0]), np.array([20.0, 0.0]),
                               np.array([0.0, 22.0]))

    def test_the_band_is_sub_cell_on_both_axes_and_keeps_the_labels_meaningful(self):
        # A draw outside half a cell would sample the neighbouring cell's occupancy under this cell's
        # label; the band is declared sub-cell so that can never happen.
        for du, dv, pitch in trial.DRAWS:
            with self.subTest(draw=(du, dv, pitch)):
                self.assertLessEqual(abs(du), 0.35)
                self.assertLessEqual(abs(dv), 0.35)
                self.assertLessEqual(abs(pitch), 0.006)
                self.assertLess(max(abs(du), abs(dv)), 0.5)

    def test_the_identity_draw_is_first_and_the_band_has_both_signs(self):
        self.assertEqual(trial.DRAWS[0], (0.0, 0.0, 0.0))
        self.assertTrue(any(pitch > 0 for _, _, pitch in trial.DRAWS))
        self.assertTrue(any(pitch < 0 for _, _, pitch in trial.DRAWS))
        self.assertEqual(len({(du, dv) for du, dv, _ in trial.DRAWS}), len(trial.DRAWS))

    def test_the_sampler_is_deterministic_and_reads_no_label(self):
        first, second = trial.jittered(self.lattice()), trial.jittered(self.lattice())
        self.assertEqual(len(first), len(trial.DRAWS))
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left.origin, right.origin)
            np.testing.assert_array_equal(left.u, right.u)
            np.testing.assert_array_equal(left.v, right.v)
        parameters = list(inspect.signature(trial.band_lattice).parameters)
        self.assertEqual(parameters, ["lattice", "du", "dv", "pitch"])

    def test_every_draw_carries_the_same_cell_labels(self):
        # The band stacks one row per draw per cell; tiling must keep each draw's labels identical,
        # so a misregistered observation never becomes a differently labelled cell.
        board = np.arange(200) % 2 == 0
        stacked = np.tile(board, len(trial.DRAWS))
        self.assertEqual(len(stacked), 200 * len(trial.DRAWS))
        for draw in range(len(trial.DRAWS)):
            np.testing.assert_array_equal(stacked[draw * 200:(draw + 1) * 200], board)

    def test_an_origin_draw_moves_the_basis_and_a_pitch_draw_moves_the_pitch(self):
        lattice = self.lattice()
        moved = trial.band_lattice(lattice, 0.35, -0.35, 0.0)
        np.testing.assert_allclose(moved.origin,
                                   lattice.origin + 0.35 * lattice.u - 0.35 * lattice.v)
        np.testing.assert_allclose(moved.u, lattice.u)
        pitched = trial.band_lattice(lattice, 0.0, 0.0, 0.006)
        np.testing.assert_allclose(pitched.u, lattice.u * 1.006)
        np.testing.assert_allclose(pitched.v, lattice.v * 1.006)
        np.testing.assert_allclose(pitched.origin, lattice.origin)


class WiringTests(unittest.TestCase):
    def test_the_declared_fit_population_is_the_one_that_is_built(self):
        # V-320: the builder read the module constant, so --smoke fitted the full population. The
        # declared size is a parameter and this fails if it stops reaching the builder.
        seen = []

        def load(group, view, split):
            seen.append((group, view, split))
            raise RuntimeError("stop after recording the group")

        with self.assertRaises(RuntimeError):
            trial.fit_population(load, fit_groups=1)
        self.assertTrue(seen)
        self.assertEqual({group for group, _, _ in seen}, {seen[0][0]})
        self.assertTrue(all(split == "training" for _, _, split in seen))

    def test_every_arm_declares_the_frames_it_measures(self):
        # V-321: arms that measure one frame must not carry empty lists for the others.
        self.assertEqual(trial.FRAMES_BY_ARM["C"], trial.ALL_FRAMES)
        self.assertEqual(trial.FRAMES_BY_ARM["J"], trial.ALL_FRAMES)
        self.assertEqual(trial.FRAMES_BY_ARM["C_M"], ("stage",))
        self.assertEqual(trial.FRAMES_BY_ARM["J_M"], ("stage",))
        self.assertEqual(set(trial.FRAMES_BY_ARM), set(trial.ARMS))


class PopulationTests(unittest.TestCase):
    def test_the_census_and_fit_populations_are_the_committed_ones(self):
        self.assertEqual((trial.FIT_GROUPS, trial.VIEWS), (64, (0, 1, 2)))
        self.assertEqual(trial.CENSUS_GROUPS, 200)
        self.assertEqual((trial.CONTROL_BOARDS, trial.CONTROL_STAGE,
                          trial.CONTROL_GRANTED), (446, 34, 301))
        self.assertEqual(len(trial.DRAWS), 5)

    def test_every_frame_is_declared_once_and_marginalisation_uses_five_of_them(self):
        names = [name for name, _, _ in trial.FRAMES]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[0], "stage")
        self.assertTrue(set(trial.MARGINAL).issubset(set(names)))
        self.assertEqual(len(trial.MARGINAL), 5)
        self.assertEqual(trial.ALL_FRAMES[0], "granted")
        self.assertEqual(set(trial.ALL_FRAMES[1:]), set(names))

    def test_the_instrument_declares_the_committed_recipe(self):
        self.assertIs(trial.channel.fit_mlp.__module__, "exp083_pixel_channel")
        self.assertEqual((channel.MLP_STEPS, channel.MLP_HIDDEN), (2000, 64))


if __name__ == "__main__":
    unittest.main()
