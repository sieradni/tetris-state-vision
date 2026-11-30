"""EXP-108's card and instrument, bound to the record they claim to measure.

The family size is a cost decision, so it is checked against the declared rate and ceiling; the bars are
drawn from the tail client's **board** count (V-322); and the per-client control constants are recomputed
from the committed EXP-106 report rather than trusted.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import exp108_basis_span as instrument  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp106-frame-robust-r1.json"
PER_PLACEMENT = 0.1475      # EXP-107's measured rate
DECLARED_WALL = 3900


def card_text():
    """EXP-108b's own text: the card that governs the current pass, not the one it replaces."""
    text = CARDS.read_text(encoding="utf-8")
    return text[text.index("\n## EXP-108b"):]


def replaced_card_text():
    text = CARDS.read_text(encoding="utf-8")
    start = text.index("\n## EXP-108 -")
    return text[start:text.index("\n## EXP-108b")]


def committed_rows():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    return [row for row in report["boards"] if row["truth_supported"]]


class CardTests(unittest.TestCase):
    def test_the_card_carries_every_required_field(self):
        card = card_text()
        for field in ("Question:", "Mechanism:", "Information:", "Generalization:", "Population:",
                      "Admission:", "Kill:", "Cost:", "Disk:", "Learning-path:",
                      "Rejected directions", "Expected outcome", "What it does not touch"):
            self.assertIn(field, card, field)

    def test_the_closed_directions_are_named_closed(self):
        card = card_text()
        for closed in ("EXP-095 to EXP-101", "EXP-099 to EXP-101", "coverage-null", "EXP-107",
                       "EXP-106", "EXP-037", "EXP-038"):
            self.assertIn(closed, card, closed)
        self.assertIn("not re-opened", card)
        self.assertIn("not re-run", card)

    def test_the_card_declares_the_family_and_its_cost(self):
        card = card_text()
        self.assertIn("`36` declared placements", card)
        self.assertIn("3,900", card)
        self.assertIn("3,530", card)
        self.assertIn("4,159", card)

    def test_the_card_replaces_exp108_and_says_why(self):
        card = card_text()
        self.assertIn("replaces EXP-108", card)
        self.assertIn("V-324", card)
        self.assertIn("446", card)
        self.assertIn("444", card)

    def test_the_replaced_card_is_untouched_history(self):
        old = replaced_card_text()
        self.assertIn("## EXP-108 -", old)
        self.assertNotIn("EXP-108b", old)


class FamilyTests(unittest.TestCase):
    def test_the_family_is_four_pitch_pairs_by_nine_origins(self):
        self.assertEqual(len(instrument.PITCH), 4)
        self.assertEqual(len(instrument.ORIGINS), 9)
        self.assertEqual(instrument.CANDIDATE_COUNT, 36)
        self.assertEqual(len(set(instrument.CANDIDATES)), 36)

    def test_the_pitch_pairs_are_the_measured_reciprocals(self):
        # EXP-107's cause probe: pitch ratios 0.983017 (u) and 0.993072 (v).
        self.assertAlmostEqual(instrument.PITCH[1][0], round(1 / 0.983017, 3), 3)
        self.assertAlmostEqual(instrument.PITCH[1][1], round(1 / 0.993072, 3), 3)
        self.assertIn((1.0, 1.0), instrument.PITCH)

    def test_every_origin_is_the_stage_or_one_declared_radius(self):
        for du, dv in instrument.ORIGINS:
            self.assertIn(instrument.radius_of(du, dv), (0.0, 0.6))
        self.assertEqual(sum(1 for du, dv in instrument.ORIGINS if (du, dv) == (0.0, 0.0)), 1)

    def test_scaling_moves_the_basis_and_not_the_origin(self):
        lattice = channel.Lattice((100.0, 200.0), (10.0, 0.0), (0.0, 10.0))
        moved = instrument.at(1.017, 1.007, 0.5, -0.5)(lattice)
        self.assertTrue(np.allclose(moved.origin, (105.0, 195.0)))
        self.assertTrue(np.allclose(moved.u, (10.17, 0.0)))
        self.assertTrue(np.allclose(moved.v, (0.0, 10.07)))

    def test_the_family_never_contains_the_granted_lattice(self):
        source = (ROOT / "scripts" / "exp108_basis_span.py").read_text(encoding="utf-8")
        self.assertIn("feature_cube(pixels, stage)", source)
        self.assertIn("channel.rich_features(pixels, truth)", source)


class BudgetTests(unittest.TestCase):
    def test_the_admitted_family_fits_the_declared_ceiling(self):
        placements = instrument.CANDIDATE_COUNT * 444 + instrument.CANDIDATE_COUNT * 30
        placements += len(instrument.FALLOFF) * (444 + 30)
        fixed = 87 + 30 + 104 + 200
        estimate = placements * PER_PLACEMENT + fixed
        self.assertLess(estimate, DECLARED_WALL)
        self.assertLess(estimate, 3400, "the card must keep a real margin under its wall")

    def test_the_next_rung_would_not_fit(self):
        # The card refuses 45 and 54 placements on cost; both must price above the wall.
        for count in (45, 54):
            placements = count * 444 + count * 30 + len(instrument.FALLOFF) * (444 + 30)
            self.assertGreater(placements * PER_PLACEMENT + 421, 3400)


class LadderTests(unittest.TestCase):
    def test_the_bars_come_from_the_board_count_not_the_granted_count(self):
        self.assertEqual(instrument.CLIENT_BOARDS["console_tv_v4"], 145)
        self.assertEqual(instrument.TAIL_BOARDS, 145)
        self.assertEqual(instrument.TAIL_GATE_BOARDS, 138)
        self.assertEqual(instrument.TAIL_MOVE_BOARDS, 14)
        self.assertEqual(instrument.TAIL_CARRY_BOARDS, 69)

    def test_the_card_states_the_same_bars(self):
        card = card_text()
        for bar in ("`138`", "`14`", "`69`"):
            self.assertIn(bar, card, bar)

    def test_the_client_board_counts_are_the_reachable_census(self):
        self.assertEqual(sum(instrument.CLIENT_BOARDS.values()), 444)
        self.assertEqual(sum(instrument.CLIENT_ROWS.values()), 446)
        self.assertEqual(instrument.CONTROL_REPRESENTABLE, 444)
        self.assertEqual(instrument.CONTROL_BOARDS, 446)


class ControlTests(unittest.TestCase):
    def test_the_per_client_constants_equal_the_committed_report(self):
        rows = committed_rows()
        for client, (stage, granted) in instrument.CONTROL_BY_CLIENT.items():
            group = [row for row in rows if row["client"] == client]
            self.assertEqual(sum(1 for row in group if row["c_exact"]), stage, client)
            self.assertEqual(sum(1 for row in group if row["c_granted_exact"]), granted, client)

    def test_the_per_client_counts_sum_to_the_pooled_control(self):
        self.assertEqual(sum(pair[0] for pair in instrument.CONTROL_BY_CLIENT.values()),
                         instrument.CONTROL_STAGE)
        self.assertEqual(sum(pair[1] for pair in instrument.CONTROL_BY_CLIENT.values()),
                         instrument.CONTROL_GRANTED_REPRESENTABLE)
        self.assertEqual(instrument.CONTROL_GRANTED,
                         instrument.CONTROL_GRANTED_REPRESENTABLE + 1)

    def test_the_two_denominators_are_kept_apart(self):
        # `301` is an all-rows numerator and `300` its value on the scored census; a report that
        # prints `301/444` is mixing the two (V-324).
        rows = committed_rows()
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(sum(1 for row in report["boards"] if row["c_granted_exact"]),
                         instrument.CONTROL_GRANTED)
        self.assertEqual(sum(1 for row in rows if row["c_granted_exact"]),
                         instrument.CONTROL_GRANTED_REPRESENTABLE)
        # EXP-106's committed rows carry the stage flag as `c_exact`.
        self.assertEqual(sum(1 for row in report["boards"] if row["c_exact"]),
                         instrument.CONTROL_STAGE)

    def test_the_client_rows_are_recomputed_from_the_committed_report(self):
        rows = json.loads(REPORT.read_text(encoding="utf-8"))["boards"]
        for client, count in instrument.CLIENT_ROWS.items():
            self.assertEqual(sum(1 for row in rows if row["client"] == client), count, client)
        for client, count in instrument.CLIENT_BOARDS.items():
            self.assertEqual(sum(1 for row in rows
                                 if row["client"] == client and row["truth_supported"]),
                             count, client)

    def test_the_report_carries_both_denominators_and_their_sums(self):
        source = (ROOT / "scripts" / "exp108_basis_span.py").read_text(encoding="utf-8")
        for key in ('"denominators"', '"representable"', '"stage_exact_all"',
                    '"granted_exact_all"', '"sums"'):
            self.assertIn(key, source, key)

    def test_the_control_is_refused_before_any_arm_is_scored(self):
        source = (ROOT / "scripts" / "exp108_basis_span.py").read_text(encoding="utf-8")
        self.assertIn('"status": "scored" if control["passed"] else "void"', source)
        self.assertIn('verdict = "basis-refusal"', source)


class SelectorTests(unittest.TestCase):
    def test_the_selector_is_the_same_form_and_reads_features_only(self):
        model = instrument.build_selector()(channel.RICH_WIDTH)
        shapes = [(name, tuple(parameter.shape)) for name, parameter in model.named_parameters()]
        self.assertEqual(shapes[0][1], (instrument.SELECTOR_HIDDEN, channel.RICH_WIDTH))
        self.assertEqual(int(sum(parameter.numel() for parameter in model.parameters())), 645)

    def test_the_selector_population_is_disjoint_from_the_census(self):
        source = (ROOT / "scripts" / "exp108_basis_span.py").read_text(encoding="utf-8")
        self.assertIn("[fit_groups:fit_groups + select_groups]", source)
        self.assertIn("int(np.argmin(wrong))", source)


class ReportContractTests(unittest.TestCase):
    def test_every_arm_is_reported_per_client(self):
        source = (ROOT / "scripts" / "exp108_basis_span.py").read_text(encoding="utf-8")
        for key in ("c_stage_exact", "c_granted_exact", "reach_exact", "best_candidate_error",
                    "s_exact", "s_error", "selector_pitch", "falloff_exact"):
            self.assertIn(f'"{key}"', source, key)

    def test_the_family_is_tabulated_whole(self):
        source = (ROOT / "scripts" / "exp108_basis_span.py").read_text(encoding="utf-8")
        self.assertIn('"family": family', source)
        self.assertIn("family[client][name]", source)


if __name__ == "__main__":
    unittest.main()
