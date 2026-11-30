"""EXP-107's card and instrument, bound to the record they claim to measure.

The card is a pre-registration: its ladder, its candidate ladder and its per-client control constants are
fixed before the pass, and this contract fails if any of them drifts from the committed report they are
derived from. The instrument's own wiring is pinned too - the stage is candidate zero, no candidate is a
label, and the selector is scored over exactly the declared placements.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import exp107_tail_client as instrument  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp106-frame-robust-r1.json"


def card_text():
    text = CARDS.read_text(encoding="utf-8")
    start = text.index("\n## EXP-107")
    return text[start:]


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

    def test_the_card_states_the_cause_it_will_measure(self):
        card = card_text()
        self.assertIn("information deficit", card)
        self.assertIn("detection failure", card)
        self.assertIn("refinement", card)

    def test_the_card_rejects_the_closed_directions_by_name(self):
        card = card_text()
        for closed in ("EXP-095 to EXP-101", "EXP-106", "EXP-037", "EXP-038", "coverage-null"):
            self.assertIn(closed, card, closed)
        self.assertIn("not re-run as though open", card)

    def test_the_card_names_the_declared_information_source_and_its_cost(self):
        card = card_text()
        self.assertIn("multi-candidate feature set", card)
        self.assertIn("`13x` the feature", card)


class LadderTests(unittest.TestCase):
    def test_the_client_board_counts_are_the_reachable_census(self):
        self.assertEqual(sum(instrument.CLIENT_BOARDS.values()), 444)
        self.assertEqual(instrument.TAIL_BOARDS, instrument.CLIENT_BOARDS["console_tv_v4"])
        self.assertEqual(instrument.TAIL_BOARDS, 145)

    def test_the_bars_follow_from_the_control_count(self):
        self.assertEqual(instrument.TAIL_GATE_BOARDS, 138)
        self.assertEqual(instrument.TAIL_GAP, 138)
        self.assertEqual(instrument.TAIL_MOVE_BOARDS, 14)
        self.assertEqual(instrument.TAIL_CARRY_BOARDS, 69)

    def test_the_card_states_the_same_bars(self):
        card = card_text()
        for bar in ("`138`", "`14`", "`69`"):
            self.assertIn(bar, card, bar)

    def test_the_ladder_is_recomputed_not_copied(self):
        gate = int(np.ceil(instrument.GATE_RATE * instrument.CLIENT_BOARDS[
            instrument.TAIL_CLIENT]))
        gap = gate - instrument.CONTROL_BY_CLIENT[instrument.TAIL_CLIENT][0]
        self.assertEqual(gate, instrument.TAIL_GATE_BOARDS)
        self.assertEqual(int(np.ceil(0.10 * gap)), instrument.TAIL_MOVE_BOARDS)
        self.assertEqual(int(np.ceil(0.50 * gap)), instrument.TAIL_CARRY_BOARDS)


class CandidateTests(unittest.TestCase):
    def test_the_stage_is_candidate_zero_and_carries_no_label(self):
        self.assertEqual(instrument.CANDIDATES[0], (0.0, 0.0))
        self.assertEqual(instrument.radius_of(0), 0.0)

    def test_every_candidate_is_declared_and_distinct(self):
        self.assertEqual(len(instrument.CANDIDATES), 13)
        self.assertEqual(len(set(instrument.CANDIDATES)), 13)
        self.assertEqual({instrument.radius_of(index) for index in range(13)},
                         {0.0, 0.5, 2.0, 8.0})

    def test_no_candidate_is_the_granted_lattice(self):
        # A candidate is an offset from the stage; the granted lattice is never expressible here
        # without knowing the stage's own error, which the instrument never passes in.
        for du, dv in instrument.CANDIDATES:
            self.assertLessEqual(max(abs(du), abs(dv)), 8.0)

    def test_a_displacement_moves_the_origin_by_whole_cells_only(self):
        lattice = channel.Lattice((100.0, 200.0), (10.0, 0.0), (0.0, 10.0))
        moved = instrument.at(lattice, 2.0, -0.5)
        self.assertTrue(np.allclose(moved.origin, (120.0, 195.0)))
        self.assertTrue(np.allclose(moved.u, lattice.u))
        self.assertTrue(np.allclose(moved.v, lattice.v))

    def test_the_cube_is_built_from_the_stage_lattice(self):
        source = (ROOT / "scripts" / "exp107_tail_client.py").read_text(encoding="utf-8")
        self.assertIn("feature_cube(pixels, stage)", source)
        self.assertIn("channel.rich_features(pixels, truth)", source)


class SelectorTests(unittest.TestCase):
    def test_the_selector_reads_features_and_not_the_read_output(self):
        model = instrument.build_selector()(channel.RICH_WIDTH)
        shapes = [(name, tuple(parameter.shape))
                  for name, parameter in model.named_parameters()]
        self.assertEqual(shapes[0][1], (instrument.SELECTOR_HIDDEN, channel.RICH_WIDTH))
        self.assertEqual(int(sum(parameter.numel() for parameter in model.parameters())), 645)

    def test_the_selector_population_is_disjoint_from_the_census(self):
        self.assertEqual(instrument.SELECT_GROUPS, 22)
        self.assertEqual(instrument.FIT_GROUPS, 64)
        # The selector's groups start where the read's fit population ends.
        source = (ROOT / "scripts" / "exp107_tail_client.py").read_text(encoding="utf-8")
        self.assertIn("[fit_groups:fit_groups + select_groups]", source)

    def test_the_selector_label_is_a_candidate_index(self):
        source = (ROOT / "scripts" / "exp107_tail_client.py").read_text(encoding="utf-8")
        self.assertIn("int(np.argmin(wrong))", source)
        self.assertIn("cross_entropy", (ROOT / "scripts" / "exp107_tail_client.py").read_text(
            encoding="utf-8"))


class ControlTests(unittest.TestCase):
    def test_the_per_client_constants_equal_the_committed_report(self):
        rows = committed_rows()
        for client, (stage, granted) in instrument.CONTROL_BY_CLIENT.items():
            group = [row for row in rows if row["client"] == client]
            self.assertEqual(sum(1 for row in group if row["c_exact"]), stage, client)
            self.assertEqual(sum(1 for row in group if row["c_granted_exact"]), granted, client)

    def test_the_per_client_counts_sum_to_the_pooled_control(self):
        stage = sum(pair[0] for pair in instrument.CONTROL_BY_CLIENT.values())
        granted = sum(pair[1] for pair in instrument.CONTROL_BY_CLIENT.values())
        self.assertEqual(stage, instrument.CONTROL_STAGE)
        # `301` is over `446` rows; one granted-exact board carries an unsupported truth, so the
        # `444` representable boards carry `300`.
        self.assertEqual(granted, instrument.CONTROL_GRANTED - 1)

    def test_the_control_is_refused_before_any_arm_is_scored(self):
        source = (ROOT / "scripts" / "exp107_tail_client.py").read_text(encoding="utf-8")
        self.assertIn('"status": "scored" if control["passed"] else "void"', source)
        self.assertIn('verdict = "tail-refusal"', source)


class ReportContractTests(unittest.TestCase):
    def test_the_report_carries_every_arm_per_client(self):
        source = (ROOT / "scripts" / "exp107_tail_client.py").read_text(encoding="utf-8")
        for key in ("c_stage_exact", "c_granted_exact", "reach_exact", "s_exact", "s_error",
                    "recovery_radius", "selector_radius", "s_decoded_exact"):
            self.assertIn(f'"{key}"', source, key)

    def test_the_recovery_radius_histogram_is_the_cause_measurement(self):
        source = (ROOT / "scripts" / "exp107_tail_client.py").read_text(encoding="utf-8")
        self.assertIn("exact_radii", source)
        self.assertIn("min(exact_radii)", source)


if __name__ == "__main__":
    unittest.main()
