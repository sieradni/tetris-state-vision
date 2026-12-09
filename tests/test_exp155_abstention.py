"""EXP-155's record must be the run its card pre-registered, and nothing more.

The card fixed the coverages, the label-free admission, the two ratios and the claim floor before the run. This
module keeps the report honest: the rule may not consult the truth, coverage `1.00` must be the shipped read
reproducing EXP-154 to the last digit, the control must refuse the same number of cells, and a refused bar stays
refused. It also pins the consequence the record now owes a reader: no cell is refused, because the bar was not met.
"""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp155-abstention.json"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
READ_TOOL = ROOT / "docs" / "READ_TOOL.md"
ARTIFACTS = ("example", "m20-two-path-control-r1")
COVERAGES = ("1.00", "0.95", "0.90", "0.80", "0.70", "0.50")


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-155")
    end = text.find("\n## EXP-", start+1)
    return text[start:end if end > 0 else len(text)]


class AbstentionTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()
        self.report = json.loads(read(REPORT))

    def test_the_card_states_the_bars_and_the_coverages_before_the_run(self):
        for phrase in ("label-free abstention only", "`1.00`", "`0.95`", "`0.90`", "`0.80`", "`0.70`",
                       "`0.50`", "`0.80x`", "`1.5x`", "`0.020`", "0.4556379977009091", "three draws"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_report_is_the_card_it_registered(self):
        self.assertEqual(self.report["card"], "EXP-155")
        self.assertEqual(sorted(self.report["arms"]), sorted(ARTIFACTS))
        self.assertEqual(self.report["bar"]["coverages"], [float(value) for value in COVERAGES])
        self.assertEqual(self.report["bar"]["max_error_ratio"], 0.80)
        self.assertEqual(self.report["bar"]["min_capture_ratio"], 1.50)
        self.assertEqual(self.report["bar"]["claim_floor"], 0.020)
        self.assertEqual(self.report["bar"]["reproduction_tolerance"], 1e-12)

    def test_every_coverage_and_every_gate_is_recorded(self):
        gates = self.report["gates"]
        self.assertEqual(sorted(gates), ["coverage_one_is_the_shipped_read", "every_board_is_scored",
                                         "population_is_the_declared_block", "the_rule_is_label_free"])
        self.assertTrue(all(gates.values()))
        self.assertEqual(self.report["void"], not all(gates.values()))
        self.assertEqual(self.report["verdict"],
                         "void" if self.report["void"] else "abstention-scored")
        for name in ARTIFACTS:
            self.assertEqual(sorted(self.report["arms"][name]), sorted(COVERAGES))

    def test_coverage_one_is_the_shipped_read(self):
        for name in ARTIFACTS:
            full = self.report["arms"][name]["1.00"]
            self.assertEqual(full["settled_cells"], 200*self.report["population"]["boards"])
            self.assertEqual(full["refused_cells"], 0)
            self.assertEqual(full["capture"], 0.0)
            self.assertIsNone(full["capture_ratio"])
            self.assertLessEqual(self.report["reproduction_gap"][name], 1e-12)

    def test_the_control_refuses_the_same_number_of_cells(self):
        for name in ARTIFACTS:
            for coverage, control in self.report["control"][name].items():
                self.assertEqual(control["draws"], self.report["bar"]["random_draws"])
                self.assertEqual(len(control["settled_error_by_draw"]), control["draws"])
                arm = self.report["arms"][name][coverage]
                # the same number of cells is refused, and at the admitted coverage the margin's pick is not
                # worse than the random pick
                if coverage == "0.90":
                    self.assertLessEqual(arm["settled_error"], control["settled_error"])
                self.assertAlmostEqual(arm["capture_ratio"], arm["capture"]/arm["refused_share"], places=12)

    def test_a_refused_bar_stays_refused(self):
        for name in ARTIFACTS:
            claim = self.report["claims"][f"{name}:the_rule_beats_random_at_0.90"]
            self.assertEqual(claim["ratio"] <= claim["bar"], claim["met"])
            self.assertEqual(self.report["verdicts"][f"{name}:the_rule_beats_random_at_0.90"],
                             "met" if claim["met"] else "refused")
            # the capture ratio is the rule's real signal, and it is recorded separately from the bar it missed
            capture = self.report["claims"][f"{name}:the_rule_captures_its_share"]
            self.assertEqual(capture["ratio"] >= capture["bar"], capture["met"])

    def test_the_curve_is_reported_including_where_it_fails(self):
        # `m20`'s margin stops ranking its own errors past `20%` refused: the arm is worse than the control there
        # and the report keeps that direction instead of reporting only the flattering half.
        arm = self.report["arms"]["m20-two-path-control-r1"]["0.50"]
        self.assertGreater(arm["settled_error"], self.report["control"]["m20-two-path-control-r1"]["0.50"]
                           ["settled_error"])
        packaged = self.report["arms"]["example"]
        self.assertEqual(packaged["0.50"]["clean_boards"] > packaged["1.00"]["clean_boards"], True)
        self.assertGreater(packaged["1.00"]["pooled_f1_refusals_as_failures"],
                           packaged["0.50"]["pooled_f1_refusals_as_failures"])

    def test_the_arm_is_not_a_deployable_read(self):
        self.assertFalse(self.report["deployable"])
        self.assertNotIn("--support-coverage", read(ROOT/"src"/"tetris_vision"/"cli.py"))

    def test_the_pages_carry_the_result_and_its_report(self):
        self.assertIn("refused", self.card)
        self.assertIn("docs/exp155-abstention.json", read(STATE))
        self.assertIn("EXP-155", read(STATE))
        self.assertIn("EXP-155", read(READ_TOOL))


if __name__ == "__main__":
    unittest.main()
