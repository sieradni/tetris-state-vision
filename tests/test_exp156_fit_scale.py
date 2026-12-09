"""EXP-156's record must be the run its card pre-registered, and nothing more.

The card fixed the ladder, the reproduction gate, the bar and the resolution before the run. This module keeps
the report honest: the record's own `540`-board read must reproduce before any rung is read, every rung must be
on the report, a refused bar stays refused, and the negative result is recorded with the same weight a met one
would get - the curve is on disk, not just the verdict.
"""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp156-fit-scale.json"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
PLAN = ROOT / "docs" / "PLAN.md"
CORE = ROOT / "docs" / "CORE_GOALS.md"
RUNGS = ("fit_540", "fit_1620", "fit_3240")


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-156")
    return text[start:]


class FitScaleTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()
        self.report = json.loads(read(REPORT))

    def test_the_card_states_the_ladder_and_the_bar_before_the_run(self):
        for phrase in ("`540`/`1,620`/`3,240`", "`0.590030`", "`0.666516`", "0.5400303927057506",
                       "`0.046211`", "0.308496", "600000 + client_index*1000 + index",
                       "800000 + client_index*2000 + index", "`scale_up_compounds`",
                       "`ladder_is_monotone`", "pre-registered before its gated run"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_report_is_the_card_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-156")
        self.assertEqual(self.report["rungs"]["rung_names"], list(RUNGS))
        self.assertEqual(self.report["rungs"]["rung_fit_boards"], [540, 1620, 3240])
        bar = self.report["bar"]
        self.assertEqual(bar["record_pooled_f1"], 0.5400303927057506)
        self.assertEqual(bar["margin"], 0.050)
        self.assertEqual(bar["pooled_min"], 0.590030)
        self.assertEqual(bar["board_median_min"], 0.666516)
        self.assertEqual(bar["resolvable"]["mde"], 0.046211)

    def test_the_record_read_is_reproduced_before_any_rung_is_read(self):
        gates = self.report["gates"]
        self.assertEqual(sorted(gates), ["baseline_reproduced", "population_is_the_declared_block",
                                         "record_board_median_reproduced",
                                         "record_client_medians_reproduced", "record_refit_reproduced"])
        self.assertTrue(all(gates.values()))
        self.assertEqual(self.report["void"], not all(gates.values()))
        self.assertEqual(self.report["verdict"],
                         "void" if self.report["void"] else "scale-up-scored")
        self.assertAlmostEqual(self.report["totals"]["baseline"]["pooled_f1"], 0.4556379977009091, places=12)
        self.assertAlmostEqual(self.report["totals"]["repro_540"]["pooled_f1"], 0.5400303927057506, places=6)

    def test_the_ladder_is_reported_whole(self):
        totals = self.report["totals"]
        for name, boards in zip(RUNGS, (540, 1620, 3240)):
            self.assertEqual(totals[name]["fit_boards"], boards)
            self.assertGreater(totals[name]["cells"], 0)
            self.assertLessEqual(totals[name]["iterations"], 25)
        curve = self.report["curve"]["pooled_f1"]
        self.assertEqual(len(curve), 3)
        self.assertEqual(curve, [totals[name]["pooled_f1"] for name in RUNGS])
        self.assertEqual(self.report["curve"]["monotone"],
                         curve[0] <= curve[1] <= curve[2])

    def test_a_refused_bar_stays_refused(self):
        claims = self.report["claims"]
        checks = claims["scale_up_compounds"]["checks"]
        self.assertEqual(checks["met"],
                         checks["pooled_clears"] and checks["board_median_clears"]
                         and checks["client_medians_clear"])
        self.assertEqual(claims["scale_up_compounds"]["verdict"],
                         "void" if self.report["void"] else ("met" if checks["met"] else "refused"))
        self.assertEqual(claims["ladder_is_monotone"]["verdict"],
                         "met" if self.report["curve"]["monotone"] else "refused")
        # the recorded outcome of this run, pinned: six times the fit population did not buy the read
        self.assertLess(checks["pooled"], self.report["bar"]["record_pooled_f1"])

    def test_the_run_resolves_more_finely_than_the_registered_bar(self):
        resolution = self.report["resolution"]
        self.assertEqual(resolution["cases"], 120)
        self.assertLess(resolution["observed_delta_sd"], self.report["bar"]["resolvable"]["sd"])
        self.assertGreater(abs(resolution["observed_delta_mean"]), 0.005)

    def test_the_arm_is_not_a_deployable_read(self):
        self.assertFalse(self.report["deployable"])

    def test_the_pages_carry_the_result_and_the_next_lever(self):
        for page in (read(DIRECTION), read(PLAN), read(CORE), read(STATE)):
            self.assertIn("EXP-156", page)
        self.assertIn("docs/exp156-fit-scale.json", read(STATE))
        self.assertIn("EXP-156", read(STATE))
        # the closed axis is stated as a wall with two mechanisms, and the next object is named
        self.assertIn("EXP-116", read(DIRECTION))


if __name__ == "__main__":
    unittest.main()
