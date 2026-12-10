"""EXP-157's record must be the run its card pre-registered, and nothing more.

The card fixed the corpus block, the ladder, the gates, the bar and the artifact-determination rule before the run.
This module keeps the report honest: the record's same-kind refit must reproduce before any corpus rung is read,
the whole ladder is on disk, a refused bar stays refused, and the determination is derived from the run's own
numbers rather than asserted in prose.
"""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp157-corpus-kind.json"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
PLAN = ROOT / "docs" / "PLAN.md"
CORE = ROOT / "docs" / "CORE_GOALS.md"
RUNGS = ("v4b_540", "v4b_2160", "v4b_6912")


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    return text[text.index("## EXP-157"):]


class CorpusKindTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()
        self.report = json.loads(read(REPORT))

    def test_the_card_states_the_block_and_the_bar_before_the_run(self):
        for phrase in ("`540`/`2,160`/`6,912`", "`0.590030`", "`0.666516`", "0.5400303927057506",
                       "MDE 0.046211", "`0.308496`", "20261119", "space=\"v4b\"",
                       "`corpus_kind_compounds`", "`corpus_kind_is_orderly`",
                       "pre-registered before its gated run", "Artifact determination",
                       "`4,608` MiB", "`5,400` s"):
            self.assertIn(phrase, self.card, phrase)

    def test_the_report_is_the_card_it_registered(self):
        self.assertEqual(self.report["experiment"], "EXP-157")
        self.assertEqual(self.report["rungs"]["rung_names"], list(RUNGS))
        self.assertEqual(self.report["rungs"]["rung_cases"], [540, 2160, 6912])
        self.assertEqual(self.report["rungs"]["views"], [0, 1, 2])
        bar = self.report["bar"]
        self.assertEqual(bar["record_pooled_f1"], 0.5400303927057506)
        self.assertEqual(bar["margin"], 0.050)
        self.assertEqual(bar["pooled_min"], 0.590030)
        self.assertEqual(bar["board_median_min"], 0.666516)
        self.assertEqual(bar["resolvable"]["mde"], 0.046211)

    def test_the_record_read_is_reproduced_before_any_rung(self):
        gates = self.report["gates"]
        self.assertEqual(sorted(gates), ["baseline_reproduced", "population_is_the_declared_block",
                                         "record_board_median_reproduced",
                                         "record_client_medians_reproduced", "record_refit_reproduced"])
        self.assertTrue(all(gates.values()))
        self.assertFalse(self.report["void"])
        self.assertEqual(self.report["verdict"],
                         "void" if self.report["void"] else "corpus-kind-scored")
        self.assertAlmostEqual(self.report["totals"]["baseline"]["pooled_f1"], 0.4556379977009091, places=12)
        self.assertAlmostEqual(self.report["totals"]["repro_540"]["pooled_f1"], 0.5400303927057506, places=6)

    def test_the_ladder_and_the_corpus_coverage_are_reported(self):
        totals = self.report["totals"]
        for name, cases in zip(RUNGS, (540, 2160, 6912)):
            self.assertEqual(totals[name]["fit_boards"], cases)
            self.assertLessEqual(totals[name]["iterations"], 25)
        coverage = self.report["corpus_coverage"]
        self.assertEqual(coverage["cases"], 6912)
        self.assertEqual(coverage["configurations"], 20)
        self.assertEqual(sum(coverage["cases_per_configuration"].values()), 6912)
        curve = self.report["curve"]["pooled_f1"]
        self.assertEqual(curve, [totals[name]["pooled_f1"] for name in RUNGS])
        self.assertEqual(self.report["curve"]["monotone"], curve[0] <= curve[1] <= curve[2])

    def test_a_refused_bar_stays_refused(self):
        claims = self.report["claims"]
        checks = claims["corpus_kind_compounds"]["checks"]
        self.assertEqual(checks["met"],
                         checks["pooled_clears"] and checks["board_median_clears"]
                         and checks["client_medians_clear"])
        self.assertEqual(claims["corpus_kind_compounds"]["verdict"],
                         "void" if self.report["void"] else ("met" if checks["met"] else "refused"))
        self.assertEqual(claims["corpus_kind_is_orderly"]["verdict"],
                         "met" if self.report["curve"]["monotone"] else "refused")
        # the recorded outcome, pinned: the corpus kind does not clear the registered bar
        self.assertLess(checks["pooled"], self.report["bar"]["pooled_min"])
        # and the client split is the stated mechanism, not an average
        self.assertGreater(totals_delta(self.report, "realmatch_fourwide"), 0.05)
        self.assertLess(totals_delta(self.report, "realmatch_fourtris"), 0.0)

    def test_the_determination_follows_from_the_runs_own_numbers(self):
        resolution = self.report["resolution"]
        observed = resolution["observed"]
        self.assertEqual(resolution["cases"], 120)
        self.assertAlmostEqual(observed["mde"], 0.059250, places=6)
        cap = [name for name in RUNGS if self.report["totals"][name]["iterations"] >= 25]
        self.assertEqual(cap, [], "a rung hit the fit-budget cap; the determination must then be the budget one")
        if abs(observed["mean"]) <= observed["mde"]:
            self.assertEqual(self.report["determination"]["kind"], "statistical-artifact")
        else:
            self.assertEqual(self.report["determination"]["kind"], "corpus-kind-effect")

    def test_the_arm_is_not_a_deployable_read(self):
        self.assertFalse(self.report["deployable"])

    def test_the_pages_carry_the_result_and_the_next_lever(self):
        for page in (read(DIRECTION), read(PLAN), read(CORE), read(STATE)):
            self.assertIn("EXP-157", page)
        self.assertIn("docs/exp157-corpus-kind.json", read(STATE))
        self.assertIn("union", read(STATE).lower())


def totals_delta(report, client):
    largest = report["totals"]["v4b_6912"]["client_median"][client]
    record = report["totals"]["repro_540"]["client_median"][client]
    return largest-record


if __name__ == "__main__":
    unittest.main()
