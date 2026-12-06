"""The refusal-rule verdict, pinned so an overstated version of it fails (EXP-138).

EXP-137 refused the refusal *signal* and left the *rule* open. EXP-138 measured the rule against five
bars written into the instrument before the run and refused it - and the run says something the claim
did not: the refused cells do carry information, but the column-surface constraint carries it whether
or not anything is refused. These tests make both statements executable, so a summary that calls the
third state a gain, or that says the read's errors are unrecoverable, fails.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/exp138-refusal-rule.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
STATE = ROOT / "docs/CONTINUATION_STATE.md"
sys.path.insert(0, str(ROOT / "scripts"))


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-138 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class BarTests(unittest.TestCase):
    def setUp(self):
        self.report = load()

    def test_the_bar_is_the_one_committed_before_the_run(self):
        bar = self.report["bar"]
        self.assertEqual(bar["frame"], "own")
        self.assertEqual(bar["baseline_pooled_f1"], 0.4556379977009091)
        self.assertEqual(bar["incumbent_drop_pooled_f1"], 0.447011)
        self.assertEqual(bar["gain_min"], 0.020)
        self.assertEqual(bar["board_median_gain_min"], 0.020)
        self.assertEqual(bar["client_median_gain_min"], 0.0)
        self.assertEqual(bar["client_share_max"], 0.50)
        self.assertEqual(bar["truth_frame_gain_min"], 0.020)
        self.assertEqual(bar["attribution_slack"], 0.020)

    def test_the_gates_reproduce_the_baseline_rather_than_restating_it(self):
        gates = self.report["gates"]
        self.assertTrue(gates["baseline_reproduced_exactly"])
        self.assertTrue(gates["incumbent_drop_reproduced"])
        self.assertEqual(gates["baseline_pooled"], 0.4556379977009091)
        admission = self.report["admission"]
        self.assertEqual(admission["compared"], 360)
        self.assertTrue(admission["reproduced_exp135_baseline"])
        self.assertEqual(admission["max_absolute_difference"], 0.0)

    def test_the_verdict_is_the_five_bars_applied_rather_than_chosen(self):
        checks, bar = self.report["checks"], self.report["bar"]
        holds = (checks["pooled_gain"] >= bar["gain_min"]
                 and checks["board_median_gain"] >= bar["board_median_gain_min"]
                 and checks["client_median_gain_min"] >= bar["client_median_gain_min"]
                 and checks["client_share_max"] <= bar["client_share_max"]
                 and checks["truth_frame_gain"] >= bar["truth_frame_gain_min"]
                 and checks["attribution_gap"] >= -bar["attribution_slack"])
        self.assertEqual(self.report["verdict"], "clears" if holds else "refused")
        self.assertEqual(self.report["verdict"], "refused")
        # The two bars EXP-137's failure mode would have let through are the ones that failed.
        self.assertLess(checks["board_median_gain"], bar["board_median_gain_min"])
        self.assertLess(checks["attribution_gap"], -bar["attribution_slack"])


class AttributionTests(unittest.TestCase):
    """The gain is the constraint's: the same fit without a refusal scores higher than the rule."""

    def setUp(self):
        self.report = load()

    def test_the_constraint_outreads_the_refusal_rule(self):
        own = self.report["totals"]["own"]
        self.assertGreater(own["monotone_all"], own["third"])
        self.assertAlmostEqual(own["third"]-own["monotone_all"],
                               self.report["checks"]["attribution_gap"], places=9)
        self.assertGreater(own["monotone_all"]-own["base"], 0.020)

    def test_the_pooled_pass_is_a_client_mix(self):
        clients = self.report["clients"]
        self.assertEqual(clients["realmatch_fourtris"]["board_gain_median"], 0.0)
        self.assertLess(clients["realmatch_fourtris"]["board_gain_mean"], 0.0)
        self.assertAlmostEqual(max(entry["pooled_gain"] for entry in clients.values())
                               /sum(entry["pooled_gain"] for entry in clients.values()), 0.381497, places=6)

    def test_the_refused_cells_are_better_decided_than_information_being_absent(self):
        # The refused set does carry information; the refusal is not what recovers it.
        detail = [(board["arms"]["own"]["base_hits_on_refused"],
                   board["arms"]["own"]["third_hits_on_refused"]) for board in self.report["boards_detail"]]
        self.assertGreater(sum(third for _, third in detail), sum(base for base, _ in detail))
        self.assertGreater(self.report["checks"]["pooled_gain"], 0.0)


class InstrumentTests(unittest.TestCase):
    def test_the_report_boundary_converts_numpy_scalars(self):
        # V-364: the r1 run lost every number it had computed to one numpy bool.
        from exp138_refusal_rule import json_ready
        value = json_ready({"gate": np.bool_(True), "share": np.float64(0.381497),
                            "boards": np.int64(120), "nested": [np.bool_(False)]})
        self.assertIs(json.loads(json.dumps(value))["gate"], True)
        self.assertEqual(value["boards"], 120)

    def test_the_cut_is_the_maximum_agreement_breakpoint_and_ties_take_the_lowest(self):
        from exp138_refusal_rule import surface_cut
        logits = np.zeros((20, 10))
        logits[:5, :] = 3.0
        logits[5:, :] = -3.0
        self.assertEqual(set(surface_cut(logits, np.ones_like(logits, dtype=bool)).tolist()), {5})
        # Zero-logit cells carry no weight, so every cut that only moves across them ties, and the
        # declared tie-break takes the lowest cut (the reading that claims the least occupancy).
        tied = np.zeros((20, 1))
        tied[3:, 0] = -2.0
        self.assertEqual(int(surface_cut(tied, np.ones_like(tied, dtype=bool))[0]), 0)


class RecordedVerdictTests(unittest.TestCase):
    def test_the_card_and_the_state_page_carry_the_refusal_and_the_attribution(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("the third-state rule is refused on three of the card's five bars", cards)
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("EXP-138", state)
        self.assertIn("the constraint turns out to carry the gain", state)


if __name__ == "__main__":
    unittest.main()
