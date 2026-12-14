"""EXP-202's verdict, pinned: three-view agreement ranks the read's own errors backwards.

The card's confidence is the share of a board's visible cells on which three label-free views agree - the shipped read,
EXP-193's contrast-preserving featurisation, and a `0.9` resample - and it fits nothing, so no client or family label can enter
it. At coverage `0.75` the settled risk is `0.221056` against the control's `0.231222`/`0.224222`/`0.219611` (ratios
`0.956031`/`0.985877`/`1.006577` against a `0.80` bar) and at `0.50` it is `0.226167` against the population's `0.217042`
(`1.042043`). Both claims are refused in all three seeds; agreement is high on dense boards, where the errors are. The kill's
AUROC half is inexpressible because no board is clean at `0.455638` (V-419), and the ground is closed on the measurement.
`src/` takes nothing.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp202-view-consensus.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUGLOG = ROOT / "docs" / "BUG_LOG.md"
SCRIPT = ROOT / "scripts" / "exp202_view_consensus.py"

POPULATION = 0.217042
CANDIDATE = {"0": 0.221056, "1": 0.221056, "2": 0.221056}
CONTROL = {"0": 0.231222, "1": 0.224222, "2": 0.219611}
RATIO = {"0": 0.956031, "1": 0.985877, "2": 1.006577}
LOW = {"0": 0.226167, "1": 0.226167, "2": 0.226167}
LOW_RATIO = 1.042043


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-202 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_confidence_reads_only_the_view_masks(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def confidence(masks, visible):", source)
        body = source[source.index("def confidence("):source.index("def settle(")]
        code = body.split('"""')[-1]  # the docstring states the contract; the code must obey it
        for token in ("client", "held_out", "label", "logit", "margin"):
            self.assertNotIn(token, code, f"the confidence path must not read {token}")
        self.assertIn('"confidence_is_label_free": bool(confidence.__code__.co_varnames[:2] == ("masks", "visible"))',
                      source)

    def test_the_control_varies_only_the_pairing_and_the_count_is_gated(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("pairing = generator.permutation(len(boards))", source)
        self.assertIn('"coverage_matched"', source)
        self.assertEqual(load()["bar"]["ratio"], 0.80)

    def test_the_class_split_and_the_defect_are_recorded(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('"class_split": {"wrong": int(sum(wrong)), "clean": int(len(wrong)-sum(wrong))}', source)
        self.assertIn("V-419", BUGLOG.read_text(encoding="utf-8"))

    def test_the_resolution_is_the_power_check_number(self):
        report = load()
        self.assertEqual(report["bar"]["resolution"]["cases"], 787)
        self.assertAlmostEqual(report["bar"]["resolution"]["per_board"], 0.051200, 9)
        self.assertEqual(report["bar"]["shape"]["fits"], 0)


class MeasurementTests(unittest.TestCase):
    def test_the_three_seed_curve_matches_the_report(self):
        report = load()
        self.assertFalse(report["void"])
        self.assertAlmostEqual(report["totals"]["population_risk"], POPULATION, 6)
        self.assertAlmostEqual(report["totals"]["base_pooled"], 0.455638, 6)
        self.assertEqual(report["totals"]["boards"], 120)
        for block in ("0", "1", "2"):
            seed = report["seeds"][block]
            self.assertTrue(all(seed["gates"].values()), seed["gates"])
            self.assertAlmostEqual(seed["risk"]["curves"]["candidate"]["0.75"], CANDIDATE[block], 6)
            self.assertAlmostEqual(seed["risk"]["curves"]["control"]["0.75"], CONTROL[block], 6)
            self.assertAlmostEqual(seed["risk"]["curves"]["candidate"]["0.5"], LOW[block], 6)
            self.assertAlmostEqual(
                seed["claims"]["the_consensus_lowers_the_settled_risk"]["ratio_to_control"], RATIO[block], 6)
            self.assertAlmostEqual(
                seed["claims"]["the_consensus_beats_chance_at_its_own_coverage"]["ratio_to_population"], LOW_RATIO, 6)

    def test_the_nesting_and_coverage_gates_hold_in_every_seed(self):
        report = load()
        for block in ("0", "1", "2"):
            self.assertTrue(report["seeds"][block]["gates"]["view_zero_is_the_shipped_read"])
            self.assertTrue(report["seeds"][block]["gates"]["coverage_matched"])
            for coverage in ("0.5", "0.75"):
                settled = report["seeds"][block]["settled"][coverage]
                self.assertEqual(len(settled["candidate"]), len(settled["control"]))
        self.assertEqual(len(report["seeds"]["0"]["settled"]["0.75"]["candidate"]), 90)
        self.assertEqual(len(report["seeds"]["0"]["settled"]["0.5"]["candidate"]), 60)

    def test_the_mechanism_is_refused_on_both_claims(self):
        report = load()
        for block in ("0", "1", "2"):
            claims = report["seeds"][block]["claims"]
            self.assertFalse(claims["the_consensus_lowers_the_settled_risk"]["clears"])
            self.assertFalse(claims["the_consensus_beats_chance_at_its_own_coverage"]["clears"])
            self.assertGreater(claims["the_consensus_lowers_the_settled_risk"]["ratio_to_control"], 0.80)
            self.assertTrue(claims["the_consensus_lowers_the_settled_risk"]["clients_held"])
        self.assertEqual(report["attribution"], "consensus-fails")
        self.assertEqual(report["verdicts"]["the_consensus_lowers_the_settled_risk"], "refused")
        self.assertEqual(report["verdicts"]["the_consensus_beats_chance_at_its_own_coverage"], "refused")

    def test_the_kill_bullet_keeps_its_number_first(self):
        card = CARDS.read_text(encoding="utf-8")
        card = card[card.index("## EXP-202"):]
        kill = card[card.index("- Kill:"):card.index("- Cost:", card.index("- Kill:"))]
        self.assertIn("`0.520`", kill[:20], "the workflow contract reads the number before the first stop")

    def test_the_kill_is_inexpressible_and_says_so(self):
        report = load()
        card = CARDS.read_text(encoding="utf-8")
        for block in ("0", "1", "2"):
            self.assertIsNone(report["seeds"][block]["signal"]["candidate"])
        self.assertIn("its second half is inexpressible", card)
        self.assertIn("the view-consensus confidence ground is **closed**", card)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            self.assertIn("0.221056", text, path.name)
            self.assertIn("0.217042", text, path.name)

    def test_the_entry_points_name_the_newest_ground(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and twenty-eight", direction)
        self.assertIn("eighty-four", STATE.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("a per-board risk **fitted** on the fit boards", state)
        self.assertIn("EXP-202", README.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("corpus-appearance ground is closed", state)
        self.assertIn("capacity ground is **closed**", state)


if __name__ == "__main__":
    unittest.main()
