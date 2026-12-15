"""EXP-203's verdict, pinned: density buys the pooled currency and loses the balanced one, and the kill fires.

The card's confidence is the shipped read's own predicted occupancy share, inverted, so the emptier the board the more it is
trusted; it fits nothing, so no client or family label can enter it. At coverage `0.75` the settled pooled error is `0.195111`
against the margin control's `0.182833` (ratio `1.067153` against a `0.80` bar) and the balanced ratio is `1.093239`; at
`0.50` the pooled ratio is `0.732194` and the balanced ratio `1.073939`, because a sparse board is mostly empty cells. The
confidence's AUROC for the median split is `0.325833` against the margin's `0.558056`, so both claims are refused and the kill
fires on every clause, priced on the per-board error rate at its median (the V-419 rule). No label-free confidence remains.
`src/` takes nothing.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp203-density-confidence.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUGLOG = ROOT / "docs" / "BUG_LOG.md"
SCRIPT = ROOT / "scripts" / "exp203_density_confidence.py"

POPULATION = 0.217042
POPULATION_BALANCED = 0.316701
CANDIDATE = 0.195111
CONTROL = 0.182833
RATIO = 1.067153
BALANCED_RATIO = 1.093239
LOW = 0.158917
LOW_RATIO = 0.732194
LOW_BALANCED_RATIO = 1.073939
AUROC = 0.325833
CONTROL_AUROC = 0.558056


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-203 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_confidence_reads_only_the_reads_own_masks(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def confidence(occupancy, visible):", source)
        body = source[source.index("def confidence("):source.index("def settle(")]
        code = body.split('"""')[-1]
        for token in ("client", "held_out", "label", "logit", "margin"):
            self.assertNotIn(token, code, f"the confidence path must not read {token}")
        self.assertIn('"confidence_is_label_free": bool(confidence.__code__.co_varnames[:2] == ("occupancy", "visible"))',
                      source)

    def test_the_control_is_the_refused_margin_rule_on_the_same_read(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("np.mean(np.abs(logit[index][visible[index]]))", source)
        self.assertIn('"coverage_matched"', source)
        self.assertEqual(load()["bar"]["ratio"], 0.80)

    def test_the_kill_is_priced_on_the_median_split(self):
        report = load()
        split = report["totals"]["split"]
        self.assertGreater(split["below"], 0)
        self.assertGreater(split["at_or_above"], 0)
        self.assertEqual(split["below"]+split["at_or_above"], report["totals"]["boards"])
        for block in ("0", "1", "2"):
            self.assertTrue(report["seeds"][block]["gates"]["median_split_has_two_classes"])
            self.assertIsNotNone(report["seeds"][block]["signal"]["candidate"])
        self.assertIn("Kill pricing rule (V-419", CARDS.read_text(encoding="utf-8"))
        self.assertIn("priced on the per-board error rate at its", BUGLOG.read_text(encoding="utf-8"))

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
        self.assertAlmostEqual(report["totals"]["population_balanced"], POPULATION_BALANCED, 6)
        self.assertAlmostEqual(report["totals"]["base_pooled"], 0.455638, 6)
        for block in ("0", "1", "2"):
            seed = report["seeds"][block]
            self.assertTrue(all(seed["gates"].values()), seed["gates"])
            self.assertAlmostEqual(seed["risk"]["curves"]["candidate"]["0.75"], CANDIDATE, 6)
            self.assertAlmostEqual(seed["risk"]["curves"]["control"]["0.75"], CONTROL, 6)
            self.assertAlmostEqual(seed["risk"]["curves"]["candidate"]["0.5"], LOW, 6)
            self.assertAlmostEqual(seed["claims"]["the_density_ranks_the_reads_errors"]["ratio_to_control"], RATIO, 6)
            self.assertAlmostEqual(seed["claims"]["the_density_ranks_the_reads_errors"]["balanced_ratio_to_control"],
                                   BALANCED_RATIO, 6)
            self.assertAlmostEqual(seed["claims"]["the_density_beats_chance_at_its_own_coverage"]["ratio_to_population"],
                                   LOW_RATIO, 6)
            self.assertAlmostEqual(
                seed["claims"]["the_density_beats_chance_at_its_own_coverage"]["balanced_ratio_to_population"],
                LOW_BALANCED_RATIO, 6)

    def test_the_balanced_clause_is_what_refuses_the_second_claim(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]["the_density_beats_chance_at_its_own_coverage"]
            self.assertTrue(claim["ratio_met"], "the pooled clause clears and must be reported as clearing")
            self.assertFalse(claim["balanced_met"], "the balanced clause is the one that refuses")
            self.assertFalse(claim["clears"])

    def test_both_claims_are_refused_and_the_kill_fires(self):
        report = load()
        for block in ("0", "1", "2"):
            claims = report["seeds"][block]["claims"]
            self.assertFalse(claims["the_density_ranks_the_reads_errors"]["clears"])
            self.assertFalse(claims["the_density_beats_chance_at_its_own_coverage"]["clears"])
            self.assertLess(report["seeds"][block]["signal"]["candidate"], 0.520)
            self.assertAlmostEqual(report["seeds"][block]["signal"]["candidate"], AUROC, 6)
            self.assertAlmostEqual(report["seeds"][block]["signal"]["control"], CONTROL_AUROC, 6)
        self.assertEqual(report["attribution"], "density-fails")
        self.assertEqual(report["verdicts"]["the_density_ranks_the_reads_errors"], "refused")
        self.assertEqual(report["verdicts"]["the_density_beats_chance_at_its_own_coverage"], "refused")
        self.assertIn("The kill fires, and the ground closes", CARDS.read_text(encoding="utf-8"))

    def test_the_per_client_clause_is_reported_as_met(self):
        report = load()
        for block in ("0", "1", "2"):
            claim = report["seeds"][block]["claims"]["the_density_ranks_the_reads_errors"]
            self.assertTrue(claim["clients_held"])
            for name, value in claim["per_client_change"].items():
                self.assertLessEqual(value, 0.020, name)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            self.assertIn("0.195111", text, path.name)
            self.assertIn("0.182833", text, path.name)

    def test_the_entry_points_name_the_newest_ground(self):
        direction = DIRECTION.read_text(encoding="utf-8")
        self.assertIn("addendum one hundred and twenty-nine", direction)
        self.assertIn("eighty-five", STATE.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("No label-free confidence remains", state)
        self.assertIn("EXP-203", README.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("corpus-appearance ground is closed", state)
        self.assertIn("capacity ground is **closed**", state)


if __name__ == "__main__":
    unittest.main()
