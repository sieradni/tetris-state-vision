"""The power instrument answers before a run, and it answers honestly.

`tools/power_check.py` exists because a bar below a population's resolution is not
a decision: the arm will miss it, and the record then refuses a lever that may be
real. EXP-153 cleared its `0.020` floor in one seed of three, and several arms read
`+0.018586`-`+0.021538`; at `120` boards the record cannot separate those from
noise. These tests pin the arithmetic, the refusal, and the two input modes.
"""

import importlib.util
import json
import math
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tools" / "power_check.py"


def load():
    spec = importlib.util.spec_from_file_location("power_check", SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("power_check", module)
    spec.loader.exec_module(module)
    return module


POWER = load()


class StudentTTable(unittest.TestCase):
    """The tool computes its own t quantiles, so they are checked against the table."""

    def test_the_two_sided_95_quantiles_match_the_published_table(self):
        for df, expected in ((1, 12.706205), (5, 2.570582), (10, 2.228139),
                             (15, 2.131450), (30, 2.042272)):
            self.assertAlmostEqual(POWER.t_quantile(0.975, df), expected, places=5)

    def test_the_eighty_percent_power_quantiles_match_the_table(self):
        # Published one-sided 0.20 quantiles, to four places.
        for df, expected in ((1, 1.3764), (10, 0.8791), (20, 0.8600), (30, 0.8538)):
            self.assertAlmostEqual(POWER.t_quantile(0.80, df), expected, places=4)

    def test_the_median_is_zero_and_the_quantile_is_monotone(self):
        self.assertEqual(POWER.t_quantile(0.5, 7), 0.0)
        values = [POWER.t_quantile(1.0 - 0.05 / 2.0, df) for df in (1, 2, 5, 10, 50)]
        self.assertEqual(values, sorted(values, reverse=True))
        for value in values:
            self.assertGreater(value, 1.9)


class MinimumDetectableEffect(unittest.TestCase):
    DELTAS = [0.04, 0.01, -0.02, 0.06, 0.03, 0.00, 0.05, 0.02]

    def test_the_mde_is_the_declared_arithmetic_on_the_input(self):
        report = POWER.measure(self.DELTAS)
        n = len(self.DELTAS)
        se = statistics.stdev(self.DELTAS) / math.sqrt(n)
        critical = POWER.t_quantile(0.975, n - 1) + POWER.t_quantile(0.80, n - 1)
        self.assertAlmostEqual(report["se"], se, places=12)
        self.assertAlmostEqual(report["mde"], critical * se, places=12)
        self.assertEqual((report["cases"], report["df"]), (n, n - 1))

    def test_the_mde_is_near_the_normal_form_on_a_large_population(self):
        report = POWER.measure([0.001 * (index % 11) for index in range(200)])
        normal = (1.959964 + 0.841621) * report["se"]
        self.assertLess(abs(report["mde"] - normal), 0.02 * normal)

    def test_the_t_form_is_stricter_than_the_normal_form_when_the_population_is_small(self):
        deltas = [0.04, 0.01, -0.02, 0.06, 0.03, 0.00]
        report = POWER.measure(deltas)
        normal = (1.959964 + 0.841621) * report["se"]
        self.assertGreater(report["mde"], normal)

    def test_the_mde_falls_as_the_population_grows(self):
        small = POWER.measure(self.DELTAS)
        large = POWER.measure(self.DELTAS * 20)
        self.assertLess(large["mde"], small["mde"])
        # The critical value moves with the degrees of freedom, so the ratio is close to
        # sqrt(20) and not equal to it: the test pins the order, not the coincidence.
        self.assertTrue(4.4 < small["mde"] / large["mde"] < 6.0)

    def test_a_bar_is_resolvable_only_strictly_above_the_mde(self):
        base = POWER.measure(self.DELTAS)
        self.assertFalse(POWER.measure(self.DELTAS, bar=base["mde"])["resolvable"])
        self.assertFalse(POWER.measure(self.DELTAS, bar=base["mde"] * 0.9)["resolvable"])
        above = POWER.measure(self.DELTAS, bar=base["mde"] * 1.01)
        self.assertTrue(above["resolvable"])
        self.assertEqual(above["verdict"], "resolvable")

    def test_a_sub_floor_bar_on_a_small_population_is_refused(self):
        # The exact shape the record keeps hitting: 120 boards, a 0.020 floor.
        deltas = [0.12 * math.sin(index) for index in range(120)]
        report = POWER.measure(deltas, bar=0.020)
        self.assertGreater(report["mde"], 0.020)
        self.assertEqual(report["verdict"], "below-resolution")

    def test_fewer_than_two_cases_are_refused(self):
        for bad in ([], [0.01]):
            with self.assertRaises(ValueError):
                POWER.measure(bad)

    def test_a_non_finite_difference_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "bad.json"
            path.write_text(json.dumps({"cases": [{"delta": 0.1}, {"delta": "NaN"}]}),
                            encoding="utf-8")
            self.assertEqual(POWER._main(["--differences", str(path)]), 2)


class ClusteredEffect(unittest.TestCase):
    def test_one_cluster_per_case_equals_the_case_form(self):
        deltas = [0.03, -0.01, 0.08, 0.02, 0.05, 0.00]
        clusters = [f"c{index}" for index in range(len(deltas))]
        paired = POWER.measure(deltas)
        clustered = POWER.measure(deltas, clusters)
        self.assertAlmostEqual(clustered["mean"], paired["mean"], places=12)
        self.assertAlmostEqual(clustered["se"], paired["se"], places=12)
        self.assertAlmostEqual(clustered["mde"], paired["mde"], places=12)

    def test_three_clusters_read_from_the_between_cluster_spread(self):
        deltas = [0.00, 0.02, 0.04, 0.06, 0.10, 0.12]
        clusters = ["a", "a", "b", "b", "c", "c"]
        report = POWER.measure(deltas, clusters)
        means = [0.01, 0.05, 0.11]
        self.assertAlmostEqual(report["mean"], statistics.fmean(means), places=12)
        self.assertAlmostEqual(report["sd"], statistics.stdev(means), places=12)
        self.assertEqual((report["units"], report["df"], report["cases"]), (3, 2, 6))
        self.assertEqual(report["unit"], "cluster")

    def test_a_clustered_population_resolves_less_than_its_case_count_suggests(self):
        deltas, clusters = [], []
        for index in range(40):
            for _ in range(3):
                deltas.append(0.02 + 0.01 * (index % 5))
                clusters.append(f"client{index}")
        self.assertGreater(POWER.measure(deltas, clusters)["mde"],
                           POWER.measure(deltas)["mde"])


class PlannedPopulation(unittest.TestCase):
    def test_a_narrower_bar_needs_more_cases(self):
        wide = POWER.required_cases(0.06, 0.05)
        tight = POWER.required_cases(0.06, 0.02)
        self.assertLess(wide, tight)
        self.assertGreaterEqual(wide, 2)

    def test_the_plan_is_closure_not_a_guess(self):
        needed = POWER.required_cases(0.06, 0.02)
        critical = (POWER.t_quantile(0.975, needed - 1)
                    + POWER.t_quantile(0.80, needed - 1))
        self.assertLessEqual(critical * 0.06 / math.sqrt(needed), 0.02)
        previous = (POWER.t_quantile(0.975, needed - 2)
                    + POWER.t_quantile(0.80, needed - 2))
        self.assertGreater(previous * 0.06 / math.sqrt(needed - 1), 0.02)

    def test_a_zero_spread_or_a_non_positive_bar_is_refused(self):
        with self.assertRaises(ValueError):
            POWER.required_cases(0.05, 0.0)
        with self.assertRaises(ValueError):
            POWER.required_cases(-0.01, 0.02)


class CommandLine(unittest.TestCase):
    def write(self, scratch, document):
        path = Path(scratch) / "diffs.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def test_a_resolvable_bar_exits_zero_and_writes_the_report(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = self.write(scratch, {"population": "120 boards",
                                        "cases": [{"id": f"b{i}", "delta": 0.02 * (i % 4)}
                                                  for i in range(60)]})
            out = Path(scratch) / "report.json"
            self.assertEqual(POWER._main(["--differences", str(path),
                                          "--bar", "0.20", "--json", str(out)]), 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["population"], "120 boards")
            self.assertEqual(report["verdict"], "resolvable")
            self.assertEqual(report["claim_floor"], 0.020)

    def test_a_bar_below_resolution_exits_three(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = self.write(scratch, {"cases": [{"delta": 0.12 * math.cos(i)}
                                                  for i in range(120)]})
            self.assertEqual(POWER._main(["--differences", str(path), "--bar", "0.020"]), 3)

    def test_the_plan_mode_needs_no_cases(self):
        self.assertEqual(POWER._main(["--sd", "0.06", "--bar", "0.02"]), 0)


if __name__ == "__main__":
    unittest.main()
