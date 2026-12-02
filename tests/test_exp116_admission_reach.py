"""EXP-116's instrument: the control gate must refuse before any curve number exists.

The plan's control-first clause is load-bearing, not decorative: the `1,728`- and `2,304`-cluster
bootstraps must reproduce the record, and the instrument may report no curve, identity or audit bound
otherwise. A report that printed numbers beside a failed control would be the defect this module
exists to catch. The probability-of-miss column is the one modelled term, and the card's verdicts were
pre-registered before any measurement existed.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import exp116_admission_reach as instrument  # noqa: E402

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
SOURCE = ROOT / "scripts" / "exp116_admission_reach.py"


def card_text():
    """One card's text: from its heading to the next card's heading, never to end of file (V-330)."""
    text = CARDS.read_text(encoding="utf-8")
    start = text.index("\n## EXP-116 -")
    rest = text[start + 1:]
    following = rest.find("\n## EXP-")
    return rest[:following] if following != -1 else rest


def a_control(**overrides):
    control = {
        "exp112": {"passes": True},
        "exp115": {"passes": True},
        "scaling": {"passes": True, "n_star_passes": True},
    }
    for arm, value in overrides.items():
        control[arm].update(value)
    return control


class ControlGateTests(unittest.TestCase):
    def test_a_passing_control_reports_and_names_no_failure(self):
        control = a_control()
        self.assertEqual(instrument.control_refusals(control), [])
        instrument.refuse_a_control_that_misses(control)   # must not raise

    def test_a_wrong_point_or_interval_is_refused(self):
        for arm in ("exp112", "exp115"):
            with self.subTest(arm=arm):
                control = a_control(**{arm: {"passes": False}})
                with self.assertRaises(SystemExit) as caught:
                    instrument.refuse_a_control_that_misses(control)
                self.assertIn(arm, str(caught.exception))
                self.assertIn("refusing to report", str(caught.exception))

    def test_a_wrong_exponent_or_n_star_is_refused(self):
        for key in ("passes", "n_star_passes"):
            with self.subTest(key=key):
                control = a_control(scaling={key: False})
                with self.assertRaises(SystemExit) as caught:
                    instrument.refuse_a_control_that_misses(control)
                self.assertIn("scaling", str(caught.exception))

    def test_the_gate_is_called_before_the_purchase_curve(self):
        source = SOURCE.read_text(encoding="utf-8")
        # The call, not the definition: the definition must not satisfy this ordering check.
        call = "\n    refuse_a_control_that_misses(control)\n"
        self.assertIn(call, source)
        self.assertLess(source.index(call), source.index("curve = []"))

    def test_the_curve_is_never_reported_with_a_control_miss(self):
        # The refusal is the third pre-registered verdict, so the script must not print a curve
        # under a `control-failed` label - it must exit instead.
        source = SOURCE.read_text(encoding="utf-8")
        self.assertNotIn('verdict = "exp116-control-failed"', source)
        self.assertIn("class ControlRefused(SystemExit)", source)


class CardTests(unittest.TestCase):
    def test_the_card_pre_registers_every_verdict_and_the_gate(self):
        card = card_text()
        for verdict in ("`exp116-corpus-cannot-admit`", "`exp116-admission-reachable`",
                        "`exp116-control-failed`"):
            self.assertIn(verdict, card, verdict)
        self.assertIn("before any curve number is used", card)
        self.assertIn("`1e-6`", card)

    def test_the_card_labels_the_modelled_probability(self):
        card = card_text()
        self.assertIn("labelled as a model calibrated on the two measured endpoints", card)
        self.assertIn("never as a measurement", card)

    def test_the_card_carries_the_record_fields(self):
        card = card_text()
        for field in ("- Question:", "- Mechanism:", "- Information:", "- Population:",
                      "- Metric:", "- Admission:", "- Kill:", "- Complete state:", "- Cost:",
                      "- Disk:"):
            self.assertIn(field, card, field)
        self.assertIn("Learning-path:", card)


if __name__ == "__main__":
    unittest.main()
