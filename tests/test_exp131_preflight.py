"""The EXP-131 pre-flight compares two quantities that must share a unit (V-360).

The defect: `|o_x u + o_y v|` with a pixel basis against `|origin_offset_cells|` in cells produced
a `17.4897` ratio and refused a correction the held-out boards accepted. These cases pin the unit
rather than the number, so the same mistake cannot be re-introduced by a plausible-looking edit.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import exp131_group_fit as fit


def board(pitch=30.0, offset=(1.7, 1.0)):
    return {"read": {"origin": [0.0, 0.0], "u": [pitch, 0.0], "v": [0.0, -pitch]},
            "origin_offset_cells": list(offset)}


class ThePreflightIsOneUnit(unittest.TestCase):
    params = {"s_x": 1.12, "s_y": 1.12, "o_x": 1.36, "o_y": 0.27}

    def test_the_predicted_magnitude_is_in_cells_whatever_the_pixel_pitch(self):
        small = fit.preflight_arithmetic(self.params, [board(pitch=12.0)])
        large = fit.preflight_arithmetic(self.params, [board(pitch=60.0)])
        self.assertAlmostEqual(small["predicted_mean_magnitude_cells"],
                               large["predicted_mean_magnitude_cells"])
        self.assertLess(large["predicted_mean_magnitude_cells"], 5.0,
                        "a predicted shift of tens of cells means a pixel-space quantity slipped in")

    def test_the_predicted_magnitude_is_the_offset_vector_length(self):
        value = fit.preflight_arithmetic(self.params, [board()])
        self.assertAlmostEqual(value["predicted_mean_magnitude_cells"], (1.36 ** 2 + 0.27 ** 2) ** 0.5)

    def test_a_small_correction_is_not_refused(self):
        value = fit.preflight_arithmetic(self.params, [board(offset=(1.7, 1.0))])
        self.assertFalse(value["refused"])
        self.assertLess(value["ratio"], 2.0)

    def test_the_limit_still_refuses_a_correction_larger_than_the_measured_offset(self):
        value = fit.preflight_arithmetic({"s_x": 1.0, "s_y": 1.0, "o_x": 4.0, "o_y": 3.0},
                                         [board(offset=(0.5, 0.5))])
        self.assertTrue(value["refused"], "a 5-cell shift against a 0.7-cell offset must refuse")

    def test_a_zero_measured_offset_refuses_rather_than_dividing(self):
        value = fit.preflight_arithmetic(self.params, [board(offset=(0.0, 0.0))])
        self.assertTrue(value["refused"])


if __name__ == "__main__":
    unittest.main()
