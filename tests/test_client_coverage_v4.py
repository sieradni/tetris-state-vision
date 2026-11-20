"""Corpus v4 client-matrix and screenshot-coverage contracts."""

import copy
import sys
from collections import Counter
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.client_matrix_v4 import (  # noqa: E402
    CAPTURE_CLASSES, COMPONENTS, client_matrix, component_requirements,
    expected_component_map,
)
from client_coverage_v4 import build_report, render_markdown  # noqa: E402


def _synthetic_summary():
    summary = {
        "client_coverage": {},
        "render_effects": {
            "dimensions": [
                {"id": "effect.bloom", "kind": "capture-filter", "cases": 2,
                 "values": ["bloom"], "status": "covered"},
            ],
            "out_of_scope": [
                {"id": "fixed.occlusion", "kind": "absent-by-design",
                 "reason": "no released overlay"},
            ],
            "checks": {"declared_dimensions_covered": True},
            "defects": [],
        },
    }
    for row in client_matrix():
        expected = expected_component_map()[row["name"]]
        summary["client_coverage"][row["name"]] = {
            "family": row["family"],
            "ui": row["ui"],
            "held_out": row["held_out"],
            "cases": 2,
            "splits": {row["split"]: 2},
            "captures": {str(row["capture"]): 2},
            "components": {component: int(expected[component]) for component in COMPONENTS},
            "expected_components": expected,
            "missing_components": [],
        }
    return summary


class ClientMatrixTests(unittest.TestCase):
    def test_matrix_covers_the_declared_split_and_viewports(self):
        rows = client_matrix()
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({row["name"] for row in rows}), 20)
        self.assertEqual(Counter(row["split"] for row in rows),
                         {"training": 14, "development": 3, "audit": 3})
        self.assertEqual({row["capture"] for row in rows}, set(CAPTURE_CLASSES))

    def test_matrix_follows_renderer_layout(self):
        expected = expected_component_map()
        self.assertTrue(expected["stream_neon_v4"]["webcam"])
        self.assertTrue(expected["stream_neon_v4"]["chat"])
        self.assertTrue(expected["stream_neon_v4"]["ad_banner"])
        self.assertTrue(expected["mobile_dark_v4"]["touch_controls"])
        self.assertTrue(expected["mobile_dark_v4"]["buttons"])
        self.assertTrue(expected["console_tv_v4"]["garbage_meter"])
        self.assertTrue(expected["console_tv_v4"]["players"])
        self.assertTrue(expected["arcade_cga_v4"]["garbage_meter"])
        self.assertFalse(expected["console_green_v4"]["ghost"])
        self.assertFalse(expected["console_green_v4"]["hold"])
        self.assertFalse(expected["handheld_dmg_v4"]["hold"])
        self.assertTrue(all(not row["occlusion"] for row in expected.values()))

    def test_component_requirements_are_not_empty(self):
        requirements = component_requirements()
        self.assertEqual(requirements["board"], [row["name"] for row in client_matrix()])
        self.assertEqual(requirements["occlusion"], [])
        self.assertEqual(len(requirements["ghost"]), 19)
        self.assertEqual(len(requirements["webcam"]), 2)


class CoverageReportTests(unittest.TestCase):
    def test_complete_synthetic_measurement_is_covered(self):
        report = build_report(_synthetic_summary())
        self.assertEqual(report["verdict"], "covered")
        self.assertEqual(report["uncovered_clients"], [])
        self.assertEqual(report["uncovered_components"], [])
        self.assertTrue(report["effect_coverage"])
        self.assertEqual(report["uncovered_effects"], [])
        self.assertTrue(all(row["review_sheet_present"] for row in report["clients"]))
        self.assertTrue(all(row["covered"] for row in report["viewports"]))
        occlusion = next(row for row in report["components"]
                         if row["component"] == "occlusion")
        self.assertTrue(occlusion["absent_by_design"])
        self.assertEqual(occlusion["cases"], 0)
        markdown = render_markdown(report)
        self.assertIn("Verdict: **covered**", markdown)
        self.assertIn("`console_green_v4`", markdown)
        self.assertIn("Render-effect coverage", markdown)
        self.assertIn("`effect.bloom`", markdown)

    def test_missing_declared_component_breaks_coverage(self):
        summary = copy.deepcopy(_synthetic_summary())
        summary["client_coverage"]["web_clean_v4"]["components"]["hold"] = 0
        report = build_report(summary)
        self.assertEqual(report["verdict"], "uncovered")
        self.assertIn("hold", report["uncovered_components"])
        row = next(row for row in report["clients"] if row["name"] == "web_clean_v4")
        self.assertIn("hold", row["missing_components"])
        self.assertFalse(row["covered"])

    def test_missing_client_breaks_coverage(self):
        summary = copy.deepcopy(_synthetic_summary())
        del summary["client_coverage"]["stream_dark_v4"]
        report = build_report(summary)
        self.assertEqual(report["verdict"], "uncovered")
        self.assertIn("stream_dark_v4", report["uncovered_clients"])

    def test_missing_effect_coverage_breaks_coverage(self):
        summary = copy.deepcopy(_synthetic_summary())
        summary["render_effects"]["dimensions"][0]["status"] = "missing"
        summary["render_effects"]["checks"]["declared_dimensions_covered"] = False
        summary["render_effects"]["defects"] = ["effect.bloom has no exercising case"]
        report = build_report(summary)
        self.assertEqual(report["verdict"], "uncovered")
        self.assertFalse(report["effect_coverage"])
        self.assertEqual(report["uncovered_effects"], ["effect.bloom"])


if __name__ == "__main__":
    unittest.main()
