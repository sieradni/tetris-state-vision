"""Contracts for the committed v4 render-effect report."""

import copy
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from render_effects_report_v4 import build_report, render_markdown  # noqa: E402


def _summary():
    return {
        "format": "corpus-audit-v4/1",
        "cases": 3,
        "groups": 3,
        "seed": 20261119,
        "splits": ["training"],
        "verdict": "corpus-valid",
        "render_effects": {
            "dimensions": [
                {"id": "effect.bloom", "kind": "capture-filter", "cases": 3,
                 "values": ["bloom"], "clients": ["synthetic"], "status": "covered"},
                {"id": "transform.resample", "kind": "capture-transform", "cases": 3,
                 "values": ["downsample", "upsample", "identity"],
                 "clients": ["synthetic"], "status": "covered"},
            ],
            "out_of_scope": [
                {"id": "fixed.occlusion", "kind": "absent-by-design",
                 "reason": "no released overlay"},
            ],
            "checks": {"declared_dimensions_covered": True},
            "defects": [],
        },
    }


class RenderEffectReportTests(unittest.TestCase):
    def test_covered_report_carries_the_forward_decision(self):
        report = build_report(_summary())
        self.assertEqual(report["verdict"], "covered")
        self.assertFalse(report["forward_decision"]["gpu_required_for_corpus"])
        self.assertEqual(report["forward_decision"]["corpus_device"], "cpu")
        self.assertFalse(report["forward_decision"]["exp017_is_blocker"])
        markdown = render_markdown(report)
        self.assertIn("Verdict: **covered**", markdown)
        self.assertIn("GPU required for corpus generation: `false`", markdown)
        self.assertIn("`fixed.occlusion`", markdown)

    def test_missing_dimension_makes_the_report_uncovered(self):
        summary = copy.deepcopy(_summary())
        summary["render_effects"]["checks"]["declared_dimensions_covered"] = False
        summary["render_effects"]["defects"] = ["effect.bloom has no exercising case"]
        report = build_report(summary)
        self.assertEqual(report["verdict"], "uncovered")
        self.assertIn("effect.bloom has no exercising case", report["defects"])


if __name__ == "__main__":
    unittest.main()
