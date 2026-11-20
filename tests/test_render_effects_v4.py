"""Contracts for renderer-derived v4 effect coverage and its sparse variants."""

import random
import sys
from pathlib import Path
import unittest

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.clients_v4 import (  # noqa: E402
    ALL_CLIENTS_V4, EFFECT_STYLES, GHOST_STYLES, PIECE_STYLES,
)
from tetris_vision.render_effects_v4 import (  # noqa: E402
    EffectCoverage, OUT_OF_SCOPE, declared_dimensions, measure, renderer_effect_filters,
)
from tetris_vision.render_v4 import _effects, _noise_image  # noqa: E402
from m2_stream_v4 import EVAL_SEED, sample_case_v4  # noqa: E402


def _covered_rows():
    rows = []
    styles = [(piece, ghost) for piece in PIECE_STYLES for ghost in GHOST_STYLES]
    for index, (piece, ghost) in enumerate(styles):
        rows.append({
            "client": "synthetic",
            "effects": list(EFFECT_STYLES),
            "crop": True,
            "crop_fraction": 0.04,
            "gamma": 1.08,
            "contrast": 0.94,
            "perspective": 0.015,
            "blur": 0.3,
            "noise": 0.02,
            "jpeg": 86,
            "rotate": 0.7,
            "piece": piece,
            "ghost": ghost,
            "resample": ("downsample", "upsample", "identity")[index % 3],
        })
    return rows


class EffectContractTests(unittest.TestCase):
    def test_effect_filters_come_from_renderer_gates(self):
        self.assertEqual(set(renderer_effect_filters()), set(EFFECT_STYLES))
        ids = {row["id"] for row in declared_dimensions()}
        for style in EFFECT_STYLES:
            self.assertIn(f"effect.{style}", ids)
        for field in ("crop", "crop_fraction", "gamma", "contrast", "perspective", "blur",
                      "noise", "jpeg", "rotate"):
            self.assertIn(f"transform.{field}", ids)
        self.assertIn("transform.resample", ids)

    def test_every_declared_filter_changes_pixels(self):
        image = _noise_image((96, 96), random.Random(7)).convert("RGBA")
        template = ALL_CLIENTS_V4[0]
        for style in EFFECT_STYLES:
            from dataclasses import replace
            client = replace(template, effects=(style,))
            changed = _effects(image.copy(), client, random.Random(3))
            difference = ImageChops.difference(image.convert("RGB"), changed.convert("RGB"))
            self.assertIsNotNone(difference.getbbox(),
                                 f"{style} did not change a noisy capture")

    def test_out_of_scope_rows_carry_reasons(self):
        ids = {row["id"] for row in OUT_OF_SCOPE}
        self.assertEqual(ids, {
            "fixed.piece_jitter",
            "fixed.active_shadow_offset_blur",
            "fixed.floating_piece_offset",
            "fixed.occlusion",
        })
        self.assertTrue(all(row["reason"] for row in OUT_OF_SCOPE))
        self.assertIn("No ClientV4 jitter/wobble field",
                      next(row for row in OUT_OF_SCOPE
                           if row["id"] == "fixed.piece_jitter")["reason"])


class EffectCoverageTests(unittest.TestCase):
    def test_complete_sparse_measurement_is_covered(self):
        report = measure(_covered_rows())
        self.assertEqual(report["checks"]["declared_dimensions_covered"], True)
        self.assertEqual(report["defects"], [])
        self.assertTrue(all(row["cases"] > 0 for row in report["dimensions"]))
        self.assertGreater(report["cases"], 0)

    def test_a_population_scoped_transform_is_not_a_baseline_defect(self):
        # `crop_fraction` is a declared axis of the admitted population only.  A baseline gate must
        # report it as population-scoped rather than demanding an exercising baseline case.
        rows = [dict(row, crop_fraction=0.0, gamma=1.0, contrast=1.0)
                for row in _covered_rows()]
        baseline = EffectCoverage("v4")
        for row in rows:
            baseline.add(row)
        report = baseline.report()
        for field in ("crop_fraction", "gamma", "contrast"):
            row = next(item for item in report["dimensions"]
                       if item["id"] == f"transform.{field}")
            self.assertEqual(row["status"], "population-scoped")
            self.assertTrue(row["reason"])
        self.assertEqual(report["defects"], [])
        admitted = EffectCoverage("v4b")
        for row in _covered_rows():
            admitted.add(row)
        self.assertEqual(admitted.report()["defects"], [])

    def test_missing_declared_effect_fails_the_gate(self):
        rows = _covered_rows()
        for row in rows:
            row["effects"] = [style for style in row["effects"] if style != "aberration"]
        report = measure(rows)
        self.assertFalse(report["checks"]["declared_dimensions_covered"])
        self.assertIn("effect.aberration has no exercising case", report["defects"])

    def test_missing_resample_class_fails_the_gate(self):
        rows = _covered_rows()
        for row in rows:
            row["resample"] = "downsample"
        report = measure(rows)
        self.assertFalse(report["checks"]["declared_dimensions_covered"])
        self.assertTrue(any("transform.resample is missing values" in defect
                            for defect in report["defects"]))

    def test_crop_variant_is_exercised_by_an_existing_case(self):
        case = sample_case_v4(1, 1, "training", EVAL_SEED)
        self.assertTrue(case.record["appearance"]["crop"])
        self.assertEqual(case.record["effect_variant"]["overrides"], {"crop": True})

    def test_missing_filter_variants_are_applied_without_new_cases(self):
        aberration = sample_case_v4(3, 0, "training", EVAL_SEED)
        vignette = sample_case_v4(10, 0, "training", EVAL_SEED)
        self.assertEqual(aberration.record["appearance"]["effects"], ["aberration"])
        self.assertEqual(vignette.record["appearance"]["effects"], ["vignette"])
        self.assertEqual(aberration.record["client"], "custom_glass_v4")
        self.assertEqual(vignette.record["client"], "minimal_light_v4")

    def test_resample_metadata_is_classified(self):
        case = sample_case_v4(0, 0, "training", EVAL_SEED)
        appearance = case.record["appearance"]
        self.assertIn(appearance["resample"], ("downsample", "upsample", "identity"))
        self.assertEqual(len(appearance["source_canvas"]), 2)
        self.assertAlmostEqual(
            appearance["resample_scale"],
            appearance["canvas"][0] / max(1, appearance["source_canvas"][0]), places=2)


if __name__ == "__main__":
    unittest.main()
