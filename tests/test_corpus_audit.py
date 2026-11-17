"""The audit must state every gate axis as a measured count, not as an implication."""

import json
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from corpus_audit import audit_v2, audit_v3

NAMED = ("monochrome_cases", "crop_cases", "blur_cases", "cell_occlusion_cases",
         "cells_occluded", "non_vertical_queue_cases", "perspective_cases",
         "rotation_cases", "compression_cases", "noise_cases", "effect_cases")


class CorpusAuditTests(unittest.TestCase):
    def test_small_audit_reports_world_validity_and_named_counts(self):
        report = audit_v3(1, 2)
        self.assertEqual(report["corpus"], "v3")
        self.assertEqual(report["cases"], 18)
        self.assertEqual(report["world_validity"]["floating_cells"], 0)
        self.assertEqual(report["world_validity"]["unsupported_components"], 0)
        self.assertEqual(report["world_validity"]["ghost_rate"], 1.0)
        self.assertEqual(report["world_validity"]["queue_rate"], 1.0)
        self.assertEqual(report["identifiability"]["alias_label_violations"], 0)
        for key in NAMED:
            self.assertIn(key, report["named_axes"])
            self.assertGreaterEqual(report["named_axes"][key], 0)
        self.assertEqual(report["checks"]["admitted_cases_readable"], True)
        self.assertEqual(report["checks"]["alias_label_integrity"], True)
        # Eighteen cases cannot reach every coverage axis; the audit must say so.
        self.assertEqual(report["verdict"], "corpus-invalid")
        self.assertTrue(report["defects"])

    def test_committed_summary_is_valid_and_every_axis_is_observable(self):
        artifact = json.loads((ROOT / "docs" / "corpus-v3-audit.json").read_text(encoding="utf-8"))
        self.assertEqual(artifact["verdict"], "corpus-valid")
        self.assertEqual(artifact["defects"], [])
        self.assertEqual(artifact["world_validity"]["floating_cells"], 0)
        self.assertEqual(artifact["world_validity"]["unsupported_components"], 0)
        self.assertEqual(artifact["world_validity"]["ghost_rate"], 1.0)
        self.assertEqual(artifact["world_validity"]["queue_rate"], 1.0)
        self.assertEqual(artifact["identifiability"]["alias_label_violations"], 0)
        named = artifact["named_axes"]
        for key in NAMED:
            self.assertGreater(named[key], 0, key)
        self.assertGreater(len(named["effect_names"]), 0)
        for key, row in artifact["axes"].items():
            self.assertGreaterEqual(row["achieved"], row["minimum"], key)
        for key, ok in artifact["checks"].items():
            self.assertTrue(ok, key)

    def test_v2_audit_still_runs(self):
        report = audit_v2(1, 1)
        self.assertEqual(report["corpus"], "v2")
        self.assertIn(report["verdict"], {"corpus-valid", "corpus-invalid"})


class DirectionGuardTests(unittest.TestCase):
    """DIRECTION section 3: generation may be explicit; the read path may not import it."""

    GENERATION = ("play", "clients", "render_v3")

    def test_read_path_never_imports_a_generation_module(self):
        source = ROOT / "src" / "tetris_vision"
        read_path = [path for path in sorted(source.glob("*.py"))
                     if path.stem not in self.GENERATION]
        self.assertGreater(len(read_path), 10)
        for path in read_path:
            text = path.read_text(encoding="utf-8")
            for name in self.GENERATION:
                self.assertNotIn(f"import {name}\n", text, path.name)
                self.assertNotIn(f"from .{name} import", text, path.name)
                self.assertNotIn(f"from tetris_vision.{name} import", text, path.name)

    def test_generation_modules_are_imported_only_by_the_sampler(self):
        source = ROOT / "src" / "tetris_vision"
        importers = []
        for path in sorted(source.glob("*.py")):
            if path.stem in self.GENERATION:
                continue
            text = path.read_text(encoding="utf-8")
            if any(f"import {name}" in text for name in self.GENERATION):
                importers.append(path.stem)
        self.assertEqual(importers, [])
        sampler = (ROOT / "scripts" / "m2_stream_v3.py").read_text(encoding="utf-8")
        for name in self.GENERATION:
            self.assertIn(name, sampler)
