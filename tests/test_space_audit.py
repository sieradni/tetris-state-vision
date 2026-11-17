"""The reclaim operation must remove bytes without removing a path or a receipt."""

import os
import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import space_audit


class SpaceAuditTests(unittest.TestCase):
    def test_duplicates_are_hard_linked_in_place(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = bytes(range(256)) * 16
            (root / "a.bin").write_bytes(payload)
            (root / "b.bin").write_bytes(payload)
            (root / "c.bin").write_bytes(b"different" * 512)

            report = space_audit.audit(root, 1, False)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["duplicate_files"], 1)
            self.assertEqual(report["duplicate_bytes"], len(payload))
            self.assertEqual(report["linked_files"], 0)
            self.assertFalse(os.path.samefile(root / "a.bin", root / "b.bin"))

            applied = space_audit.audit(root, 1, True)
            self.assertEqual(applied["status"], "passed")
            self.assertEqual(applied["linked_files"], 1)
            self.assertEqual(applied["failure_count"], 0)
            self.assertTrue(os.path.samefile(root / "a.bin", root / "b.bin"))
            self.assertFalse(os.path.samefile(root / "a.bin", root / "c.bin"))
            self.assertEqual((root / "a.bin").read_bytes(), payload)
            self.assertEqual((root / "b.bin").read_bytes(), payload)
            self.assertEqual((root / "c.bin").read_bytes(), b"different" * 512)

            again = space_audit.audit(root, 1, False)
            self.assertEqual(again["duplicate_files"], 0)

    def test_small_files_below_the_floor_are_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.bin").write_bytes(b"x")
            (root / "b.bin").write_bytes(b"x")
            report = space_audit.audit(root, 8 * 1024 * 1024, True)
            self.assertEqual(report["duplicate_files"], 0)
            self.assertEqual(report["linked_files"], 0)
            self.assertFalse(os.path.samefile(root / "a.bin", root / "b.bin"))
