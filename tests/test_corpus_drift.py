"""PLAN Step 1c: the corpus gate is routine work, not a milestone surprise.

`docs/corpus-drift-pin.json` is written by the gate itself and recomputed here on every call to
`unittest discover -s tests`, so a fresh checkout hits it without anyone remembering a bespoke
command. It covers three independent things: the digests of every generation and audit module the
corpus depends on, the bytes and facts of the committed audit artifact, and a declared `72`-case
probe of actually generated pixels and labels. Any one of them moving fails loudly with the file
that moved and the command that re-issues the pin, instead of leaving the committed audit quietly
describing an older corpus.
"""

import json
import sys
import tempfile
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from corpus_audit import (PROBE, audit_v3, content_digest, generation_sources, pin_record,
                          probe_cases, probe_digest, verify_pin)

PIN = ROOT / "docs" / "corpus-drift-pin.json"


class DriftPinTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(PIN.is_file(), f"the corpus drift pin is missing: {PIN}")
        self.pin = json.loads(PIN.read_text(encoding="utf-8"))

    def test_the_pin_describes_the_committed_audit(self):
        artifact = json.loads((ROOT / self.pin["audit"]["artifact"]).read_text(encoding="utf-8"))
        self.assertEqual(artifact["verdict"], "corpus-valid")
        self.assertEqual(artifact["verdict"], self.pin["audit"]["verdict"])
        for key in ("cases", "groups", "seed", "splits"):
            self.assertEqual(artifact[key], self.pin["audit"][key], key)

    def test_the_pin_covers_the_generation_and_audit_sources(self):
        self.assertEqual(sorted(self.pin["sources"]), generation_sources(ROOT))
        for name in ("scripts/corpus_audit.py", "scripts/m2_stream_v3.py",
                     "src/tetris_vision/clients.py", "src/tetris_vision/play.py",
                     "src/tetris_vision/render_v3.py", "src/tetris_vision/holdout.py"):
            self.assertIn(name, self.pin["sources"])

    def test_the_probe_is_the_declared_population(self):
        spec = {key: self.pin["probe"][key]
                for key in ("groups", "views", "splits", "capture_side")}
        self.assertEqual(spec["groups"], PROBE["groups"])
        self.assertEqual(spec["groups"] * spec["views"] * len(spec["splits"]),
                         self.pin["probe"]["cases"])

    def test_the_committed_tree_reproduces_the_pin(self):
        # The whole mechanism: sources, artifact bytes and the generated probe, all recomputed.
        self.assertEqual(verify_pin(self.pin, ROOT), self.pin["probe"]["sha256"])

    def test_the_digest_ignores_line_endings_but_not_content(self):
        # `* text=auto eol=lf` stores LF and a Windows checkout has CRLF: the same committed
        # content must digest the same on both, while a real edit must not.
        with tempfile.TemporaryDirectory() as scratch:
            crlf, lf = Path(scratch) / "crlf.txt", Path(scratch) / "lf.txt"
            crlf.write_bytes(b"a\r\nb\r\n")
            lf.write_bytes(b"a\nb\n")
            self.assertEqual(content_digest(crlf), content_digest(lf))
            lf.write_bytes(b"a\nc\n")
            self.assertNotEqual(content_digest(crlf), content_digest(lf))

    def test_the_probe_is_reproducible_case_by_case(self):
        rows = probe_cases(self.pin["audit"]["seed"], self.pin["probe"])
        self.assertEqual(len(rows), self.pin["probe"]["cases"])
        self.assertEqual(probe_digest(rows), self.pin["probe"]["sha256"])
        self.assertEqual(len({row["sample_id"] for row in rows}), len(rows))

    # Negative controls: the instrument must refuse, not merely agree.
    def test_a_changed_source_digest_is_refused(self):
        mutated = json.loads(json.dumps(self.pin))
        first = sorted(mutated["sources"])[0]
        mutated["sources"][first] = "0" * 64
        with self.assertRaises(ValueError) as caught:
            verify_pin(mutated, ROOT)
        self.assertIn(first, str(caught.exception))

    def test_an_unlisted_source_is_refused(self):
        mutated = json.loads(json.dumps(self.pin))
        mutated["sources"]["scripts/not_a_source.py"] = "0" * 64
        with self.assertRaises(ValueError) as caught:
            verify_pin(mutated, ROOT)
        self.assertIn("not_a_source.py", str(caught.exception))

    def test_a_stale_artifact_digest_is_refused(self):
        mutated = json.loads(json.dumps(self.pin))
        mutated["audit"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError) as caught:
            verify_pin(mutated, ROOT)
        self.assertIn("bytes changed", str(caught.exception))

    def test_a_stale_probe_is_refused(self):
        mutated = json.loads(json.dumps(self.pin))
        mutated["probe"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError) as caught:
            verify_pin(mutated, ROOT, rows=[])
        self.assertIn("probe", str(caught.exception).lower())

    def test_a_pin_cannot_bless_an_artifact_it_does_not_describe(self):
        # A small real audit whose facts differ from the committed one must be refused as a pin.
        report = audit_v3(1, 1)
        with self.assertRaises(ValueError) as caught:
            pin_record(report, self.pin["audit"]["artifact"], ROOT, 1)
        self.assertIn("does not describe", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
