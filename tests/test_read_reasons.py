"""The read's reasons: the registry, the documented table, and a real path for each.

`README`-facing contract: every outcome the read can reach has one stable identifier,
one exit status and one document rule (`tetris_vision.reasons.READ_REASONS`). These
tests exercise each reason through the real read path rather than a stub, and two guard
tests fail when the code, the documentation and the paths disagree: a reason listed
with no path that emits it, a reason emitted but not listed, or a listed row whose exit
or document rule differs from the registry.
"""
import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tetris_vision.reasons import READ_REASONS, REASON_DOCUMENTS, REASON_EXITS

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from tetris_vision.checkpoint import load_checkpoint, save_checkpoint
    from tetris_vision.cli import main
    from tetris_vision.model import ModelConfig, TetrisStateNet
    from tetris_vision.runtime import ImageParser
    from tetris_vision.tool import (batch_document, batch_exit, exit_code, open_image,
                                    read_image, record_for)

ROOT = Path(__file__).resolve().parents[1]
ROW = re.compile(r"^\| `(?P<exit>\d+)` \| `(?P<reason>[a-z-]+)` \| (?P<document>written|none) \|",
                 re.MULTILINE)
REASON_LINE = re.compile(r"tetris-vision(?: [a-z]+)?: (?P<reason>[a-z-]+): ")
# The seven a read reaches from its inputs and artifacts, and the three the command line reaches
# around it. Together they are the registry; a new reason fails both partitions until it is placed.
READ_LEVEL = ("needs-review", "input-invalid", "no-board-pixels", "solver-refused",
              "decode-failed", "checkpoint-missing", "checkpoint-invalid")
COMMAND_LEVEL = ("internal-failure", "read-unavailable", "usage-invalid")


@unittest.skipUnless(HAS_TORCH, "optional train dependency required")
class ReadReasonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.scratch = tempfile.TemporaryDirectory()
        cls.root = Path(cls.scratch.name)
        cls.artifact = cls.root/"artifact"
        cls.record = save_checkpoint(cls.artifact, TetrisStateNet(ModelConfig.pilot()),
                                     {"arguments": {"max_side": 96}})
        cls.parser = ImageParser.from_checkpoint(cls.artifact)
        cls.good = cls.root/"good.png"
        Image.new("RGB", (64, 80), (10, 20, 30)).save(cls.good)
        cls.clear = cls.root/"clear.png"
        Image.new("RGBA", (64, 80), (255, 0, 0, 0)).save(cls.clear)
        cls.corrupt = cls.root/"corrupt.png"
        cls.corrupt.write_bytes(b"\x89PNG\r\n\x1a\nnot really a png body")

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def read_path(self, reason):
        """Read one real path for one reason: (record, document or None)."""
        if reason == "input-invalid":
            return record_for(self.parser, self.root/"missing.png"), None
        if reason == "decode-failed":
            return record_for(self.parser, self.corrupt), None
        if reason == "no-board-pixels":
            document = read_image(self.parser, open_image(self.clear))
            return {"exit": exit_code(document), "reason": document["reason"]}, document
        if reason == "needs-review":
            document = read_image(self.parser, open_image(self.good))
            return {"exit": exit_code(document), "reason": document["reason"]}, document
        if reason == "solver-refused":
            document = read_image(self.parser, open_image(self.good), solver_hold="available")
            return {"exit": exit_code(document), "reason": document["reason"]}, document
        broken = Path(tempfile.mkdtemp(dir=self.root, prefix=f"reason-{reason}-"))/"artifact"
        save_checkpoint(broken, TetrisStateNet(ModelConfig.pilot()), {"arguments": {"max_side": 96}})
        if reason == "checkpoint-missing":
            (broken/"weights.pt").unlink()
        else:
            (broken/"weights.pt").write_bytes(b"not the weights")
        document = batch_document([self.good], checkpoint=broken)
        record = document["records"][0]
        return record, None

    def test_the_documented_table_is_the_registry(self):
        text = (ROOT/"docs"/"READ_TOOL.md").read_text(encoding="utf-8")
        rows = {reason: (int(code), written == "written")
                for code, reason, written in ROW.findall(text)}
        self.assertEqual(rows, {name: (spec["exit"], spec["document"])
                                for name, spec in READ_REASONS.items()})

    def test_the_help_prints_the_same_exits_and_reasons(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit) as stopped:
            main(["read", "--help"])
        self.assertEqual(stopped.exception.code, 0)
        text = stdout.getvalue()
        for name, spec in READ_REASONS.items():
            with self.subTest(reason=name):
                self.assertTrue(re.search(rf"^\s*{spec['exit']}\s+{re.escape(name)}\b", text,
                                          re.MULTILINE), name)

    def test_every_read_reason_has_a_path_and_no_path_is_unlisted(self):
        self.assertEqual(set(READ_REASONS), set(READ_LEVEL) | set(COMMAND_LEVEL))
        for name in READ_LEVEL:
            spec = READ_REASONS[name]
            with self.subTest(reason=name):
                record, document = self.read_path(name)
                self.assertEqual(record["reason"], name)
                self.assertEqual(record["exit"], REASON_EXITS[name])
                self.assertEqual(record["exit"], spec["exit"])
                self.assertEqual(document is not None, spec["document"])

    def run_command(self, command, *arguments, env=None):
        return subprocess.run((sys.executable, "-X", "utf8", "-m", "tetris_vision", command,
                               *arguments), cwd=ROOT, capture_output=True, text=True, env=env)

    def command_case(self, reason):
        """Run one real process for one reason: (exit, reason emitted, document written)."""
        scratch = Path(tempfile.mkdtemp(dir=self.root))
        out = scratch/"document.json"
        env = dict(os.environ)
        if reason == "needs-review":
            result = self.run_command("read", str(self.good), "--checkpoint", str(self.artifact),
                                      "--out", str(out))
        elif reason == "no-board-pixels":
            result = self.run_command("read", str(self.clear), "--checkpoint", str(self.artifact),
                                      "--out", str(out))
        elif reason == "solver-refused":
            result = self.run_command("read", str(self.good), "--checkpoint", str(self.artifact),
                                      "--solver-hold", "available", "--out", str(out))
        elif reason == "input-invalid":
            result = self.run_command("read", str(self.root/"missing.png"), "--checkpoint",
                                      str(self.artifact), "--out", str(out))
        elif reason == "decode-failed":
            result = self.run_command("read", str(self.corrupt), "--checkpoint", str(self.artifact),
                                      "--out", str(out))
        elif reason == "checkpoint-missing":
            result = self.run_command("read", str(self.good), "--checkpoint",
                                      str(self.root/"nowhere"), "--out", str(out))
        elif reason == "checkpoint-invalid":
            broken = scratch/"artifact"
            save_checkpoint(broken, TetrisStateNet(ModelConfig.pilot()),
                            {"arguments": {"max_side": 96}})
            (broken/"weights.pt").write_bytes(b"not the weights")
            result = self.run_command("read", str(self.good), "--checkpoint", str(broken),
                                      "--out", str(out))
        elif reason == "read-unavailable":
            shim = scratch/"shim"
            (shim/"torch").mkdir(parents=True)
            (shim/"torch"/"__init__.py").write_text("raise ImportError('blocked by the test shim')\n",
                                                     encoding="utf-8")
            env["PYTHONPATH"] = str(shim)
            result = self.run_command("read", str(self.good), "--checkpoint", str(self.artifact),
                                      "--out", str(out), env=env)
        elif reason == "usage-invalid":
            result = self.run_command("read", str(self.good), "--checkpoint", str(self.artifact),
                                      "--not-a-flag")
        else:
            result = self.run_command("read", str(self.good), "--checkpoint", str(self.artifact),
                                      "--out", str(scratch))
        match = REASON_LINE.search(result.stderr)
        emitted = (json.loads(out.read_text(encoding="utf-8"))["reason"]
                   if out.is_file() else (match.group("reason") if match else None))
        return result.returncode, emitted, out.is_file()

    def test_the_matrix_drives_every_exit_the_command_line_can_produce(self):
        seen = {}
        for reason in READ_REASONS:
            with self.subTest(reason=reason):
                code, emitted, written = self.command_case(reason)
                self.assertEqual(emitted, reason)
                self.assertEqual(code, REASON_EXITS[reason])
                self.assertEqual(written, READ_REASONS[reason]["document"])
                seen[reason] = code
        self.assertEqual(set(seen), set(READ_REASONS))
        self.assertEqual(len(set(seen.values())), len(seen),
                         "two reasons share one exit status")
        self.assertEqual(set(seen.values()), set(REASON_EXITS.values()),
                         "the command line returns a status no reason owns")

    def test_a_usage_error_raises_the_registry_status(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as stopped:
                main(["read", str(self.good), "--not-a-flag"])
        self.assertEqual(stopped.exception.code, REASON_EXITS["usage-invalid"])
        self.assertIn("usage-invalid", stderr.getvalue())

    def test_an_unwritable_document_is_an_internal_failure(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["read", str(self.good), "--checkpoint", str(self.artifact),
                         "--out", str(self.root)])
        self.assertEqual(code, REASON_EXITS["internal-failure"])
        self.assertIn("internal-failure", stderr.getvalue())
        self.assertRegex(stderr.getvalue(), r"internal-failure: \w+Error")

    def test_the_committed_matrix_rows_agree_with_the_registry(self):
        report = json.loads((ROOT/"docs"/"read-tool-batch-r4.json").read_text(encoding="utf-8"))
        rows = report["malformed_matrix"]["rows"]
        self.assertEqual(len(rows), 9)
        for row in rows:
            with self.subTest(case=row["case"]):
                self.assertIn(row["api_reason"], READ_REASONS)
                self.assertEqual(row["api_exit"], REASON_EXITS[row["api_reason"]])
                self.assertEqual(row["cli_exit"], row["api_exit"])
                self.assertFalse(row["cli_traceback"])
                self.assertEqual(row["cli_document"], row["api_reason"] in REASON_DOCUMENTS)
        mixed = report["malformed_matrix"]["mixed_batch"]
        self.assertEqual(mixed["by_exit"], {"0": 1, "2": 1, "3": 1, "4": 0, "5": 3,
                                            "6": 0, "7": 0})
        self.assertEqual(mixed["by_reason"]["decode-failed"], 3)
        self.assertEqual(mixed["cli_exit"], 2)
        self.assertTrue(mixed["document"])

    def test_a_missing_image_is_input_invalid_before_any_pixel_is_decoded(self):
        record, _ = self.read_path("input-invalid")
        self.assertEqual((record["exit"], record["reason"]), (2, "input-invalid"))
        self.assertIn("not found", record["detail"])
        out = self.root/"documents"/"missing.json"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["read", str(self.root/"missing.png"), "--checkpoint", str(self.artifact),
                         "--out", str(out)])
        self.assertEqual(code, 2)
        self.assertIn("input-invalid:", stderr.getvalue())
        self.assertFalse(out.exists())

    def test_a_corrupt_image_is_decode_failed(self):
        record, _ = self.read_path("decode-failed")
        self.assertEqual((record["exit"], record["reason"]), (5, "decode-failed"))
        self.assertIn("could not be decoded", record["detail"])
        out = self.root/"documents"/"corrupt.json"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["read", str(self.corrupt), "--checkpoint", str(self.artifact),
                         "--out", str(out)])
        self.assertEqual(code, 5)
        self.assertIn("decode-failed:", stderr.getvalue())
        self.assertFalse(out.exists())

    def test_a_transparent_render_is_no_board_pixels(self):
        record, document = self.read_path("no-board-pixels")
        self.assertEqual((record["exit"], record["reason"]), (3, "no-board-pixels"))
        self.assertEqual(document["decision"], "unsupported")
        self.assertIsNone(document["state"]["board"])
        self.assertEqual(document["abstentions"]["board_cells"], 0)
        self.assertEqual(document["runtime"]["threads"], 1)

    def test_an_uncalibrated_read_is_needs_review(self):
        record, document = self.read_path("needs-review")
        self.assertEqual((record["exit"], record["reason"]), (0, "needs-review"))
        self.assertEqual(document["decision"], "needs_review")
        self.assertIsNone(document["detail"])
        self.assertEqual(document["runtime"]["threads"], 1)
        self.assertEqual(document["schema_version"], "1.4")
        self.assertEqual(document["review"]["status"], "required")

    def test_a_requested_solver_conversion_is_solver_refused(self):
        record, document = self.read_path("solver-refused")
        self.assertEqual((record["exit"], record["reason"]), (4, "solver-refused"))
        self.assertEqual(document["solver"]["status"], "refused")
        self.assertTrue(document["solver"]["reasons"])
        self.assertIn("solver.reasons", document["detail"])

    def test_an_absent_checkpoint_part_is_checkpoint_missing(self):
        record, _ = self.read_path("checkpoint-missing")
        self.assertEqual((record["exit"], record["reason"]), (6, "checkpoint-missing"))
        self.assertIn("incomplete", record["detail"])
        out = self.root/"documents"/"missing-checkpoint.json"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["read", str(self.good), "--checkpoint", str(self.root/"nowhere"),
                         "--out", str(out)])
        self.assertEqual(code, 6)
        self.assertIn("checkpoint-missing:", stderr.getvalue())
        self.assertFalse(out.exists())

    def test_a_corrupt_checkpoint_is_checkpoint_invalid(self):
        record, _ = self.read_path("checkpoint-invalid")
        self.assertEqual((record["exit"], record["reason"]), (7, "checkpoint-invalid"))
        self.assertIn("checksum", record["detail"])
        broken = self.root/"unreadable-manifest"
        save_checkpoint(broken, TetrisStateNet(ModelConfig.pilot()), {"arguments": {"max_side": 96}})
        (broken/"manifest.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(ValueError) as refused:
            load_checkpoint(broken)
        self.assertEqual(type(refused.exception).reason, "checkpoint-invalid")
        out = self.root/"documents"/"bad-checkpoint.json"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["read", str(self.good), "--checkpoint", str(broken), "--out", str(out)])
        self.assertEqual(code, 7)
        self.assertIn("checkpoint-invalid:", stderr.getvalue())
        self.assertFalse(out.exists())

    def test_a_batch_names_each_reason_and_exits_with_the_lowest_code(self):
        directory = self.root/"mixed"
        directory.mkdir()
        Image.new("RGB", (64, 80), (10, 20, 30)).save(directory/"good.png")
        Image.new("RGBA", (64, 80), (255, 0, 0, 0)).save(directory/"clear.png")
        (directory/"corrupt.png").write_bytes(self.corrupt.read_bytes())
        document = batch_document([directory], checkpoint=self.artifact)
        reasons = {record["reason"] for record in document["records"]}
        self.assertEqual(reasons, {"needs-review", "no-board-pixels", "decode-failed"})
        self.assertEqual(document["summary"]["by_reason"]["decode-failed"], 1)
        self.assertEqual(document["summary"]["by_reason"]["no-board-pixels"], 1)
        self.assertEqual(batch_exit(document), 3)
        self.assertEqual(document["schema_version"], "1.4")
        self.assertEqual(sum(document["summary"]["by_review"].values()),
                         document["summary"]["images"] - document["summary"]["failed"])
        for record in document["records"]:
            self.assertIn(record["reason"], READ_REASONS)
            self.assertEqual(record["exit"], REASON_EXITS[record["reason"]])

    def test_a_failed_checkpoint_makes_the_whole_batch_checkpoint_missing(self):
        broken = self.root/"batch-checkpoint"
        save_checkpoint(broken, TetrisStateNet(ModelConfig.pilot()), {"arguments": {"max_side": 96}})
        (broken/"manifest.json").unlink()
        document = batch_document([self.good], checkpoint=broken)
        self.assertEqual(document["checkpoint"]["status"], "failed")
        self.assertEqual(document["checkpoint"]["reason"], "checkpoint-missing")
        self.assertEqual(document["summary"]["by_exit"]["6"], document["summary"]["images"])
        self.assertEqual(batch_exit(document), 6)
        self.assertEqual(document["summary"]["failed"], document["summary"]["images"])
        self.assertNotIn("model_id", document["records"][0])


if __name__ == "__main__":
    unittest.main()
