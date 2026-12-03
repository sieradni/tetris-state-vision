"""The batch read: deterministic order, summary counts, and hostile input as a record."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
import zlib

from PIL import Image, ImageDraw

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from tetris_vision.checkpoint import save_checkpoint
    from tetris_vision.cli import main
    from tetris_vision.dataset import generate
    from tetris_vision.model import ModelConfig, TetrisStateNet
    from tetris_vision.runtime import ImageParser
    from tetris_vision.tool import (InputError, batch_document, batch_exit, collect_inputs,
                                    exit_code, open_image, peak_rss_bytes, read_image, record_for)


def png_bytes(size=(64, 64), color=(10, 20, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def oversized_png(width=4000, height=4000):
    """A one-pixel PNG whose header claims dimensions above the input ceiling."""
    data = bytearray(png_bytes((1, 1)))
    chunk = data.index(b"IHDR")
    struct.pack_into(">II", data, chunk + 4, width, height)
    struct.pack_into(">I", data, chunk + 17,
                     zlib.crc32(bytes(data[chunk:chunk + 17])) & 0xFFFFFFFF)
    return bytes(data)


@unittest.skipUnless(HAS_TORCH, "optional train dependency required")
class BatchReadTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.scratch = tempfile.TemporaryDirectory()
        self.root = Path(self.scratch.name)
        self.record = save_checkpoint(self.root/"artifact", TetrisStateNet(ModelConfig.pilot()),
                                      {"arguments": {"max_side": 96}})
        self.parser = ImageParser.from_checkpoint(self.root/"artifact")
        self.images = self.root/"images"
        self.images.mkdir()
        for name, color in (("c-board", (10, 20, 30)), ("a-board", (40, 50, 60)),
                            ("b-board", (70, 80, 90))):
            Image.new("RGB", (64, 80), color).save(self.images/f"{name}.png")
        self.nested = self.images/"nested"
        self.nested.mkdir()
        Image.new("RGB", (64, 80), (1, 2, 3)).save(self.nested/"d-board.png")

    def tearDown(self):
        self.scratch.cleanup()

    def test_records_are_sorted_by_resolved_posix_path(self):
        document = batch_document([self.images], checkpoint=self.root/"artifact")
        names = [record["input"] for record in document["records"]]
        self.assertEqual(names, sorted(names))
        self.assertEqual(len(names), 4)
        self.assertEqual(len(set(names)), 4)
        self.assertTrue(any(name.endswith("nested/d-board.png") for name in names))
        self.assertEqual(document["inputs"]["order"],
                         "records are sorted by their resolved input path in POSIX form")

    def test_ordering_does_not_follow_creation_order(self):
        reversed_root = self.root/"reversed"
        reversed_root.mkdir()
        for name in ("z-board", "m-board", "a-board"):
            Image.new("RGB", (64, 80), (5, 5, 5)).save(reversed_root/f"{name}.png")
        first = batch_document([reversed_root], checkpoint=self.root/"artifact")
        second = batch_document([reversed_root], checkpoint=self.root/"artifact")
        self.assertEqual([record["input"] for record in first["records"]],
                         [record["input"] for record in second["records"]])
        self.assertEqual(len(first["records"]), 3)

    def test_the_summary_counts_every_record_and_reason(self):
        (self.images/"broken.png").write_bytes(b"")
        document = batch_document([self.images], checkpoint=self.root/"artifact")
        summary = document["summary"]
        self.assertEqual(summary["images"], 5)
        self.assertEqual(sum(summary["by_exit"].values()), 5)
        self.assertEqual(sum(summary["by_reason"].values()), 5)
        self.assertEqual(summary["by_exit"]["5"], 1)
        self.assertEqual(summary["by_reason"]["decode-failed"], 1)
        self.assertEqual(sum(summary["by_decision"].values()), 4)
        self.assertGreater(summary["wall_seconds"], 0.)
        self.assertGreater(document["runtime"]["total_image_ms"], 0.)
        self.assertIsNotNone(document["runtime"]["median_latency_ms"])
        self.assertEqual(batch_exit(document), 5)

    def test_one_bad_input_does_not_stop_the_batch(self):
        (self.images/"broken.png").write_bytes(b"")
        document = batch_document([self.images], checkpoint=self.root/"artifact")
        good = [record for record in document["records"] if record["input"].endswith("a-board.png")]
        bad = [record for record in document["records"] if record["input"].endswith("broken.png")]
        self.assertEqual(len(good), 1)
        self.assertIn("state", good[0])
        self.assertEqual(bad[0]["exit"], 5)
        self.assertEqual(bad[0]["reason"], "decode-failed")
        self.assertIn("could not be decoded", bad[0]["detail"])

    def test_the_cli_writes_one_batch_document_and_aggregates_its_code(self):
        (self.images/"broken.png").write_bytes(b"")
        path = self.root/"documents"/"batch.json"
        code = main(["read", str(self.images), "--checkpoint", str(self.root/"artifact"),
                     "--out", str(path)])
        document = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(document["mode"], "batch")
        self.assertEqual(code, 5)
        broken = [record for record in document["records"]
                  if record["input"].endswith("broken.png")]
        self.assertEqual((broken[0]["exit"], broken[0]["reason"]), (5, "decode-failed"))
        self.assertEqual(document["summary"]["images"], 5)
        self.assertEqual(document["checkpoint"]["model_id"], self.record["weights_sha256"])

    def test_an_all_good_batch_exits_zero_only_when_every_record_does(self):
        document = batch_document([self.images], checkpoint=self.root/"artifact")
        codes = {record["exit"] for record in document["records"]}
        self.assertEqual(document["summary"]["by_exit"]["2"], 0)
        self.assertEqual(batch_exit(document), 0 if codes == {0} else min(codes))
        self.assertEqual(batch_exit(document), 0 if codes == {0} else 3)


@unittest.skipUnless(HAS_TORCH, "optional train dependency required")
class HostileInputTests(unittest.TestCase):
    """Every row of the malformed matrix: a documented code, a reason, no traceback."""

    def setUp(self):
        torch.set_num_threads(1)
        self.scratch = tempfile.TemporaryDirectory()
        self.root = Path(self.scratch.name)
        self.record = save_checkpoint(self.root/"artifact", TetrisStateNet(ModelConfig.pilot()),
                                      {"arguments": {"max_side": 96}})
        self.parser = ImageParser.from_checkpoint(self.root/"artifact")
        self.good = self.root/"good.png"
        Image.new("RGB", (64, 80), (10, 20, 30)).save(self.good)

    def tearDown(self):
        self.scratch.cleanup()

    def row(self, path, **options):
        return record_for(self.parser, path, **options)

    def test_a_truncated_png_is_an_input_error(self):
        path = self.root/"truncated.png"
        path.write_bytes(png_bytes()[:40])
        record = self.row(path)
        self.assertEqual((record["exit"], record["reason"]), (5, "decode-failed"))
        self.assertIn("could not be decoded", record["detail"])

    def test_a_zero_byte_file_is_an_input_error(self):
        path = self.root/"zero.png"
        path.write_bytes(b"")
        record = self.row(path)
        self.assertEqual((record["exit"], record["reason"]), (5, "decode-failed"))

    def test_a_text_file_with_an_image_extension_is_an_input_error(self):
        path = self.root/"text.png"
        path.write_text("not an image", encoding="utf-8")
        record = self.row(path)
        self.assertEqual((record["exit"], record["reason"]), (5, "decode-failed"))
        self.assertIn("could not be decoded", record["detail"])

    def test_a_directory_where_an_image_belongs_is_an_input_error(self):
        record = self.row(self.root)
        self.assertEqual((record["exit"], record["reason"]), (2, "input-invalid"))
        self.assertIn("directory", record["detail"])

    def test_oversized_dimensions_are_refused_before_decoding(self):
        path = self.root/"huge.png"
        path.write_bytes(oversized_png())
        record = self.row(path)
        self.assertEqual((record["exit"], record["reason"]), (2, "input-invalid"))
        self.assertIn("input ceiling", record["detail"])
        bomb = self.root/"bomb.png"
        bomb.write_bytes(oversized_png(20000, 20000))
        record = self.row(bomb)
        self.assertEqual((record["exit"], record["reason"]), (2, "input-invalid"))
        self.assertIn("input ceiling", record["detail"])

    def test_an_unlocatable_board_is_unsupported(self):
        path = self.root/"empty-alpha.png"
        Image.new("RGBA", (64, 80), (255, 0, 0, 0)).save(path)
        record = self.row(path)
        self.assertEqual((record["exit"], record["reason"]), (3, "no-board-pixels"))
        self.assertEqual(record["decision"], "unsupported")
        self.assertIsNone(record["state"]["board"])
        self.assertEqual(record["abstentions"]["board_cells"], 0)

    def test_an_unreadable_path_is_an_input_error(self):
        blocked = self.root/"not-a-directory.png"
        Image.new("RGB", (64, 80), (1, 1, 1)).save(blocked)
        record = self.row(blocked/"child.png")
        self.assertEqual((record["exit"], record["reason"]), (2, "input-invalid"))
        self.assertIn("not found", record["detail"])

    def test_a_checkpoint_with_a_missing_part_makes_every_record_an_input_error(self):
        broken = self.root/"broken-artifact"
        save_checkpoint(broken, TetrisStateNet(ModelConfig.pilot()), {"arguments": {"max_side": 96}})
        (broken/"weights.pt").unlink()
        document = batch_document([self.root], checkpoint=broken)
        self.assertEqual(document["checkpoint"]["status"], "failed")
        self.assertEqual(document["summary"]["by_exit"]["6"], document["summary"]["images"])
        self.assertTrue(all(record["exit"] == 6 for record in document["records"]))
        self.assertEqual(document["checkpoint"]["reason"], "checkpoint-missing")
        self.assertIn("incomplete", document["checkpoint"]["reasons"][0])

    def test_a_checkpoint_with_a_wrong_part_makes_every_record_an_input_error(self):
        broken = self.root/"wrong-artifact"
        save_checkpoint(broken, TetrisStateNet(ModelConfig.pilot()), {"arguments": {"max_side": 96}})
        (broken/"weights.pt").write_bytes(b"not the weights")
        document = batch_document([self.root], checkpoint=broken)
        self.assertEqual(document["checkpoint"]["status"], "failed")
        self.assertEqual(document["checkpoint"]["reason"], "checkpoint-invalid")
        self.assertTrue(all(record["exit"] == 7 for record in document["records"]))
        self.assertIn("checksum", document["checkpoint"]["reasons"][0])

    def test_every_hostile_row_reaches_the_cli_without_a_traceback(self):
        directory = self.root/"matrix"
        directory.mkdir()
        (directory/"zero.png").write_bytes(b"")
        (directory/"text.png").write_text("not an image", encoding="utf-8")
        (directory/"truncated.png").write_bytes(png_bytes()[:40])
        (directory/"huge.png").write_bytes(oversized_png())
        Image.new("RGBA", (64, 80), (255, 0, 0, 0)).save(directory/"empty-alpha.png")
        Image.new("RGB", (64, 80), (10, 20, 30)).save(directory/"good.png")
        stderr = io.StringIO()
        out = self.root/"documents"/"matrix.json"
        with contextlib.redirect_stderr(stderr):
            code = main(["read", str(directory), "--checkpoint", str(self.root/"artifact"),
                         "--out", str(out)])
        self.assertEqual(code, 2)
        self.assertTrue(out.is_file())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertEqual(stderr.getvalue(), "")
        reasons = json.loads(out.read_text(encoding="utf-8"))["summary"]["by_reason"]
        self.assertEqual((reasons["decode-failed"], reasons["input-invalid"],
                          reasons["no-board-pixels"], reasons["needs-review"]), (3, 1, 1, 1))

    def test_the_single_image_path_writes_no_document_on_an_input_error(self):
        stderr = io.StringIO()
        out = self.root/"documents"/"single.json"
        with contextlib.redirect_stderr(stderr):
            code = main(["read", str(self.root/"missing.png"), "--checkpoint",
                         str(self.root/"artifact"), "--out", str(out)])
        self.assertEqual(code, 2)
        self.assertFalse(out.exists())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_collect_inputs_reports_missing_arguments_and_empty_directories(self):
        with self.assertRaises(InputError):
            collect_inputs([])
        empty = self.root/"empty"
        empty.mkdir()
        with self.assertRaises(InputError):
            collect_inputs([empty])
        inputs, excluded, rejected = collect_inputs([self.good, self.root/"missing.png"])
        self.assertEqual([path.name for path in inputs], ["good.png"])
        self.assertEqual(excluded, [])
        self.assertEqual(rejected[0]["exit"], 2)


class DirectorySelectionTests(unittest.TestCase):
    """A generated directory is read as its renders, and every auxiliary image is named (V-348)."""

    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.root = Path(cls.scratch.name)
        cls.output = cls.root/"output"
        generate(cls.output, count=2, seed=20261202, profile="diverse")
        cls.artifact = cls.root/"artifact"
        save_checkpoint(cls.artifact, TetrisStateNet(ModelConfig.pilot()),
                        {"arguments": {"max_side": 96}})

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def copy(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        copy = Path(scratch.name)/"output"
        shutil.copytree(self.output, copy)
        return copy

    def test_a_generated_directory_is_read_as_the_renders_its_manifest_names(self):
        inputs, excluded, rejected = collect_inputs([self.output])
        self.assertEqual(len(inputs), 10)
        self.assertTrue(all(path.name == "image.png" for path in inputs))
        self.assertEqual(len(excluded), len(list(self.output.rglob("*.png"))) - 10)
        self.assertEqual(rejected, [])
        names = {Path(entry["input"]).name for entry in excluded}
        self.assertTrue(all(name == "montage.png" or name.startswith("mask-") for name in names))
        self.assertEqual({entry["reason"] for entry in excluded}, {"not-a-render"})

    def test_the_document_counts_every_excluded_image_with_its_reason(self):
        document = batch_document([self.output], checkpoint=self.artifact)
        excluded = len(list(self.output.rglob("*.png"))) - 10
        self.assertEqual(document["summary"]["images"], 10)
        self.assertEqual(document["summary"]["excluded"], excluded)
        self.assertEqual(document["summary"]["excluded_reasons"], {"not-a-render": excluded})
        self.assertEqual(len(document["inputs"]["excluded"]), excluded)
        self.assertTrue(all(record["input"].endswith("image.png")
                            for record in document["records"]))
        self.assertEqual(batch_exit(document), 0)

    def test_a_directory_without_a_manifest_reads_every_image_it_holds(self):
        plain = self.root/"plain"
        plain.mkdir()
        for name in ("a.png", "b.png"):
            Image.new("RGB", (64, 80), (10, 20, 30)).save(plain/name)
        inputs, excluded, rejected = collect_inputs([plain])
        self.assertEqual([path.name for path in inputs], ["a.png", "b.png"])
        self.assertEqual((excluded, rejected), ([], []))

    def test_a_corrupt_auxiliary_page_is_excluded_without_being_opened(self):
        output = self.copy()
        next(output.rglob("mask-*.png")).write_bytes(b"not a mask")
        document = batch_document([output], checkpoint=self.artifact)
        self.assertEqual(document["summary"]["images"], 10)
        self.assertEqual(document["summary"]["by_exit"]["2"], 0)
        self.assertEqual(document["summary"]["excluded"],
                         len(list(output.rglob("*.png"))) - 10)

    def test_a_declared_render_that_is_missing_becomes_a_record_with_exit_2(self):
        output = self.copy()
        next(output.rglob("image.png")).unlink()
        inputs, excluded, rejected = collect_inputs([output])
        self.assertEqual(len(inputs), 9)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(Path(rejected[0]["input"]).name, "image.png")
        self.assertEqual((rejected[0]["exit"], rejected[0]["reason"]), (2, "input-invalid"))
        self.assertIn("is missing", rejected[0]["detail"])

    def test_the_cli_reads_every_render_in_the_directory_and_names_the_rest(self):
        out = self.root/"documents"/"directory.json"
        code = main(["read", str(self.output), "--checkpoint", str(self.artifact),
                     "--out", str(out)])
        self.assertEqual(code, 0)
        document = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(len(document["records"]), 10)
        self.assertEqual(document["summary"]["excluded"],
                         len(list(self.output.rglob("*.png"))) - 10)


if __name__ == "__main__":
    unittest.main()


ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    """The committed measurement must cover the renders it names, not every PNG nearby (V-347)."""

    def test_the_committed_measurement_covers_the_renders_it_names(self):
        report = json.loads((ROOT / "docs" / "read-tool-batch-r3.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "measured")
        self.assertEqual(report["images"]["renders"], report["images"]["generated"])
        self.assertGreaterEqual(report["images"]["renders"], 20)
        self.assertEqual(report["batch"]["images"], report["images"]["renders"])
        self.assertEqual(report["per_image_processes"]["images"], report["images"]["renders"])
        self.assertEqual(report["batch"]["summary"]["images"], report["batch"]["images"])
        self.assertEqual(report["batch"]["exit"], 0)
        rows = {row["case"]: row for row in report["malformed_matrix"]["rows"]}
        self.assertEqual(len(rows), 9)
        for name, row in rows.items():
            with self.subTest(case=name):
                self.assertIn(row["api_exit"], (2, 3))
                self.assertIn(row["api_reason"], ("input-error", "unsupported"))
                self.assertFalse(row["cli_traceback"])
        mixed = report["malformed_matrix"]["mixed_batch"]
        self.assertEqual(mixed["good_records"], 1)
        self.assertGreater(mixed["by_exit"]["2"], 0)
        self.assertFalse(mixed["cli_traceback"])

    def test_the_committed_directory_measurement_accounts_for_every_render(self):
        report = json.loads((ROOT / "docs" / "read-tool-dir-r4.json").read_text(encoding="utf-8"))
        images = report["images"]
        self.assertEqual(images["renders"], images["generated"])
        self.assertGreaterEqual(images["renders"], 20)
        self.assertEqual(images["excluded_reasons"], {"not-a-render": images["excluded"]})
        self.assertEqual(len(report["rounds"]), 3)
        for row in report["rounds"]:
            self.assertEqual(set(row["arms"]), {"in-process", "fresh-process", "cli"})
            for arm in row["arms"].values():
                self.assertEqual(arm["images"], images["renders"])
                self.assertEqual(arm["excluded"], images["excluded"])
                self.assertEqual(arm["exit"], 0)
            self.assertFalse(row["arms"]["cli"]["traceback"])
        comparison = report["comparison"]
        self.assertEqual(comparison["verdict"], "closed")
        self.assertLess(abs(comparison["gap_cli_minus_fresh_ms"]),
                        0.10 * comparison["cli_median_ms"])
        self.assertEqual(len(comparison["per_round_gaps_ms"]), 3)
        spawns = report["per_image_processes"]
        self.assertEqual(spawns["images"], images["renders"])
        self.assertEqual(spawns["exit_codes"], [0])
        self.assertEqual(spawns["tracebacks"], 0)
        self.assertGreater(comparison["spawn_over_batch"], 1.0)
        corrupt = report["corrupt_auxiliary"]
        self.assertEqual(corrupt["records"], images["renders"])
        self.assertEqual(corrupt["excluded"], images["excluded"])
        self.assertFalse(corrupt["traceback"])
        rows = {row["case"]: row for row in report["malformed_matrix"]["rows"]}
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(row["api_exit"] in (2, 3) for row in rows.values()))
        self.assertFalse(any(row["cli_traceback"] for row in rows.values()))


class ThreadReportTests(unittest.TestCase):
    """The declared thread count is a measured lever, not a declaration (V-351)."""

    def test_the_committed_thread_measurement_prices_the_flag(self):
        report = json.loads((ROOT / "docs" / "read-tool-threads-r1.json").read_text(encoding="utf-8"))
        self.assertEqual(report["declared_threads"], [1, 2, 4])
        self.assertGreaterEqual(report["inputs"]["images"], 20)
        self.assertGreater(report["inputs"]["excluded"], 0)
        self.assertEqual(report["inputs"]["rejected"], 0)
        summary = report["summary"]
        self.assertEqual(sorted(summary), ["1", "2", "4"])
        self.assertGreater(summary["1"]["median_ms"], summary["2"]["median_ms"])
        self.assertGreater(summary["2"]["median_ms"], summary["4"]["median_ms"])
        self.assertGreaterEqual(summary["4"]["speedup_vs_1"], 1.5)
        for round_index in range(report["rounds"]):
            ordered = [row for row in report["rows"] if row["round"] == round_index + 1]
            self.assertEqual(len(ordered), 3)
            medians = {row["threads"]: row["median_ms"] for row in ordered}
            self.assertGreater(medians[1], medians[2])
            self.assertGreater(medians[2], medians[4])
        for arm in ("1", "2", "4"):
            rounds = summary[arm]["rounds"]
            self.assertEqual(len(rounds), report["rounds"])
            self.assertLess(max(rounds)-min(rounds), 0.10*max(rounds))
