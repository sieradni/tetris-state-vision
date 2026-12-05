"""The capture classifier's contract: 166 known ids, one answer each, a stable digest.

The page records a grouping label and nothing else, so these tests hold the three
things that keep the export bindable: every sample is a manifest `sample_id` and
appears once, the entries are sorted and digested over their content, and an invalid
answer is refused instead of written. They need no torch, no server and no network.
"""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "tools" / "classify" / "server.py"

spec = importlib.util.spec_from_file_location("classify_server", MODULE)
classify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(classify)

MANIFEST = ROOT / "data" / "real-pilot-drafts" / "manifest.jsonl"


def write_png(path, width, height):
    """A header-only PNG: enough for the IHDR reader, and nothing else is read."""
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" +
                     struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0) + b"\x00"*4)


class BoxGeometry(unittest.TestCase):
    def test_a_normalised_box_becomes_percentages(self):
        rect = classify.box_to_percent([0.5, 0.5, 0.2, 0.4])
        self.assertAlmostEqual(rect["left"], 40.0)
        self.assertAlmostEqual(rect["top"], 30.0)
        self.assertAlmostEqual(rect["width"], 20.0)
        self.assertAlmostEqual(rect["height"], 40.0)

    def test_the_label_file_name_maps_to_the_capture_name(self):
        self.assertEqual(classify.label_image_name("0c50a8e6-Screenshot_2026-06-25_220157"),
                         "Screenshot 2026-06-25 220157.png")
        self.assertEqual(classify.label_image_name("Screenshot_2026-06-25_220157"),
                         "Screenshot 2026-06-25 220157.png")

    def test_the_capture_date_comes_from_the_name(self):
        self.assertEqual(classify.capture_date("Screenshot 2026-06-25 220157.png"),
                         "2026-06-25 22:01:57")
        self.assertIsNone(classify.capture_date("board.png"))

    def test_the_png_header_is_read_without_a_decoder(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "one.png"
            write_png(path, 864, 826)
            self.assertEqual(classify.png_size(path), (864, 826))
            path.write_bytes(b"not an image at all")
            self.assertIsNone(classify.png_size(path))
            self.assertIsNone(classify.png_size(Path(directory) / "absent.png"))


class LabelsAndAnswers(unittest.TestCase):
    def test_a_group_name_is_validated(self):
        self.assertEqual(classify.validate_group("  fourwide  "), "fourwide")
        for bad in ("", "   ", "a\nb", "a\tb", "x"*65, None, 3):
            with self.assertRaises(ValueError):
                classify.validate_group(bad)

    def test_the_list_keeps_order_and_drops_duplicates(self):
        self.assertEqual(classify.validate_labels(["b", "a", "b"]), ["b", "a"])
        with self.assertRaises(ValueError):
            classify.validate_labels([])
        with self.assertRaises(ValueError):
            classify.validate_labels("not a list")

    def test_an_unknown_sample_is_refused(self):
        with self.assertRaises(ValueError):
            classify.apply_answer({}, {"known"}, {"sample_id": "absent", "group": "fourwide"})

    def test_flagged_must_be_a_boolean(self):
        with self.assertRaises(ValueError):
            classify.apply_answer({}, {"known"}, {"sample_id": "known", "group": "x",
                                                  "flagged": "yes"})

    def test_a_clear_removes_the_entry(self):
        session = {"known": {"group": "fourwide", "flagged": False}}
        self.assertIsNone(classify.apply_answer(session, {"known"},
                                                {"sample_id": "known", "group": None}))
        self.assertNotIn("known", session)

    def test_a_flag_without_a_group_is_kept_and_is_not_an_answer(self):
        session = {}
        saved = classify.apply_answer(session, {"known"},
                                      {"sample_id": "known", "group": None, "flagged": True})
        self.assertEqual(saved, {"group": None, "flagged": True, "note": ""})
        self.assertFalse(any(entry.get("group") for entry in session.values()))


class Export(unittest.TestCase):
    samples = [{"sample_id": sample_id} for sample_id in ("ccc", "aaa", "bbb")]

    def test_entries_are_sorted_and_carry_the_answer(self):
        session = {"ccc": {"group": "fourwide", "flagged": False},
                   "aaa": {"group": "fourtris", "flagged": True}}
        payload = classify.export_payload(self.samples, session, ["fourtris", "fourwide"],
                                          created="2026-12-05T00:00:00Z")
        self.assertEqual([entry["sample_id"] for entry in payload["entries"]], ["aaa", "ccc"])
        self.assertEqual(payload["source"], "owner-mcq")
        self.assertEqual(payload["format"], "capture-groups/1")

    def test_the_digest_is_over_the_content_and_is_stable(self):
        session = {"aaa": {"group": "fourtris", "flagged": False}}
        first = classify.export_payload(self.samples, session, ["fourtris"],
                                        created="2026-12-05T00:00:00Z")
        later = classify.export_payload(self.samples, session, ["fourtris"],
                                        created="2027-01-01T00:00:00Z")
        self.assertEqual(first["sha256"], later["sha256"])
        self.assertEqual(first["sha256"], classify.digest_of(first))
        moved = classify.export_payload(self.samples,
                                        {"aaa": {"group": "fourwide", "flagged": False}},
                                        ["fourtris"], created="2026-12-05T00:00:00Z")
        self.assertNotEqual(first["sha256"], moved["sha256"])

    def test_no_board_label_is_ever_exported(self):
        session = {"aaa": {"group": "fourtris", "flagged": False}}
        payload = classify.export_payload(self.samples, session, ["fourtris"])
        self.assertEqual(set(payload["entries"][0]), {"sample_id", "group", "flagged", "note"})

    def test_state_round_trips_through_the_atomic_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            classify.save_json(path, {"a": {"group": "b", "flagged": False}})
            self.assertEqual(classify.load_json(path, {}),
                             {"a": {"group": "b", "flagged": False}})
            self.assertFalse(path.with_name(path.name + ".tmp").exists())
            self.assertEqual(classify.load_json(Path(directory) / "absent.json", {"d": 1}),
                             {"d": 1})


class Notes(unittest.TestCase):
    """A note describes the image; it is never a board label and never an answer."""

    samples = [{"sample_id": "aaa"}]

    def test_a_note_is_stripped_and_bounded(self):
        self.assertEqual(classify.validate_note("  board cropped at the top  "),
                         "board cropped at the top")
        self.assertEqual(classify.validate_note(None), "")
        with self.assertRaises(ValueError):
            classify.validate_note(3)
        with self.assertRaises(ValueError):
            classify.validate_note("x" * 501)

    def test_a_note_alone_is_kept_and_is_not_an_answer(self):
        session = {}
        saved = classify.apply_answer(session, {"known"},
                                      {"sample_id": "known", "group": None,
                                       "note": "queue cropped"})
        self.assertEqual(saved, {"group": None, "flagged": False, "note": "queue cropped"})
        self.assertFalse(any(entry.get("group") for entry in session.values()))

    def test_a_note_is_kept_when_a_group_is_recorded_beside_it(self):
        session = {}
        known = {"known"}
        classify.apply_answer(session, known, {"sample_id": "known", "note": "odd skin"})
        classify.apply_answer(session, known, {"sample_id": "known", "group": "fourtris",
                                               "note": "odd skin"})
        self.assertEqual(session["known"],
                         {"group": "fourtris", "flagged": False, "note": "odd skin"})

    def test_the_export_carries_the_note_and_nulls_it_when_absent(self):
        with_note = classify.export_payload(self.samples,
                                            {"aaa": {"note": "no hold panel"}}, ["fourtris"])
        self.assertEqual(with_note["entries"][0]["note"], "no hold panel")
        without = classify.export_payload(self.samples,
                                          {"aaa": {"group": "fourtris", "flagged": False}},
                                          ["fourtris"])
        self.assertIsNone(without["entries"][0]["note"])

    def test_a_clear_removes_the_note_too(self):
        session = {"known": {"group": None, "flagged": False, "note": "odd"}}
        self.assertIsNone(classify.apply_answer(session, {"known"},
                                                {"sample_id": "known", "group": None}))
        self.assertNotIn("known", session)


class TheManifest(unittest.TestCase):
    """The page must classify exactly the manifest's captures, once each."""

    @classmethod
    def setUpClass(cls):
        if not MANIFEST.is_file():
            raise unittest.SkipTest(f"no manifest at {MANIFEST}")
        header, rows = classify.read_manifest(MANIFEST)
        cls.header, cls.rows = header, rows
        root = Path(header["image_root"])
        cls.images_present = root.is_dir()
        cls.samples = classify.build_samples(MANIFEST, labels_dir=None)

    def test_every_sample_is_a_manifest_id_and_appears_once(self):
        ids = [sample["sample_id"] for sample in self.samples]
        self.assertEqual(len(ids), len(self.rows))
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(set(ids), {row["sample_id"] for row in self.rows})

    def test_the_order_is_the_capture_name_so_sessions_sit_together(self):
        names = [sample["image"] for sample in self.samples]
        self.assertEqual(names, sorted(names))

    def test_every_sample_names_its_image_and_its_date(self):
        for sample in self.samples:
            self.assertTrue(sample["image"].endswith(".png"))
            self.assertIsNotNone(sample["date"])

    def test_an_answer_writes_only_known_ids(self):
        session = {}
        for sample in self.samples:
            classify.apply_answer(session, {s["sample_id"] for s in self.samples},
                                  {"sample_id": sample["sample_id"], "group": "fourtris"})
        payload = classify.export_payload(self.samples, session, ["fourtris"])
        self.assertEqual(len(payload["entries"]), len(self.samples))
        ids = [entry["sample_id"] for entry in payload["entries"]]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(ids, sorted({row["sample_id"] for row in self.rows}))

    def test_the_sizes_are_read_where_the_captures_are_present(self):
        if not self.images_present:
            self.skipTest("the captures are not on this machine")
        sized = [sample for sample in self.samples if sample["width"]]
        self.assertEqual(len(sized), len(self.samples))
        for sample in sized[:5]:
            self.assertGreater(sample["width"], 0)
            self.assertGreater(sample["height"], 0)

    def test_sample_boxes_are_absent_without_a_label_export(self):
        self.assertTrue(all(sample["boxes"] is None for sample in self.samples))


if __name__ == "__main__":
    unittest.main()
