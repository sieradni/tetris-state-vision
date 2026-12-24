"""The second reader for unfamiliar games, its fixture, and the corrected landing-mark labels."""
import hashlib
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import audit_ghost_labels
import metamorphic_real
import read_snapshot
from tetris_vision import clean, clean_open

FIXTURE = ROOT / "data" / "real-clean-benchmark" / "open-games-r1-expected.json"
CELL, LEFT, TOP = 26, 180, 40
PREVIEWS = {"T": ((0, 0), (1, 0), (2, 0), (1, 1)), "O": ((0, 0), (1, 0), (0, 1), (1, 1)),
            "L": ((0, 0), (1, 0), (2, 0), (2, 1)), "S": ((0, 0), (1, 0), (1, 1), (2, 1))}
STACK = [(x, 0) for x in range(10) if x != 4] + [(x, 1) for x in range(3, 9) if x != 4] + [(8, 2)]
PIECE = [(4, 15), (5, 15), (5, 14), (6, 14)]


def drawn_game(field, grid, block, piece, mark, paper):
    """A game with one paint for every locked block, which no rule about colour names."""
    image = Image.new("RGB", (640, 600), paper)
    draw = ImageDraw.Draw(image)

    def box(x, y, colour, size=CELL, left=LEFT, bottom=TOP + 20 * CELL, inset=1):
        draw.rectangle((left + x * size + inset, bottom - (y + 1) * size + inset,
                        left + (x + 1) * size - 1 - inset, bottom - y * size - 1 - inset), fill=colour)

    draw.rectangle((LEFT, TOP, LEFT + 10 * CELL - 1, TOP + 20 * CELL - 1), fill=grid)
    for x in range(10):
        for y in range(20):
            box(x, y, field)
    for x, y in STACK:
        box(x, y, block)
    drop = clean_open._fall(PIECE, set(STACK))
    ghost = sorted(clean_open._lower(PIECE, drop))
    for x, y in ghost:
        box(x, y, mark)
    for x, y in PIECE:
        box(x, y, piece)
    for index, name in enumerate("TOL"):
        for x, y in PREVIEWS[name]:
            box(x, y, piece, 20, 490, 150 + 90 * index, 0)
    return image, ghost


class SecondReaderTests(unittest.TestCase):
    def test_a_light_game_with_grey_blocks_is_read_whole(self):
        image, ghost = drawn_game((250, 250, 248), (226, 226, 224), (110, 110, 112), (40, 40, 44),
                                  (205, 205, 210), (240, 238, 230))
        read = clean_open.read_open(np.asarray(image))
        self.assertLess(max(abs(a - b) for a, b in zip(
            read["frame"], (LEFT, TOP + 20 * CELL, CELL, CELL))), 0.4 * CELL)
        self.assertEqual(sorted(read["locked"]), sorted(STACK))
        self.assertEqual(sorted(read["active"]), sorted(PIECE))
        self.assertEqual(sorted(read["ghost"]), ghost)
        self.assertEqual(read["queue"], list("TOL"))
        self.assertIsNone(read["hold"])

    def test_two_locked_blocks_of_one_shape_are_no_piece_and_mark(self):
        """V-513: the lower of two stacked T pieces was one shade darker."""
        upper = [(3, 4), (4, 4), (5, 4), (4, 5)]
        lower = [(x, y - 2) for x, y in upper]
        for shade, marked in ((165, False), (60, True)):
            looks = np.zeros((clean_open.CELLS, clean_open.PATCH, clean_open.PATCH, 3), np.float32)
            for cells, colour in ((upper, (190, 60, 190)), (lower, (shade, shade / 3, shade)),
                                  ([(x, y) for x in range(10) for y in (0, 1) if x != 7], (60, 90, 200))):
                for x, y in cells:
                    looks[y * 10 + x] = colour
            gap = looks.max(-1).mean((1, 2)).reshape(20, 10)
            rim = np.zeros((20, 10, clean_open.PATCH, clean_open.PATCH))
            _, piece, mark, _ = clean_open._piece_and_mark(looks, gap, rim, 30.0, set())
            self.assertEqual(mark == frozenset(lower), marked, (shade, piece, mark))

    def test_lettering_over_the_field_is_no_block(self):
        image, _ = drawn_game((250, 250, 248), (226, 226, 224), (110, 110, 112), (40, 40, 44),
                              (205, 205, 210), (240, 238, 230))
        draw = ImageDraw.Draw(image)
        for x in range(1, 9):  # upright strokes, each over less than half of a cell
            draw.rectangle((LEFT + x * CELL + 9, TOP + 9 * CELL + 3, LEFT + x * CELL + 16,
                            TOP + 10 * CELL - 4), fill=(20, 20, 20))
        read = clean_open.read_open(np.asarray(image))
        self.assertEqual(sorted(read["locked"]), sorted(STACK))
        self.assertEqual(sorted(read["active"]), sorted(PIECE))

    def test_a_thick_border_under_the_field_is_no_row(self):
        page = (128, 128, 130)
        image, _ = drawn_game((250, 250, 248), (226, 226, 224), (60, 110, 200), (200, 60, 60),
                              (240, 180, 180), page)
        frames = clean_open._Frames(np.asarray(image).astype(np.float32))
        frame = (LEFT, TOP + 20 * CELL, CELL, CELL)
        self.assertFalse(clean_open._stands_on_border(frames.table, frame))
        self.assertTrue(clean_open._stands_on_border(frames.table, (LEFT, frame[1] + CELL, CELL, CELL)))

    def test_a_grey_piece_among_coloured_blocks_needs_a_mark_however_faint(self):
        field, grey = (16, 16, 20), (150, 150, 150)
        image, ghost = drawn_game(field, (30, 30, 36), (40, 90, 220), grey, field, (60, 60, 70))
        self.assertIsNone(clean_open.read_open(np.asarray(image))["active"])
        draw = ImageDraw.Draw(image)
        for x, y in ghost:  # an outline that leaves the cells as empty as the others
            left, bottom = LEFT + x * CELL, TOP + (20 - y) * CELL
            draw.rectangle((left + 2, bottom - CELL + 2, left + CELL - 3, bottom - 3), outline=(42, 42, 48))
        read = clean_open.read_open(np.asarray(image))
        self.assertEqual((sorted(read["active"]), sorted(read["ghost"])), (sorted(PIECE), ghost))

    def test_no_playfield_gives_no_read(self):
        self.assertIsNone(clean_open.read_open(np.full((300, 400, 3), 90, np.uint8)))

    def test_a_whole_familiar_read_is_not_doubted(self):
        frame = next(item for item in metamorphic_real.load_frames(("independent",))
                     if item["split"] == "dev" and item["frame"]["ghost"]["piece"])
        image = Image.open(frame["path"]).convert("RGB")
        state, info = clean.read_clean(image)
        self.assertEqual(clean_open.doubts(np.asarray(image), state, info), [])
        self.assertNotIn("open_read", info)

    def test_a_piece_that_has_landed_on_its_mark_is_hardly_doubted(self):
        from dataclasses import replace
        frame = next(item for item in metamorphic_real.load_frames(("independent",))
                     if item["split"] == "dev" and item["frame"]["ghost"]["piece"])
        image = Image.open(frame["path"]).convert("RGB")
        state, info = clean.read_clean(image)
        landed = replace(state, active=replace(state.active, cells=state.ghost.cells))
        self.assertEqual(clean_open.doubts(np.asarray(image), landed, info), ["landed"])
        # Alone it is a weak hint: a second read of a middling score does not replace the first.
        middling = dict(clean_open.read_open(np.asarray(image)), rank=30.0,
                        score=clean_open.LEAST_SCORE_WEAK - 0.1)
        with mock.patch.object(clean_open, "read_open", lambda *_: middling):
            self.assertIs(clean_open.second_opinion(np.asarray(image), landed, info)[0], landed)
        # One that sees the same board but no preview empties the queue, unless it stands above.
        few = replace(state, queue=replace(state.queue, items=state.queue.items[:1]))
        same = dict(middling, score=6.0, queue=[], hold=None, active=set(state.active.cells), ghost=None,
                    locked=frozenset((column, row) for row, line in enumerate(state.board.rows)
                                     for column, cell in enumerate(line) if cell.occupied))
        with mock.patch.object(clean_open, "read_open", lambda *_: same):
            for above in (True, False):
                with mock.patch.object(clean_open, "_shown_above", lambda *_: above):
                    taken = clean_open.second_opinion(np.asarray(image), few, info)[0]
                self.assertEqual(taken is few, above)
        # Nor does one that stands a row lower.
        left, bottom, wide, tall = middling["frame"]
        lower = dict(middling, frame=(left, bottom + tall, wide, tall), other_rank=30.0)
        with mock.patch.object(clean_open, "read_open", lambda *_: lower):
            self.assertIs(clean_open.second_opinion(np.asarray(image), landed, info)[0], landed)
        # A missing queue says nothing against a piece and ghost that fit, unless the other read
        # sees a ghost too.
        bare = replace(state, queue=replace(state.queue, items=()))
        blind = dict(middling, ghost=None, queue=[])
        differs = dict(blind, locked=blind["locked"] - {min(blind["locked"])})
        with mock.patch.object(clean_open, "read_open", lambda *_: differs):
            self.assertIs(clean_open.second_opinion(np.asarray(image), bare, info)[0], bare)
        # Where it sees the very same cells and few previews, the ghost is the first reader's alone.
        with mock.patch.object(clean_open, "read_open", lambda *_: blind):
            other, _ = clean_open.second_opinion(np.asarray(image), bare, info)
        self.assertNotEqual(other.ghost.status, "observed")
        with mock.patch.object(clean_open, "read_open", lambda *_: middling):
            self.assertIn("open_read", clean_open.second_opinion(np.asarray(image), bare, info)[1])
        # A sure read that confirms piece and ghost but sees more blocks may see lettering.
        cell = next(cell for cell in ((column, 19) for column in range(10))
                    if cell not in middling["locked"] | set(middling["active"]))
        more = dict(middling, score=9.0, locked=middling["locked"] | {cell},
                    colours={**middling["colours"], cell: np.zeros(3)})
        with mock.patch.object(clean_open, "read_open", lambda *_: more):
            other, _ = clean_open.second_opinion(np.asarray(image), bare, info)
        self.assertEqual(other.board, bare.board)
        # Previews read block by block show a wrong size of block, so there the ghost may be wrong too.
        square = replace(state.queue.items[0], piece="O")
        blocky = replace(state, queue=replace(state.queue, items=(square,) * 4))
        with mock.patch.object(clean_open, "read_open", lambda *_: blind):
            other, _ = clean_open.second_opinion(np.asarray(image), blocky, info)
        self.assertNotEqual(other.ghost.status, "observed")
        aside = replace(state, ghost=replace(state.ghost, cells=state.active.cells))
        self.assertEqual(clean_open.doubts(np.asarray(image), aside, info), ["ghost-elsewhere"])

    def test_a_second_read_that_sees_part_of_a_queue_does_not_shorten_it(self):
        from dataclasses import replace
        frame = next(item for item in metamorphic_real.load_frames(("independent",))
                     if item["split"] == "dev" and item["frame"]["ghost"]["piece"])
        image = Image.open(frame["path"]).convert("RGB")
        state, info = clean.read_clean(image)
        icon = replace(state.queue.items[0], piece="J")
        full = tuple(replace(icon, piece=piece) for piece in "JJJOJST")
        doubted = replace(state, ghost=replace(state.ghost, cells=state.active.cells),
                          queue=replace(state.queue, items=full), hold=replace(icon, piece="O"))
        part = dict(clean_open.read_open(np.asarray(image)), rank=30.0,
                    score=clean_open.LEAST_SCORE + 1, queue=list("JOJST"), hold=None)
        with mock.patch.object(clean_open, "read_open", lambda *_: part):
            other, note = clean_open.second_opinion(np.asarray(image), doubted, info)
        self.assertIn("open_read", note)
        self.assertEqual("".join(item.piece for item in other.queue.items), "JJJOJST")
        self.assertEqual((other.hold.piece, note["hold"]), ("O", "O"))
        self.assertEqual(note["queue"], list("JJJOJST"))

    def test_the_confidence_rule_judges_the_read_that_is_returned(self):
        """V-519: a read was trusted for the previews and the ghost of the one it had replaced."""
        from dataclasses import replace
        from tetris_vision import clean_confidence
        frame = next(item for item in metamorphic_real.load_frames(("independent",))
                     if item["split"] == "dev" and item["frame"]["ghost"]["piece"])
        image = Image.open(frame["path"]).convert("RGB")
        state, info = clean.read_clean(image)
        self.assertTrue(clean_confidence.evaluate(info["features"])["in_envelope"])
        square = replace(state.queue.items[0], piece="O")
        blocky = replace(state, queue=replace(state.queue, items=(square,) * 4))
        single = dict(clean_open.read_open(np.asarray(image)), rank=30.0, queue=["T"], hold=None,
                      score=clean_open.LEAST_SCORE + 1)
        with mock.patch.object(clean_open, "read_open", lambda *_: single):
            other, note = clean_open.second_opinion(np.asarray(image), blocky, info)
        self.assertEqual([item.piece for item in other.queue.items], ["T"])
        self.assertEqual((note["features"]["queue_len"], note["features"]["hold_present"]), (1.0, 0.0))
        self.assertIn("envelope-gate:queue-missing",
                      clean_confidence.evaluate(note["features"])["reasons"])

    def test_a_weak_second_read_does_not_replace_the_first(self):
        image, _ = drawn_game((250, 250, 248), (226, 226, 224), (110, 110, 112), (40, 40, 44),
                              (205, 205, 210), (240, 238, 230))
        weak = dict(clean_open.read_open(np.asarray(image)), score=0.0, queue=[])
        kept, clean_open.read_open = clean_open.read_open, lambda *_: weak
        try:
            state, info = clean_open.second_opinion(np.asarray(image), None, {"lattice": None})
        finally:
            clean_open.read_open = kept
        self.assertIsNone(state)
        self.assertNotIn("open_read", info)

    def test_real_unfamiliar_games_read_exactly(self):
        import real_screenshot_scorecard as scorecard
        from tetris_vision.runtime import ImageParser
        from tetris_vision.tool import read_image
        names = {"michaelhoste-tetris-react-142", "arsenic-atg-tetris-69", "spypunk-tetris-116",
                 "marcin-chwedczuk-tetris-js-273"}
        parser = ImageParser.from_checkpoint(scorecard.DEFAULT_CHECKPOINT)
        frames = [item for item in metamorphic_real.load_frames(("open-games-r1",))
                  if item["frame"]["sample_id"] in names]
        self.assertEqual(len(frames), len(names))
        for item in frames:
            with self.subTest(item["frame"]["sample_id"]):
                self.assertEqual(item["split"], "dev")
                document = read_image(parser, Image.open(item["path"]).convert("RGB"))
                scored = scorecard.score_frame(item["frame"], document)
                missed = [name for name in ("board", "queue", "hold", "active", "ghost")
                          if not scored[name]["exact"]
                          and name not in item["frame"].get("unscored_fields", ())]
                self.assertEqual(missed, [])


def paper_with(previews, side=20, size=(700, 600)):
    """A light picture with previews at `(piece, x, y, colour)`, left and top in pixels."""
    picture = np.full((size[1], size[0], 3), 240, np.float32)
    for piece, x, y, colour in previews:
        cells = PREVIEWS[piece]
        for column, row in cells:
            picture[y + (1 - row) * side:y + (2 - row) * side,
                    x + column * side:x + (column + 1) * side] = colour
    return picture


class PreviewTests(unittest.TestCase):
    FRAME = (100, 560, 26, 26)
    RED, BLUE, GREEN, GREY = (220, 40, 40), (40, 80, 220), (30, 170, 60), (90, 90, 90)

    def read(self, *previews, **options):
        return clean_open._previews(paper_with(previews, **options), self.FRAME, [])[:2]

    def test_a_queue_on_several_lines_is_read_line_by_line(self):
        self.assertEqual(self.read(
            ("T", 400, 100, self.RED), ("S", 500, 100, self.GREEN), ("L", 600, 100, self.BLUE),
            ("O", 410, 180, self.GREEN)), (["T", "S", "L", "O"], None))

    def test_a_queue_in_one_line_is_read_across_and_two_beside_each_other_are_not_one(self):
        self.assertEqual(self.read(
            ("T", 400, 100, self.RED), ("S", 500, 100, self.GREEN), ("L", 600, 100, self.BLUE)),
            (["T", "S", "L"], None))
        self.assertEqual(len(self.read(
            ("T", 400, 100, self.RED), ("S", 500, 100, self.GREEN))[0]), 1)

    def test_a_shape_far_below_is_no_preview_unless_the_next_stands_as_far_on(self):
        step = int(5.7 * 26)
        self.assertEqual(self.read(
            ("T", 400, 60, self.RED), ("S", 400, 60 + step, self.GREEN))[0], ["T"])
        self.assertEqual(self.read(
            ("T", 400, 60, self.RED), ("S", 400, 60 + step, self.GREEN),
            ("L", 400, 60 + 2 * step, self.BLUE))[0], ["T", "S", "L"])

    def test_a_preview_above_the_field_is_seen_when_asked_for(self):
        picture = paper_with((("T", 200, 60, self.RED),), size=(700, 1000)).astype(np.uint8)
        frame = (100, 640, 26, 26)
        self.assertTrue(clean_open._shown_above(picture, frame, "T"))
        self.assertFalse(clean_open._shown_above(picture, frame, "S"))

    def test_a_preview_far_from_the_field_is_found(self):
        self.assertEqual(self.read(("L", 1100, 100, self.BLUE), size=(1300, 600))[0], ["L"])


class FrameChoiceTests(unittest.TestCase):
    def test_a_frame_of_another_reader_is_one_more_candidate(self):
        image, _ = drawn_game((250, 250, 248), (226, 226, 224), (110, 110, 112), (40, 40, 44),
                              (205, 205, 210), (240, 238, 230))
        true = (LEFT, TOP + 20 * CELL, CELL, CELL)
        with mock.patch.object(clean_open._Frames, "ranked", lambda self: []):
            self.assertIsNone(clean_open.read_open(np.asarray(image)))
            read = clean_open.read_open(np.asarray(image), true)
        self.assertLess(clean_open._corners_apart(read["frame"], true), 0.4)
        self.assertEqual(sorted(read["locked"]), sorted(STACK))

    def test_nearly_equal_frames_count_once(self):
        near = [(30.0, (100, 560, 26, 26)), (29.0, (101, 560, 26, 26)), (28.0, (126, 560, 26, 26))]
        self.assertEqual([rank for rank, _ in clean_open._leaders(near)], [30.0, 28.0])

    def test_a_bare_border_gives_a_frame(self):
        """A field with no inner lines at all, only four sides."""
        image = Image.new("RGB", (640, 600), (20, 20, 24))
        draw = ImageDraw.Draw(image)
        draw.rectangle((LEFT - 2, TOP - 2, LEFT + 10 * CELL + 1, TOP + 20 * CELL + 1),
                       outline=(200, 200, 200), width=2)
        for x, y in STACK + PIECE:
            draw.rectangle((LEFT + x * CELL, TOP + (19 - y) * CELL, LEFT + (x + 1) * CELL - 1,
                            TOP + (20 - y) * CELL - 1), fill=(60, 120, 230))
        read = clean_open.read_open(np.asarray(image))
        self.assertLess(clean_open._corners_apart(
            read["frame"], (LEFT, TOP + 20 * CELL, CELL, CELL)), 0.4)
        self.assertEqual(sorted(read["locked"]), sorted(STACK))
        self.assertEqual(sorted(read["active"]), sorted(PIECE))


class FrameWeightTests(unittest.TestCase):
    def test_every_weight_belongs_to_a_measured_property(self):
        image, _ = drawn_game((250, 250, 248), (226, 226, 224), (110, 110, 112), (40, 40, 44),
                              (205, 205, 210), (240, 238, 230))
        frames = clean_open._Frames(np.asarray(image).astype(np.float32))
        frame = (LEFT, TOP + 20 * CELL, CELL, CELL)
        measured = {**frames.edges(frame), **frames.cells(frame)}
        self.assertEqual(set(measured), set(clean_open.FRAME_WEIGHTS))
        self.assertLessEqual(set(clean_open.EDGE_WEIGHTS), set(frames.edges(frame)))
        # The true frame ranks above one that is a cell aside or a cell too high.
        self.assertGreater(frames.rank(frame), frames.rank((LEFT + CELL, *frame[1:])))
        self.assertGreater(frames.rank(frame), frames.rank((LEFT, frame[1] - CELL, CELL, CELL)))


class FixtureTests(unittest.TestCase):
    def test_the_split_follows_the_game_and_no_game_is_on_both_sides(self):
        frames = json.loads(FIXTURE.read_text(encoding="utf-8"))["frames"]
        self.assertEqual(Counter(frame["split"] for frame in frames), {"development": 43, "held": 27})
        sides = {}
        for frame in frames:
            sides.setdefault(frame["source_repository"], set()).add(frame["split"])
        self.assertEqual({len(split) for split in sides.values()}, {1})


class LabelCorrectionTests(unittest.TestCase):
    FRAME = {"sample_id": "x", "board_rows_bottom_first": ["###.######", "##.......#"] + ["." * 10] * 18,
             "active": {"piece": "O", "cells": [[0, 10], [1, 10], [0, 11], [1, 11]]},
             "ghost": {"piece": None, "cells": []}, "garbage_cells": [[0, 1]]}

    def test_a_mark_is_moved_out_of_the_locked_cells(self):
        change = {"f/x": {"piece": "O", "cells": [[0, 1], [1, 1]]}}
        fixed = audit_ghost_labels.corrected("f", self.FRAME, change)
        self.assertEqual(fixed["board_rows_bottom_first"][1], ".........#")
        self.assertEqual(fixed["ghost"], change["f/x"])
        self.assertEqual(fixed["garbage_cells"], [])
        self.assertEqual(self.FRAME["board_rows_bottom_first"][1], "##.......#")
        self.assertIs(audit_ghost_labels.corrected("g", self.FRAME, change), self.FRAME)

    def test_a_stack_of_the_same_shape_in_the_same_paint_is_no_mark(self):
        frame = dict(self.FRAME, board_rows_bottom_first=["##..######", "##........", "##........"]
                     + ["." * 10] * 17)
        lattice = dict(origin=(0, 200), u=(10, 0), v=(0, -10))
        picture = np.zeros((200, 100, 3))
        for row, line in enumerate(frame["board_rows_bottom_first"]):
            for column, kind in enumerate(line):
                if kind == "#":
                    picture[190 - 10 * row:200 - 10 * row, 10 * column:10 * column + 10] = 90
        (mark, rest), = [item for item in audit_ghost_labels.landings(frame)]
        _, spread, apart = audit_ghost_labels.painted_apart(picture, lattice, mark, rest)
        self.assertLess(spread, 1)
        self.assertLess(apart, 1)
        for column, row in mark:
            picture[190 - 10 * row:200 - 10 * row, 10 * column:10 * column + 10] = 30
        _, spread, apart = audit_ghost_labels.painted_apart(picture, lattice, mark, rest)
        self.assertLess(spread, 1)
        self.assertGreater(apart, audit_ghost_labels.UNLIKE)

    def test_every_correction_names_a_landing_place_and_the_fixtures_stay_as_labelled(self):
        corrections = audit_ghost_labels.load_corrections()
        self.assertEqual(len(corrections), 35)
        for key, change in corrections.items():
            fixture, sample = key.split("/")
            document = json.loads((audit_ghost_labels.DATA / f"{fixture}-expected.json").read_text("utf-8"))
            frame, = [item for item in document["frames"] if item["sample_id"] == sample]
            self.assertIsNone(frame["ghost"].get("piece"), key)
            places = audit_ghost_labels.landings(frame) + audit_ghost_labels.landing_on_empty(frame)
            self.assertIn({tuple(cell) for cell in change["cells"]}, [mark for mark, _ in places], key)

    def test_a_snapshot_can_score_the_labels_as_written(self):
        name = "corpus/frame-00151-4e41f6a034d7"
        fixture, sample = name.split("/")
        ghosts = []
        for as_labelled in (False, True):
            frame, = [item for item in metamorphic_real.load_frames((fixture,), as_labelled)
                      if item["frame"]["sample_id"] == sample]
            ghosts.append(frame["frame"]["ghost"]["piece"])
        self.assertEqual(ghosts, ["Z", None])
        self.assertIn("open-games-r1", read_snapshot.GAME_FIXTURES)

    def test_every_draw_of_games_is_new_and_legal(self):
        seen = set()
        for name, splits in (("r1", None), ("r2", {"held": 28}), ("r3", {"held": 96, "development": 84})):
            fixture = json.loads(FIXTURE.with_name(f"open-games-{name}-expected.json").read_text("utf-8"))
            games = {frame["client_family"].lower() for frame in fixture["frames"]}
            self.assertFalse(seen & games)
            seen |= games
            if splits is None:
                continue
            self.assertEqual(Counter(frame["split"] for frame in fixture["frames"]), splits)
            self.assertEqual(len(games), len(fixture["frames"]))
            for frame in fixture["frames"]:
                path = ROOT / fixture["image_root"] / frame["image"]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), frame["image_sha256"])
                locked = {(c, r) for r, row in enumerate(frame["board_rows_bottom_first"])
                          for c, kind in enumerate(row) if kind != "."}
                self.assertFalse(locked & {tuple(cell) for cell in frame["active"]["cells"]
                                           + frame["ghost"]["cells"]}, frame["sample_id"])
            self.assertEqual(len(read_snapshot.population("held", ["identity"], f"open-games-{name}")),
                             splits["held"])

    def test_the_third_draw_is_split_by_the_name_of_the_game(self):
        fixture = json.loads(FIXTURE.with_name("open-games-r3-expected.json").read_text("utf-8"))
        for frame in fixture["frames"]:
            odd = hashlib.sha256(("exp257:" + frame["client_family"]).encode()).digest()[0] % 2
            self.assertEqual(frame["split"], "held" if odd else "development")


if __name__ == "__main__":
    unittest.main()
