"""Corpus v4 render contracts: labels, occlusion, perspective, determinism and layout safety."""

import hashlib
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tetris_vision.clients_v4 import ALL_CLIENTS_V4, CLIENTS_BY_NAME_V4, ink_aliases_v4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4


def render(name, seed, archetype="flat"):
    client = CLIENTS_BY_NAME_V4[name]
    world = simulate(seed, archetype, queue_length=client.queue_count)
    return client, world, render_case_v4(world, client, seed)


def _intersects(first, second):
    return not (first[2] <= second[0] or second[2] <= first[0] or
                first[3] <= second[1] or second[3] <= first[1])


class RenderContractTests(unittest.TestCase):
    def test_a_clean_client_is_accepted(self):
        client, world, rendered = render("web_clean_v4", 4000)
        self.assertEqual(rendered.state.decision, "accepted")
        self.assertEqual(max(rendered.image.size), client.capture)
        self.assertIsNotNone(rendered.state.board)
        self.assertEqual(rendered.state.active.status, "observed")
        self.assertEqual(rendered.state.ghost.status, "observed")
        self.assertIn(rendered.state.hold.status, ("observed", "empty"))
        self.assertTrue(all(item.status == "observed" for item in rendered.state.queue.items))
        self.assertEqual(rendered.meta["occupancy_unknown"], 0)
        self.assertEqual(rendered.meta["cells_occluded"], 0)

    def test_aliased_ink_is_never_label_known(self):
        for name in ("web_flat_v4", "handheld_dmg_v4", "custom_tile_v4"):
            client = CLIENTS_BY_NAME_V4[name]
            aliases = set(ink_aliases_v4(client))
            for seed in range(4000, 4030):
                _, _, rendered = render(name, seed)
                if applied_alias := (rendered.meta["type_unknown_alias"] > 0):
                    break
            self.assertTrue(applied_alias, name)
            self.assertEqual(rendered.state.decision, "needs_review")
            self.assertIsNotNone(rendered.state.board)
            for row in rendered.state.board.rows:
                for cell in row:
                    if cell.semantic is not None and cell.semantic != "G":
                        self.assertNotIn(cell.semantic, aliases)

    def test_handheld_pocket_is_the_small_cell_client(self):
        client, _, rendered = render("handheld_pocket_v4", 4006)
        self.assertEqual(max(rendered.image.size), 384)
        self.assertLess(rendered.meta["effective_cell"], 16)
        self.assertEqual(rendered.state.decision, "accepted")

    def test_mobile_has_a_real_touch_pad(self):
        client, _, rendered = render("mobile_dark_v4", 4014)
        self.assertEqual(rendered.image.size, (540, 960))
        self.assertEqual(rendered.state.decision, "accepted")
        self.assertEqual(len(rendered.meta["layout"]["touch"]), 6)
        board = rendered.meta["layout"]["board"]
        for _, rect in rendered.meta["layout"]["touch"]:
            self.assertGreaterEqual(rect[1], board[3])

    def test_stream_chrome_stays_outside_the_board(self):
        client, _, rendered = render("stream_dark_v4", 4017)
        self.assertEqual(max(rendered.image.size), 960)
        self.assertIsNotNone(rendered.state.board)
        self.assertEqual(rendered.meta["cells_occluded"], 0)
        self.assertEqual(rendered.meta["occupancy_unknown"], 0)
        self.assertEqual(rendered.state.decision, "accepted")
        self.assertEqual(rendered.meta["layout"]["overlays"], [])
        webcam = rendered.meta["layout"]["webcam"]
        board = rendered.meta["layout"]["board"]
        self.assertFalse(_intersects(webcam, board))
        for key in ("hold", "next", "stats", "chat", "webcam", "ad"):
            panel = rendered.meta["layout"][key]
            if panel is not None:
                self.assertFalse(_intersects(panel, board), key)

    def test_perspective_has_no_affine_board(self):
        client, _, rendered = render("console_green_v4", 4019)
        self.assertIsNone(rendered.state.board)
        self.assertEqual(rendered.meta["occupancy_unknown"], 200)
        self.assertEqual(rendered.state.decision, "needs_review")
        self.assertEqual(rendered.state.ghost.status, "unknown")

    def test_rotation_blur_and_noise_keep_the_lattice_valid(self):
        for name in ("web_glass_v4", "custom_tile_v4", "stream_neon_v4"):
            client, _, rendered = render(name, 4020)
            self.assertIsNotNone(rendered.state.board)
            lattice = rendered.state.board.lattice
            self.assertIsNotNone(lattice)
            self.assertLess(lattice.u[0] * lattice.v[1] - lattice.u[1] * lattice.v[0], 0)

    def test_pixels_and_labels_are_deterministic(self):
        first = render("web_clean_v4", 4100)[2]
        second = render("web_clean_v4", 4100)[2]
        self.assertEqual(first.image.tobytes(), second.image.tobytes())
        self.assertEqual(first.state.to_json(), second.state.to_json())
        other = render("web_clean_v4", 4101)[2]
        self.assertNotEqual(first.image.tobytes(), other.image.tobytes())

    def test_panels_do_not_cover_the_board(self):
        for client in ALL_CLIENTS_V4:
            _, _, rendered = render(client.name, 4200)
            layout = rendered.meta["layout"]
            board = layout["board"]
            self.assertEqual(max(rendered.image.size), client.capture)
            if rendered.meta["perspective"]:
                continue
            for key in ("hold", "next", "stats", "logo", "garbage", "ad", "webcam", "chat"):
                panel = layout[key]
                if panel is not None:
                    self.assertFalse(_intersects(panel, board), f"{client.name}:{key}")
            for rect in layout["players"]:
                self.assertFalse(_intersects(rect, board), client.name)
            self.assertEqual(rendered.meta["cells_occluded"], 0, client.name)
            self.assertEqual(rendered.meta["max_cell_cover"], 0.0, client.name)

    def test_text_survives_the_capture_resize(self):
        for client in ALL_CLIENTS_V4:
            _, _, rendered = render(client.name, 4400)
            scale = rendered.meta["text_scale"]
            sizes = [run["size"] * scale for run in rendered.meta["text_runs"]]
            self.assertTrue(sizes, client.name)
            self.assertGreaterEqual(min(sizes), 9.999, client.name)

    def test_accepted_states_are_complete(self):
        for name in ("web_clean_v4", "mobile_light_v4", "console_tv_v4", "battle_v4"):
            _, _, rendered = render(name, 4300)
            if rendered.state.decision != "accepted":
                continue
            self.assertIsNotNone(rendered.state.board)
            self.assertTrue(all(cell.occupied is not None
                                for row in rendered.state.board.rows for cell in row))
            self.assertTrue(all(item.status == "observed" for item in rendered.state.queue.items))
            self.assertIn(rendered.state.active.status, ("observed", "absent"))
            self.assertIn(rendered.state.ghost.status, ("observed", "absent"))
            self.assertIn(rendered.state.hold.status, ("observed", "empty", "absent"))


if __name__ == "__main__":
    unittest.main()
