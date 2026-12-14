"""EXP-184's cheapest instrument: what extent does the accepted `hold` box have on `realmatch_fourwide`, and how far is
it from the declared hold slot?

It answers one question with no fit and no threshold: the EXP-183 head puts its strongest `hold` box on `fourwide`'s slot
(median `dx` `0.11`, `dy` `0.66` cells) but reaches IoU `0.16`-`0.31`, so the miss is the box's extent. This prints the
declared slot and the best accepted `hold` box in pixels and in cells, so the scale axes of the next arm are measured
rather than guessed.

Writes nothing: it prints its table and exits.
"""
from __future__ import annotations

import sys
from pathlib import Path

import statistics as stats
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
import exp179_slot_detector as base  # noqa: E402
import exp181_role_slots as role  # noqa: E402
import exp182_accept_calibration as cal  # noqa: E402
import exp183_side_channel as side  # noqa: E402
from exp169_shape_pilot import patterns  # noqa: E402
from exp175_panel_box import union_iou  # noqa: E402

BOARDS = 8
THRESHOLD = 0.20


def main():
    read_parser = ImageParser.from_checkpoint(base.ARTIFACT)
    shapes = patterns()
    torch.set_num_threads(4)
    detector = side.SideDetector()
    detector.load_state_dict(torch.load(ROOT / "checkpoints" / "exp183-side-fit.pt", weights_only=False)["state"])
    detector.eval()
    print("client board  slot_px            box_px              slot_cells  box_cells   ratio_w ratio_h  iou")
    ratios = []
    for name in ("realmatch_fourwide", "realmatch_fourtris"):
        client = next(entry for entry in REAL_MATCH_CLIENTS_V4 if entry.name == name)
        index = base.client_index(client)
        for slot in range(BOARDS):
            seed = base.EVAL_SEED_BASE+index*base.STRIDE_SEED+slot
            world, prepared, board, cell, hold, queue = base.board_sample(client, index, seed, slot, read_parser)
            if board is None or hold is None:
                continue
            stored = side.read_board(detector, prepared.pixels, board, cell, hold, queue, shapes)
            boxes = cal.boxes_at({"accepted": stored["accepted"]}, THRESHOLD)[role.HOLD]
            if not boxes:
                print(f"{name[9:]:18s} {slot:2d}  no accepted hold box")
                continue
            box = boxes[0]["box"]
            slot_w, slot_h = hold[2]-hold[0], hold[3]-hold[1]
            box_w, box_h = box[2]-box[0], box[3]-box[1]
            ratio_w, ratio_h = slot_w/box_w if box_w else float("nan"), slot_h/box_h if box_h else float("nan")
            iou = float(union_iou(box, hold))
            ratios.append((ratio_w, ratio_h))
            print(f"{name[9:]:18s} {slot:2d}  {hold[0]:6.1f},{hold[1]:6.1f},{hold[2]:6.1f},{hold[3]:6.1f}"
                  f"  {box[0]:6.1f},{box[1]:6.1f},{box[2]:6.1f},{box[3]:6.1f}"
                  f"  {slot_w/cell:5.2f}x{slot_h/cell:4.2f}  {box_w/cell:5.2f}x{box_h/cell:4.2f}"
                  f"  {ratio_w:7.2f} {ratio_h:7.2f}  {iou:4.2f}")
    print(f"median slot/box width ratio {stats.median([r[0] for r in ratios]):.3f},"
          f" height ratio {stats.median([r[1] for r in ratios]):.3f} over {len(ratios)} boards")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
