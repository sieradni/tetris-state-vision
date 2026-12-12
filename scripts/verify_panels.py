"""Prove the queue and the hold round trip: a constructed scene, generated, read, drawn.

The scene is built here, not sampled blindly: its queue and its hold are named in this
file, so the ground truth is the construction rather than a file the reader could have
been fitted to. For each of the three appearance families the run then does five things:

1. renders the constructed scene and writes `image.png` and `scene.json` beside it;
2. reads that image through the release path (`ImageParser` -> `decode_partial` ->
   `decode_components`), with the panel reader the checkpoint declares;
3. compares every queue slot and the hold with the construction, slot by slot;
4. draws the document, so the figure shows the same pieces in the same order;
5. writes one report with every row and exits `0` only when every slot agrees.

    python scripts/verify_panels.py --output runs/panel-proof-r2 \\
        --report runs/panel-proof-r2.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tetris_vision.draw import draw                             # noqa: E402
from tetris_vision.example import resolve_checkpoint             # noqa: E402
from tetris_vision.layout import Layout                          # noqa: E402
from tetris_vision.render import Scene, diverse_families, render  # noqa: E402
from tetris_vision.runtime import ImageParser                    # noqa: E402
from tetris_vision.tool import read_image                        # noqa: E402

# The constructed scene. Every position is named here and nowhere else.
QUEUE = ("T", "I", "Z", "O", "S", "J", "L", "T", "I", "S", "O", "Z", "L", "J", "T")
HOLD = "Z"
FAMILIES = ("clean", "no_grid", "independent_previews")
SEED = 20261202


def constructed():
    """The scene, its layout and the three appearance styles this proof renders."""
    rows = [[None]*10 for _ in range(20)]
    for column in range(10):                       # a settled floor, so the board is real
        rows[19][column] = "L" if column % 2 else "J"
    scene = Scene(tuple(tuple(row) for row in rows), queue=QUEUE, hold=HOLD)
    # The queue sits at the generator's declared offset from the board's right edge
    # (`sample_layout` draws it 24..50 pixels out), so the constructed frame is one the
    # read's own search box contains.
    # Fifteen slots at the generator's own pitch need a frame that holds the whole strip:
    # 40 px of header plus fifteen rows of `3*icon+4`, which is 460 at this icon size.
    layout = Layout((720, 520), 96, 416, 16, (286, 30), (8, 80), 8, "vertical")
    return scene, layout, diverse_families(SEED, scene, layout)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="example")
    parser.add_argument("--output", type=Path, required=True, help="a new directory for the run")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"--output must be new; an existing run is preserved: {args.output}")
    started = time.perf_counter()
    args.output.mkdir(parents=True)
    scene, layout, styles = constructed()
    instance = ImageParser.from_checkpoint(resolve_checkpoint(args.checkpoint))
    rows = []
    for family in FAMILIES:
        rendered = render(scene, styles[family], layout)
        folder = args.output / family
        folder.mkdir()
        rendered.image.save(folder / "image.png")
        (folder / "scene.json").write_text(json.dumps(
            {"queue": list(QUEUE), "hold": HOLD, "family": family,
             "layout": {"flow": layout.queue_flow, "icon": layout.icon_size}}, indent=2)+"\n",
            encoding="utf-8")
        document = read_image(instance, rendered.image)
        state = document["state"]
        items = state["queue"]["items"]
        # Exactly one row per constructed queue slot and nothing else. A read that returns a
        # different number of slots is recorded in `strip`, never padded into this list, and no
        # row states a match it did not test.
        slots = [{"index": index, "expected": piece, "status": item["status"],
                  "decoded": item["piece"],
                  "match": (item["status"], item["piece"]) == ("observed", piece)}
                 for index, (piece, item) in enumerate(zip(QUEUE, items))]
        hold = state["hold"]
        hold_slots = [{"slot": "hold", "expected": HOLD, "status": hold["status"],
                       "decoded": hold["piece"],
                       "match": (hold["status"], hold["piece"]) == ("observed", HOLD)}]
        queue_right = len(items) == len(QUEUE) and all(slot["match"] for slot in slots)
        hold_right = hold_slots[0]["match"]
        picture = args.output / f"{family}.png"
        draw(document, path=picture)
        rows.append({"family": family, "image": f"{family}/image.png",
                     "picture": picture.relative_to(args.output).as_posix(),
                     "expected": {"queue": list(QUEUE), "hold": HOLD},
                     "decoded": {"queue_slots": [(item["status"], item["piece"]) for item in items],
                                 "queue_visibility": state["queue"]["visibility"],
                                 "queue_end": state["queue"]["end_observed"],
                                 "hold_status": hold["status"], "hold": hold["piece"]},
                     "slots": slots, "hold_slots": hold_slots,
                     # Not a slot: the strip's own extent, from the same document. Every number
                     # here is measured by this read and every claim is named.
                     "strip": {"kind": "non-slot",
                               "slots_expected": len(QUEUE), "slots_returned": len(items),
                               "extra_slots_named": max(0, len(items)-len(QUEUE)),
                               "end_observed": state["queue"]["end_observed"],
                               "visibility": state["queue"]["visibility"],
                               "match": len(items) == len(QUEUE) and state["queue"]["end_observed"]},
                     "hold_match": hold_right, "queue_match": queue_right,
                     "component_read": instance.component_read,
                     "decision": document["decision"]})
    queue_exact = sum(row["queue_match"] for row in rows)
    hold_exact = sum(row["hold_match"] for row in rows)
    recorded = sorted({len(row["slots"]) for row in rows})
    report = {"check": "queue-hold-round-trip", "checkpoint": str(args.checkpoint),
              "scene": "constructed", "seed": SEED, "families": list(FAMILIES),
              "queue_capacity": len(QUEUE),
              "component_read": instance.component_read,
              "rows": len(rows), "slots_per_row": recorded,
              "queue_slot_exact": f"{queue_exact}/{len(rows)}",
              "hold_slot_exact": f"{hold_exact}/{len(rows)}",
              "status": "passed" if queue_exact == hold_exact == len(rows) else "failed",
              "rule": "every constructed queue slot must decode to that exact piece in that "
                      "exact position, the queue must end after the last one, and the hold must "
                      "decode to the constructed piece; a refusal where the construction shows a "
                      "piece is a failure, never a near miss. `slots` carries exactly one row per "
                      "constructed queue slot and `hold_slots` one per hold; the strip's own "
                      "extent is recorded in `strip`, which is labelled non-slot and carries only "
                      "quantities this read measured",
              "seconds": round(time.perf_counter()-started, 3), "details": rows}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in
                      ("check", "component_read", "rows", "queue_slot_exact",
                       "hold_slot_exact", "status")}))
    for row in rows:
        print(f"{row['family']}: decoded {row['decoded']['queue_slots']} "
              f"hold {row['decoded']['hold_status']} {row['decoded']['hold']} | "
              f"queue {row['queue_match']} hold {row['hold_match']}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
