"""EXP-170 pilot: does the held piece read by its own silhouette, and does an empty hold read as empty?

EXP-164 read the hold panel from pooled grey levels: `fourtris` `240` of `240`, `blueprint` `158` of `240`
(`0.658333`), `fourwide` `0` of `240`, the palette limit EXP-136 measured. EXP-169 then read the queue slots from the
icon's own **silhouette** and named `2,880` of `2,880` held-out slots, so the mechanism is the same panel, the same
`_mini_icon` at the same `max(6, min(14, _icon(cell)))` size and the same `4*icon` by `2*icon` crop, with one slot.

This pilot is the cheap decisive measurement before any card. It asks two things and quotes no block figure:

- does the queue's declared cell template name the held piece on every client, `fourwide` and `blueprint` included;
- does the renderer's *empty* slot separate from a piece under the same read, with a rule declared before the run
  rather than tuned after it.

The empty rule is stated here and is not a threshold chosen from results. A preview is drawn as four minos - each a
solid block about its `icon`-by-`icon` cell - while the renderer's empty slot carries five thin glyph strokes. So the
hold is a piece when the background-removed ink covers at least `0.10` of the crop, and empty otherwise: four minos at
their declared size cover about an eighth to a third of the `4`-by-`2` slot and five strokes cover about a twentieth.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp164_panel_icon import slot_box  # noqa: E402
from exp169_shape_pilot import mask_of, patterns, read  # noqa: E402

BOARDS = 12
SEED = 982000
STRIDE = 1000
INK_FLOOR = 0.10          # four minos cover about a fifth of the slot; five glyph strokes far less


def ink_share(image, box):
    """The share of the crop that its own background-removed ink covers."""
    crop = image.crop(tuple(int(round(value)) for value in box)).convert("L")
    return float((mask_of(crop) > 0.5).mean())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--report", type=Path, default=ROOT/"docs"/"exp170-hold-pilot.json")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    shapes = patterns()
    rows = {}
    for client in REAL_MATCH_CLIENTS_V4:
        index = REAL_MATCH_CLIENTS_V4.index(client)
        named, empty_named, empty_total, pieces_named, pieces_total, margins = 0, 0, 0, 0, 0, []
        for board in range(arguments.boards):
            seed = arguments.seed+index*STRIDE+board
            world = simulate(seed, ARCHETYPE_ORDER[(index+board) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            box = slot_box(drawn, client)
            if box is None:
                raise SystemExit(f"{client.name}: the declared hold slot could not be read")
            guess, score = read(drawn.image, box, shapes)
            share = ink_share(drawn.image, box)
            said = guess if share >= INK_FLOOR else "empty"
            want = world.hold if world.hold is not None else "empty"
            margins.append(float(share))
            if want == "empty":
                empty_total += 1
                empty_named += int(said == "empty")
            else:
                pieces_total += 1
                pieces_named += int(said == want)
            named += int(said == want)
        row = {"held_out": client.held_out, "boards": arguments.boards, "ink_floor": INK_FLOOR,
               "exact_accuracy": named/arguments.boards,
               "empty_boards": empty_total, "empty_recall": (empty_named/empty_total if empty_total else None),
               "piece_boards": pieces_total, "piece_accuracy": (pieces_named/pieces_total if pieces_total else None),
               "ink_share_min": float(np.min(margins)), "ink_share_max": float(np.max(margins))}
        rows[client.name] = row
        print(client.name, json.dumps({key: (round(value, 4) if isinstance(value, float) else value)
                                       for key, value in row.items()}), flush=True)

    held = {name: row for name, row in rows.items() if row["held_out"]}
    summary = {"experiment": "EXP-170-pilot", "seed": arguments.seed, "boards": arguments.boards,
               "empty_rule": "a slot whose background-removed ink covers under 0.10 of the crop is empty",
               "clients": rows,
               "accuracy": float(np.mean([row["exact_accuracy"] for row in rows.values()])),
               "held_out_accuracy": float(np.mean([row["exact_accuracy"] for row in held.values()])),
               "weakest_client": min(rows, key=lambda name: rows[name]["exact_accuracy"]),
               "seconds": round(time.perf_counter()-started, 3)}
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(summary, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: summary[key] for key in ("accuracy", "held_out_accuracy", "weakest_client", "seconds")},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
