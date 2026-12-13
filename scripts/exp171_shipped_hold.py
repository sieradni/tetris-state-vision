"""EXP-171: does the silhouette hold read survive the box the shipped path actually finds?

EXP-170 measured the read at the **granted** panel box: `240` of `240` boards a held-out client, `+0.447222` pooled
over the grey-level read. The shipped path does not have that box. `runtime.ImageParser.panels` calls
`panelread.read_panels` at the frame the board's own predicted lattice implies, and `read_panels` finds the hold with
`align_hold`, a learned crop search. No evidence exists that the declared read survives that frame.

This card measures it there. One `read_image` a board on EXP-154's own block (`40` boards a held-out client at
`700000 + client_index*1000 + index`, the block whose `0.455638` the release page quotes), then one `align_hold` search
on the same prepared pixels, then the declared read on the box `align_hold` returns - the renderer's slot margins
removed as `(x0+4, y0+2, x1-4, y1-2)` of that box, which is the same `(x0+6, y0+32, x1-6, y1-6)` slot the renderer cuts,
and EXP-169's `4`-by-`2` cell templates with the declared `0.10` ink floor for the empty slot. Nothing is fitted, no
panel is detected, no model is trained and no label is created.

Two numbers are read at once, on the same board and the same pixels: the shipped document's own hold term, and this
read. The document's occupancy is scored too, as a gate: it must reproduce the release page's `0.455638` on its own
`120` boards, which proves the shipped path was not touched.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
from tetris_vision.panelread import align_hold  # noqa: E402
from tetris_vision.preprocess import prepare_image  # noqa: E402
from tetris_vision.tool import read_image  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER, truth_grid  # noqa: E402
from exp154_release_read import grid, pooled, score  # noqa: E402
from exp169_shape_pilot import mask_of, patterns, read  # noqa: E402

BOARDS = 40
SEED_BASE = 700000
CLASSES = tuple(sorted(PIECES))+("empty",)
INK_FLOOR = 0.10           # EXP-170's declared floor, unchanged
IDENTITY_BAR = 0.90        # EXP-164's bar, unchanged
EMPTY_BAR = 0.90
POOLED_EMPTY_BAR = 0.95
GAIN_BAR = 0.20            # 120 boards resolve 0.077 per board; the bar sits above it
SHIPPED_F1 = 0.4556379977009091
ARTIFACT = ROOT/"src"/"tetris_vision"/"example-checkpoint"
HELD_OUT = tuple(client for client in REAL_MATCH_CLIENTS_V4 if client.held_out)
BAR = {
    "frame": "the shipped path's own box: `align_hold`'s search on the predicted lattice (not a granted panel box)",
    "boards_per_client": BOARDS,
    "seed_rule": "700000 + client_index*1000 + index for the three held-out clients (EXP-154's block)",
    "artifact": "src/tetris_vision/example-checkpoint",
    "slot_rule": "`align_hold`'s box with the renderer's declared `4`-px side and `2`-px top/bottom margins removed",
    "read": "EXP-169's seven `4`-by-`2` cell templates and EXP-170's `0.10` ink floor; it fits nothing",
    "claims": {
        "the_hold_is_named_at_the_shipped_frame": {"bar": IDENTITY_BAR, "unit": "per-board eight-class exact vs the world"},
        "the_empty_hold_is_named": {"bar": EMPTY_BAR, "pooled_bar": POOLED_EMPTY_BAR, "unit": "recall on empty boards"},
        "the_read_is_not_worse_than_the_shipped_hold": {"bar": 0.0, "unit": "paired per-board difference"},
        "the_read_gain_is_real_on_the_block": {"bar": GAIN_BAR, "unit": "pooled paired per-board difference"},
    },
    "gates": {
        "the_document_reproduces_the_release_figure": SHIPPED_F1,
        "the_shipped_source_is_untouched": "`git status --porcelain -- src` is empty at the run",
    },
    "resolvable": {"unit": "board", "boards": 3*BOARDS, "mde": 0.077,
                   "note": ("`tools/power_check.py --sd 0.3 --bar 0.020` plans `1,768` cases, so `120` boards do not"
                            " resolve the `0.020` floor and it is not claimed; `--sd 0.3 --bar 0.200` plans `20`, so the"
                            " `+0.20` bar is resolvable here")},
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    source = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip()),
            "src_dirty": bool(source.stdout.strip())}


def shipped_hold(document):
    hold = document["state"]["hold"]
    return hold["piece"] if hold["status"] == "observed" and hold["piece"] in PIECES else hold["status"]


def crop_l(pixels, box):
    """The prepared pixels inside a box, as an `L` image the declared read can crop."""
    columns, rows = pixels.shape[-1], pixels.shape[-2]
    left, top, right, bottom = (int(round(value)) for value in box)
    left, top = max(0, left), max(0, top)
    right, bottom = min(columns, max(right, left+1)), min(rows, max(bottom, top+1))
    patch = pixels[:, top:bottom, left:right].mean(0).clamp(0., 1.).numpy()
    return Image.fromarray((patch*255.).astype(np.uint8), mode="L")


def silhouette_at(parser, prepared, shapes):
    """The declared read on the box the shipped path's own search returns, or `None` when it returns none."""
    found = align_hold(parser.panel.model, prepared)
    if found is None:
        return None, None
    left, top, right, bottom = found["box"]
    crop = crop_l(prepared.pixels, (left+4, top+2, right-4, bottom-2))
    guess, _ = read(crop, (0, 0, crop.size[0], crop.size[1]), shapes)
    return (guess if float((mask_of(crop) > 0.5).mean()) >= INK_FLOOR else "empty"), float(found["probability"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT/"docs"/"exp171-shipped-hold.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    shapes = patterns()
    read_parser = ImageParser.from_checkpoint(ARTIFACT)
    if read_parser.panel is None:
        raise SystemExit("the packaged artifact carries no panel reader")
    records = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = SEED_BASE+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            document = read_image(read_parser, drawn.image, threads=1)
            rows = grid(document)
            prepared = prepare_image(drawn.image, max_side=read_parser.max_side)
            guess, probability = silhouette_at(read_parser, prepared, shapes)
            records.append({"client": client.name, "seed": seed,
                            "settled": np.array([[cell is not None for cell in row] for row in rows]),
                            "predicted": np.array([[bool(cell) for cell in row] for row in rows]),
                            "truth": truth_grid(drawn.state),
                            "shipped": shipped_hold(document),
                            "shipped_status": document["state"]["hold"]["status"],
                            "silhouette": "unknown" if guess is None else guess,
                            "box_probability": probability,
                            "world": "empty" if world.hold is None else world.hold})
        print(f"  {client.name}: {arguments.boards} boards", flush=True)

    gates = {}
    gates["population_is_the_declared_block"] = bool(len(records) == 3*arguments.boards
                                                     and len({record["seed"] for record in records}) == len(records))
    gates["every_board_was_parsed"] = bool(all(np.asarray(record["settled"]).any() for record in records))
    gates["the_shipped_source_is_untouched"] = not git_state()["src_dirty"]
    figure = pooled([{"truth": record["truth"], "settled": record["settled"],
                      "predicted": record["predicted"]} for record in records])
    gates["the_document_reproduces_the_release_figure"] = bool(abs(figure-SHIPPED_F1) <= 1e-6 if arguments.boards == BOARDS
                                                               else True)
    gates["the_read_fits_nothing"] = bool(set(shapes) == set(PIECES) and INK_FLOOR == 0.10)

    def by_client(name, key):
        return [record for record in records if record["client"] == name]

    silhouette, shipped, paired = {}, {}, {}
    for client in HELD_OUT:
        rows = by_client(client.name, None)
        hits = sum(1 for record in rows if record["silhouette"] == record["world"])
        shipped_hits = sum(1 for record in rows if record["shipped"] == record["world"])
        empty_rows = [record for record in rows if record["world"] == "empty"]
        empty_hits = sum(1 for record in empty_rows if record["silhouette"] == "empty")
        silhouette[client.name] = {"boards": len(rows), "exact": hits, "exact_accuracy": hits/len(rows),
                                   "empty_boards": len(empty_rows),
                                   "empty_recall": (empty_hits/len(empty_rows) if empty_rows else None),
                                   "unknown_boards": sum(1 for record in rows if record["silhouette"] == "unknown")}
        shipped[client.name] = {"boards": len(rows), "exact": shipped_hits, "exact_accuracy": shipped_hits/len(rows),
                                "settled": sum(1 for record in rows if record["shipped_status"] not in
                                               ("unknown", "untyped", "absent", "cropped"))}
        paired[client.name] = {"silhouette": hits/len(rows), "shipped": shipped_hits/len(rows),
                               "difference": (hits-shipped_hits)/len(rows), "boards": len(rows)}
    pooled_difference = float(np.mean([row["difference"] for row in paired.values()]))
    empty_total = sum(entry["empty_boards"] for entry in silhouette.values())
    empty_called = sum(1 for record in records if record["world"] == "empty" and record["silhouette"] == "empty")
    pooled_empty = (empty_called/empty_total) if empty_total else None

    claims = {
        "the_hold_is_named_at_the_shipped_frame": {
            "claim": "every held-out client's eight-class exact accuracy against the world is at least `0.90`",
            "verdict": "met" if all(entry["exact_accuracy"] >= IDENTITY_BAR for entry in silhouette.values()) else "refused",
            "per_client": {name: {"value": entry["exact_accuracy"], "bar": IDENTITY_BAR, "exact": entry["exact"],
                                  "boards": entry["boards"]} for name, entry in silhouette.items()}},
        "the_empty_hold_is_named": {
            "claim": ("every held-out client's recall on the boards whose world hold is empty is at least `0.90` and"
                      " the pooled recall is at least `0.95`"),
            "verdict": "met" if (pooled_empty is not None and pooled_empty >= POOLED_EMPTY_BAR and all(
                entry["empty_recall"] is not None and entry["empty_recall"] >= EMPTY_BAR
                for entry in silhouette.values())) else "refused",
            "per_client": {name: {"value": entry["empty_recall"], "bar": EMPTY_BAR, "boards": entry["empty_boards"]}
                           for name, entry in silhouette.items()},
            "pooled": {"value": pooled_empty, "bar": POOLED_EMPTY_BAR, "boards": empty_total}},
        "the_read_is_not_worse_than_the_shipped_hold": {
            "claim": "the paired per-board difference against the shipped document's own hold term is at least `0.0`",
            "verdict": "met" if all(row["difference"] >= 0.0 for row in paired.values()) else "refused",
            "per_client": {name: {"value": row["difference"], "bar": 0.0, "boards": row["boards"]}
                           for name, row in paired.items()}},
        "the_read_gain_is_real_on_the_block": {
            "claim": "the pooled paired per-board difference against the shipped hold term is at least `+0.20`",
            "verdict": "met" if pooled_difference >= GAIN_BAR else "refused",
            "pooled": pooled_difference, "bar": GAIN_BAR, "boards": len(records)},
    }
    gate_failed = not all(gates.values())
    if gate_failed:
        determination = {"kind": "void", "detail": "an admission gate failed",
                         "failed": [name for name, held in gates.items() if not held]}
    elif all(entry["verdict"] == "met" for entry in claims.values()):
        determination = {"kind": "shipped-frame-reads",
                         "detail": "the declared read names the hold at the box the shipped path finds"}
    elif any(entry["verdict"] == "met" for entry in claims.values()):
        determination = {"kind": "shipped-frame-partial", "detail": "some claims met; at least one refused"}
    else:
        determination = {"kind": "shipped-frame-fails", "detail": "no claim met at the shipped frame"}

    report = {"experiment": "EXP-171", "git": git_state(),
              "question": ("does the declared silhouette hold read name the held piece at the box the shipped path's"
                           " own `align_hold` search returns, on the predicted lattice?"),
              "bar": BAR, "block": {"boards_per_client": arguments.boards, "seed_base": SEED_BASE},
              "document": {"pooled_f1_refusals_as_failures": figure, "release_figure": SHIPPED_F1},
              "silhouette": {"clients": silhouette}, "shipped": {"clients": shipped},
              "paired": {"per_client": paired, "pooled_difference": pooled_difference},
              "gates": gates, "void": gate_failed, "deployable": False,
              "claims": claims, "determination": determination,
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "determination": determination["kind"],
                      "f1": round(figure, 6),
                      "silhouette": {name: round(entry["exact_accuracy"], 6) for name, entry in silhouette.items()},
                      "shipped": {name: round(entry["exact_accuracy"], 6) for name, entry in shipped.items()},
                      "pooled_difference": round(pooled_difference, 6), "seconds": report["seconds"]}, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
