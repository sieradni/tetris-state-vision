"""EXP-175: is the hold-panel box the binding term, and is its search domain the cause?

EXP-171 measured the silhouette hold read at the box the shipped `align_hold` search returns: `7`/`13`/`3` of `40`
boards a held-out client, against `240` of `240` at the renderer's granted box (EXP-170). So the box is the term. This
instrument asks *why* the learned search returns the wrong box, and whether a domain-free search over the same trained
slot classifier finds the slot.

Three facts per board, all in the prepared image's own pixels (the frame `align_hold` searches):

1. **The true hold slot**, from the renderer's own declared layout - `meta["layout"]["hold"]`, `_draw_hold`'s
   `30`-pixel header and `6`-pixel inset, and `_mini_icon`'s centred `4*icon` by `2*icon` piece. EXP-164 already
   writes this box (`exp164_panel_icon.slot_box`), so it is prior record and not a new rule.
2. **The box `align_hold` returns**, and its centre error against the truth, in prepared pixels and in cells.
3. **Whether the true box is inside the domain the search declares.** `align_hold` scans `HOLD_LIMITS` origins at
   `ORIGIN_STEP` for each of `ICON_SIZES`, in saved-image pixels, and refines by `REFINE_STEP`. The true box is
   converted into the search's own `(origin, size)` parameterisation and tested for reach. A box outside the scanned
   domain cannot be found by any ranking, so this separates a **domain** defect from a **scoring** defect.

Arm `scan` is the repaired search: the whole prepared frame is scanned with the **same trained slot classifier**,
no new fit, no anchor and no ranking constant new to the module. Its icon sizes are the renderer's own `_icon` rule
(`max(6, min(14, cell//2))`) over a short declared ratio ladder of the measured cell pitch, because the shipped
`ICON_SIZES` are absolute source pixels and v4 panels are sized from the cell. The best crop is refined at one pixel
and read by EXP-169's seven declared `4`-by-`2` silhouettes with EXP-170's `0.10` ink floor, exactly as EXP-171 did.

Nothing is fitted, nothing changes under `src/`, and no label is created: the truth is the renderer's own declared
layout, which the corpus already carries.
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
import torch  # noqa: E402

from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.panelread import (HOLD_LIMITS, ICON_SIZES, ORIGIN_STEP,  # noqa: E402
                                     REFINE_STEP, _Sampler, _slot_scores, align_hold,
                                     PanelConfig)
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.preprocess import prepare_image  # noqa: E402
from tetris_vision.render_v4 import _icon, render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.state import PIECES  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402
from exp164_panel_icon import slot_box as true_slot_box  # noqa: E402
from exp169_shape_pilot import mask_of, patterns, read  # noqa: E402

BOARDS = 40
SEED_BASE = 700000
STRIDE = 1000
ARTIFACT = ROOT / "src" / "tetris_vision" / "example-checkpoint"
INK_FLOOR = 0.10                       # EXP-170's declared floor, unchanged
RATIO_LADDER = (0.34, 0.40, 0.46, 0.50)  # icon / cell, the renderer's `_icon` rule over the corpus's cell range
TOP_CANDIDATES = 8
IDENTITY_BAR = 0.90                    # per client, eight-class exact against the world
GAIN_BAR = 0.20                        # pooled paired per-board difference over the shipped hold term
# EXP-171's two published terms on this block: the shipped document's own hold term (the baseline a gain is against)
# and the silhouette read at the box the shipped search returns (the reproduction gate).
SHIPPED_HOLD = {"realmatch_fourtris": 6/40, "realmatch_fourwide": 9/40, "realmatch_blueprint": 3/40}
SHIPPED_BOX_READ = {"realmatch_fourtris": 7/40, "realmatch_fourwide": 13/40, "realmatch_blueprint": 3/40}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    source = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip()),
            "src_dirty": bool(source.stdout.strip())}


def search_parameters(box, scale_x, scale_y):
    """The true box as `align_hold`'s own `(origin, size)` search would have to declare it."""
    left, top, right, bottom = (float(value) for value in box)
    return (left/scale_x, top/scale_y, ((right-left)/scale_x-8)/4, ((bottom-top)/scale_y-4)/2)


def reachable(dx, dy, size):
    """Is that point on the grid `align_hold` scans, inside `HOLD_LIMITS` and `ICON_SIZES`?"""
    left, right, top, bottom = HOLD_LIMITS
    in_range = bool(left-REFINE_STEP <= dx <= right+REFINE_STEP and top-REFINE_STEP <= dy <= bottom+REFINE_STEP)
    nearest = float(min(ICON_SIZES, key=lambda value: abs(value-size)))
    steps = [dx % ORIGIN_STEP, ORIGIN_STEP-(dx % ORIGIN_STEP), dy % ORIGIN_STEP, ORIGIN_STEP-(dy % ORIGIN_STEP)]
    on_lattice = bool(min(steps) <= REFINE_STEP)
    return {"in_range": in_range, "size_nearest": nearest, "size_gap": abs(nearest-size),
            "on_origin_lattice": on_lattice,
            "reachable": bool(in_range and abs(nearest-size) <= .25 and on_lattice)}


def union_iou(box_a, box_b):
    left, top = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    right, bottom = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    overlap = max(0., right-left)*max(0., bottom-top)
    area = ((box_a[2]-box_a[0])*(box_a[3]-box_a[1])+(box_b[2]-box_b[0])*(box_b[3]-box_b[1])-overlap)
    return overlap/area if area > 0 else 0.0


def scan_frame(model, prepared, cell_px, ratios=RATIO_LADDER, fraction=.5):
    """The domain-free search: every origin on the frame at a stride of half the icon, over the declared ladder."""
    pixels = prepared.pixels
    columns, rows = pixels.shape[-1], pixels.shape[-2]
    sampler = _Sampler(pixels, PanelConfig().slot_width, PanelConfig().slot_height)
    boxes, tags = [], []
    for ratio in ratios:
        size = cell_px*ratio
        width, height = 4*size+8, 2*size+4
        step = max(2, int(round(size*fraction)))
        for left in range(0, columns-8, step):
            for top in range(0, rows-4, step):
                boxes.append((left, top, left+width, top+height))
                tags.append((left, top, size))
    mass = _slot_scores(model, sampler, boxes)[0]
    refined, refined_tags = [], []
    for position in torch.argsort(mass, descending=True)[:TOP_CANDIDATES].tolist():
        left, top, size = tags[position]
        step = max(2, int(round(size*fraction)))
        for dx in range(-step, step+1):
            for dy in range(-step, step+1):
                refined.append(((left+dx, top+dy, left+dx+4*size+8, top+dy+2*size+4),))
                refined_tags.append((left+dx, top+dy, size))
    flat = [box[0] for box in refined]
    mass, probability, name = _slot_scores(model, sampler, flat)
    order = torch.argsort(probability, descending=True)
    best = None
    for position in order.tolist():
        if float(probability[position]) < .5:
            continue
        best = flat[position]
        break
    candidates = [{"box": list(flat[position]), "mass": float(mass[position]),
                   "piece": int(name[position]), "probability": float(probability[position])}
                  for position in order[:4].tolist()]
    return best, float(mass.max()), candidates


def silhouette_guess(source, box, shapes, margins=(0, 0, 0, 0)):
    """EXP-169's declared read on a box of prepared pixels, with EXP-170's ink floor for the empty slot."""
    left, top, right, bottom = box
    left, top = int(round(left))+margins[0], int(round(top))+margins[1]
    right, bottom = int(round(right))-margins[2], int(round(bottom))-margins[3]
    columns, rows = source.shape[-1], source.shape[-2]
    left, top = max(0, left), max(0, top)
    right, bottom = min(columns, max(right, left+1)), min(rows, max(bottom, top+1))
    patch = source[:, top:bottom, left:right].mean(0).clamp(0., 1.).numpy()
    crop = Image.fromarray((patch*255.).astype(np.uint8), mode="L")
    guess, score = read(crop, (0, 0, crop.size[0], crop.size[1]), shapes)
    if float((mask_of(crop) > 0.5).mean()) < INK_FLOOR:
        return "empty", float(score)
    return guess, float(score)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS,
                        help="boards per client; the declared block is %d" % BOARDS)
    parser.add_argument("--clients", type=str, default="held-out",
                        help="`all` for the six clients, `held-out` for the three the cards decide on")
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "exp175-panel-box.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    read_parser = ImageParser.from_checkpoint(ARTIFACT)
    if read_parser.panel is None:
        raise SystemExit("the packaged artifact carries no panel reader")
    model = read_parser.panel.model
    shapes = patterns()
    records = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if arguments.clients == "held-out" and not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = SEED_BASE+client_index*STRIDE+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            prepared = prepare_image(drawn.image, max_side=read_parser.max_side)
            box = true_slot_box(drawn, client)
            record = {"client": client.name, "seed": seed, "held_out": client.held_out,
                      "world": "empty" if world.hold is None else world.hold}
            if box is None:
                record.update({"declared_box": None, "found_box": None, "scan_box": None})
                records.append(record)
                continue
            scale = float(drawn.meta.get("resample_scale") or 1.)
            cell_px = float(client.cell)*scale*prepared.scale_x
            truth = (box[0]*prepared.scale_x, box[1]*prepared.scale_y,
                     box[2]*prepared.scale_x, box[3]*prepared.scale_y)
            found = align_hold(model, prepared)
            scan_box, scan_mass, candidates = scan_frame(model, prepared, cell_px)
            record.update({"declared_box": list(truth), "cell_px": cell_px,
                           "icon_px": max(6, min(14, _icon(client.cell)))*scale*prepared.scale_x,
                           "found_box": None if found is None else list(found["box"]),
                           "scan_box": None if scan_box is None else list(scan_box),
                           "scan_mass": None if scan_mass is None else float(scan_mass),
                           "scan_candidates": candidates})
            if found is not None:
                record["found_iou"] = union_iou(truth, found["box"])
                record["found_offset_cells"] = [
                    float(((found["box"][0]+found["box"][2])/2-(truth[0]+truth[2])/2)/cell_px),
                    float(((found["box"][1]+found["box"][3])/2-(truth[1]+truth[3])/2)/cell_px)]
            if scan_box is not None:
                record["scan_iou"] = union_iou(truth, scan_box)
                record["scan_offset_cells"] = [
                    float(((scan_box[0]+scan_box[2])/2-(truth[0]+truth[2])/2)/cell_px),
                    float(((scan_box[1]+scan_box[3])/2-(truth[1]+truth[3])/2)/cell_px)]
            dx, dy, size_x, size_y = search_parameters(box, prepared.scale_x, prepared.scale_y)
            record["search_point"] = {"dx": dx, "dy": dy, "size_x": size_x, "size_y": size_y}
            record["search"] = reachable(dx, dy, (size_x+size_y)/2)
            # EXP-171's own read, on the shipped search's box with the renderer's declared margins removed.
            if found is not None:
                shipped, _ = silhouette_guess(prepared.pixels, found["box"], shapes, (4, 2, 4, 2))
                record["shipped_guess"] = shipped
            if scan_box is not None:
                repaired, _ = silhouette_guess(prepared.pixels, scan_box, shapes, (4, 2, 4, 2))
                record["scan_guess"] = repaired
            records.append(record)
        print(f"  {client.name}: {arguments.boards} boards", flush=True)

    scored = [record for record in records if record["declared_box"] is not None]
    summary = {
        "boards": len(records), "scored": len(scored),
        "found": sum(1 for record in scored if record["found_box"] is not None),
        "found_box_matches_truth": sum(1 for record in scored if record.get("found_iou", 0.) >= .5),
        "truth_in_search_range": sum(1 for record in scored if record["search"]["in_range"]),
        "truth_reachable": sum(1 for record in scored if record["search"]["reachable"]),
        "truth_out_of_x_range": sum(1 for record in scored
                                    if not HOLD_LIMITS[0] <= record["search_point"]["dx"] <= HOLD_LIMITS[1]),
        "truth_out_of_y_range": sum(1 for record in scored
                                    if not HOLD_LIMITS[2] <= record["search_point"]["dy"] <= HOLD_LIMITS[3]),
        "truth_size_outside_ladder": sum(1 for record in scored if record["search"]["size_gap"] > .25),
        "scan_box_found": sum(1 for record in scored if record["scan_box"] is not None),
        "scan_box_matches_truth": sum(1 for record in scored if record.get("scan_iou", 0.) >= .5),
    }
    for label, key in (("found_iou", "found_iou"), ("scan_iou", "scan_iou")):
        values = [record[key] for record in scored if key in record]
        summary[f"mean_{label}"] = float(np.mean(values)) if values else None
        summary[f"median_{label}"] = float(np.median(values)) if values else None
    offsets = [max(abs(value) for value in record["scan_offset_cells"])
               for record in scored if "scan_offset_cells" in record]
    summary["median_scan_offset_cells"] = float(np.median(offsets)) if offsets else None

    per_client, claims = {}, {}
    for client in sorted({record["client"] for record in records}):
        rows = [record for record in scored if record["client"] == client]
        shipped_hits = sum(1 for record in rows if record.get("shipped_guess") == record["world"])
        shipped = {"boards": len(rows), "exact": shipped_hits, "accuracy": shipped_hits/len(rows),
                   "recorded_box_read": SHIPPED_BOX_READ.get(client),
                   "document_hold_term": SHIPPED_HOLD.get(client)}
        guesses = [record.get("scan_guess", "unknown") for record in rows]
        known = sum(1 for guess in guesses if guess not in (None, "unknown"))
        hits = sum(1 for record, guess in zip(rows, guesses) if guess == record["world"])
        repaired = {"boards": len(rows), "exact": hits, "accuracy": hits/len(rows),
                    "unknown": len(rows)-known,
                    "mean_iou": float(np.mean([record["found_iou"] for record in rows if "found_iou" in record]))
                    if any("found_iou" in record for record in rows) else None,
                    "scan_mean_iou": float(np.mean([record["scan_iou"] for record in rows if "scan_iou" in record]))
                    if any("scan_iou" in record for record in rows) else None}
        baseline = SHIPPED_HOLD.get(client, shipped["accuracy"])
        per_client[client] = {"shipped": shipped, "repaired": repaired,
                              "difference": repaired["accuracy"]-baseline}
    pooled_difference = float(np.mean([row["difference"] for row in per_client.values()])) if per_client else None
    claims["the_hold_is_named_at_the_domain_free_box"] = {
        "claim": "every client's eight-class exact accuracy against the world is at least `0.90`",
        "verdict": "met" if per_client and all(row["repaired"]["accuracy"] >= IDENTITY_BAR
                                               for row in per_client.values()) else "refused",
        "per_client": {name: row["repaired"]["accuracy"] for name, row in per_client.items()},
        "bar": IDENTITY_BAR}
    claims["the_repaired_box_beats_the_shipped_hold_term"] = {
        "claim": "the pooled paired per-board difference against the shipped hold term is at least `+0.20`",
        "verdict": "met" if pooled_difference is not None and pooled_difference >= GAIN_BAR else "refused",
        "pooled": pooled_difference, "bar": GAIN_BAR}
    gates = {
        "population_is_the_declared_block": bool(len(records) == len({record["seed"] for record in records})
                                                 and len(records) > 0),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_shipped_box_read_reproduces_exp171": bool(all(
            per_client[name]["shipped"]["recorded_box_read"] is None
            or abs(per_client[name]["shipped"]["accuracy"]-per_client[name]["shipped"]["recorded_box_read"]) <= 1e-9
            for name in per_client)),
        "the_read_fits_nothing": bool(set(shapes) == set(PIECES) and INK_FLOOR == 0.10),
        "every_scored_board_has_a_declared_box": bool(len(scored) == len(records)),
    }
    void = not all(gates.values())
    report = {"experiment": "EXP-175", "git": git_state(), "boards": arguments.boards,
              "clients": arguments.clients, "void": void,
              "question": ("why does the shipped hold-panel search return the wrong box, and does a domain-free"
                           " search over the same trained classifier find the slot?"),
              "domain": {"HOLD_LIMITS": list(HOLD_LIMITS), "ICON_SIZES": list(ICON_SIZES),
                         "ORIGIN_STEP": ORIGIN_STEP, "REFINE_STEP": REFINE_STEP,
                         "units": "saved-image pixels (the constants are multiplied by the prepared scale)"},
              "scan": {"ratios": list(RATIO_LADDER), "stride_fraction": .5, "top_candidates": TOP_CANDIDATES,
                       "read": "EXP-169's seven `4`-by-`2` silhouettes and EXP-170's `0.10` ink floor"},
              "summary": summary, "per_client": per_client, "claims": claims, "gates": gates,
              "seconds": round(time.perf_counter()-started, 3), "records": records}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "summary": summary, "per_client": per_client,
                      "claims": claims, "seconds": report["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
