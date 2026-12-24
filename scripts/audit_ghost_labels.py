"""Find landing marks that a fixture's label counts as locked blocks or leaves out.

A label that names a falling piece, no ghost, and four locked cells exactly where that piece would
land can be a stack of that shape by chance.  It is a mislabelled landing mark when the picture also
paints those four cells alike and unlike every other locked cell.  The check uses the label and the
pixels alone, never a parser's cells, so it can be applied to held pictures without opening them;
the grid is the board place a parser reported, which the label does not carry.

A label can also miss a faint mark.  Then the cells where the piece would land are labelled empty, and
the picture paints them alike and unlike every other empty cell.

A label seen on a picture also holds for the pictures made from it (the same rows, piece, queue and
hold).  The fixtures are not changed: the corrections are a file of their own, applied on loading.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ROWS = 20  # the visible board
DATA = ROOT / "data" / "real-clean-benchmark"
OUTPUT = DATA / "label-corrections-r1.json"
FIXTURES = ("corpus", "independent", "independent-r2", "independent-r3", "event-r2", "diagram-r1",
            "video-match-r1", "video-match-r2", "video-match-r3", "video-varied-r1",
            "calibration-r2", "holdout-r1", "holdout-r2", "robustness-r1", "open-games-r1")
ALIKE, UNLIKE = 12.0, 25.0  # levels: the most the four cells may differ, the least from the others
FAINT_ALIKE, FAINT_UNLIKE = 3.0, 6.0  # the same for a mark among empty cells


def locked_cells(rows):
    return {(c, r) for r, row in enumerate(rows) if r < ROWS for c, kind in enumerate(row) if kind != "."}


def landings(frame):
    """Every place straight below the falling piece where it could rest, its cells labelled locked."""
    rows = frame["board_rows_bottom_first"]
    locked = locked_cells(rows)
    active = {tuple(cell) for cell in frame["active"]["cells"]}
    found = []
    for drop in range(1, 24):
        mark = {(c, r - drop) for c, r in active}
        if min(r for _, r in mark) < 0:
            break
        rest = locked - mark
        if any((c, r - step) in rest for c, r in active for step in range(1, drop)):
            break
        if (mark <= locked and not mark & rest
                and any(r == 0 or (c, r - 1) in rest for c, r in mark)):
            found.append((mark, rest))
    return found


def landing_on_empty(frame):
    """Where the piece would land by the label, and the other empty cells, if all four are free."""
    rows = frame["board_rows_bottom_first"]
    locked = locked_cells(rows)
    active = {tuple(cell) for cell in frame["active"]["cells"]}
    drop = 0
    while all(r - drop > 0 and (c, r - drop - 1) not in locked for c, r in active):
        drop += 1
    mark = {(c, r - drop) for c, r in active}
    if mark & active or any(r > 19 for _, r in mark):
        return []
    return [(mark, {(c, r) for c in range(10) for r in range(20)} - locked - active - mark)]


def painted_apart(image, lattice, mark, rest):
    """Mean colours of the mark, and whether they are alike and unlike the other locked cells."""
    left, bottom = lattice["origin"]
    wide, tall = lattice["u"][0], -lattice["v"][1]

    def colour(cell):
        x, y = left + cell[0] * wide, bottom - (cell[1] + 1) * tall
        patch = image[int(max(0, y + 0.3 * tall)):int(y + 0.7 * tall) + 1,
                      int(max(0, x + 0.3 * wide)):int(x + 0.7 * wide) + 1]
        return patch.reshape(-1, 3).mean(0) if patch.size else np.full(3, np.nan)

    own = np.stack([colour(cell) for cell in sorted(mark)])
    others = np.stack([colour(cell) for cell in sorted(rest)]) if rest else np.full((1, 3), 999.0)
    spread = float(np.abs(own[:, None] - own[None]).max())
    apart = float(np.nanmin(np.abs(own[:, None] - others[None]).max(-1)))
    return own, spread, apart


def label_key(frame):
    return json.dumps([frame.get("source_repository"), frame["board_rows_bottom_first"], sorted(frame["active"]["cells"]),
                       frame["queue"], frame["hold"], frame["client_family"]])


def audit(places):
    frames, checked, found = [], 0, {}
    for fixture in FIXTURES:
        document = json.loads((DATA / f"{fixture}-expected.json").read_text(encoding="utf-8"))
        root = ROOT / document["image_root"]
        frames += [(fixture, root / frame["image"], frame) for frame in document["frames"]]
    for fixture, path, frame in frames:
        lattice = places.get(f"{fixture}/{frame['sample_id']}")
        if fixture.startswith("open-games"):  # this label carries its own board place
            x, y, width, height = frame["board_rect"]
            lattice = dict(origin=(x, y + height), u=(width / 10, 0.0), v=(0.0, -height / 20))
        if (frame["ghost"].get("piece") or len(frame["active"]["cells"]) != 4 or lattice is None
                or abs(lattice["u"][1]) > 0.01 * lattice["u"][0]):
            continue
        checked += 1
        places_to_check = [(*item, ALIKE, UNLIKE) for item in landings(frame)]
        places_to_check += [(*item, FAINT_ALIKE, FAINT_UNLIKE) for item in landing_on_empty(frame)]
        for mark, rest, alike, unlike in places_to_check:
            own, spread, apart = painted_apart(np.asarray(Image.open(path).convert("RGB")).astype(float),
                                               lattice, mark, rest)
            if spread <= alike and apart >= unlike:
                found[label_key(frame)] = dict(
                    piece=frame["active"]["piece"], cells=sorted(map(list, mark)),
                    seen_on=f"{fixture}/{frame['sample_id']}",
                    mark_colours=np.round(own).astype(int).tolist(),
                    labelled_as="locked" if alike == ALIKE else "empty",
                    largest_gap_within=round(spread, 1), least_gap_to_others=round(apart, 1))
    corrections = {f"{fixture}/{frame['sample_id']}": found[label_key(frame)]
                   for fixture, _, frame in frames
                   if not frame["ghost"].get("piece") and label_key(frame) in found}
    return checked, corrections


def corrected(fixture, frame, corrections):
    """The label of a frame with its landing mark moved from the locked cells to the ghost."""
    change = corrections.get(f"{fixture}/{frame['sample_id']}")
    if change is None:
        return frame
    marked = {tuple(cell) for cell in change["cells"]}
    rows = ["".join("." if (c, r) in marked else kind for c, kind in enumerate(row))
            for r, row in enumerate(frame["board_rows_bottom_first"])]
    return {**frame, "board_rows_bottom_first": rows,
            "garbage_cells": [cell for cell in frame.get("garbage_cells", []) if tuple(cell) not in marked],
            "ghost": {"piece": change["piece"], "cells": change["cells"]}}


def load_corrections(path=OUTPUT):
    return json.loads(path.read_text(encoding="utf-8"))["frames"] if path.exists() else {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("snapshots", type=Path, nargs="+",
                        help="read snapshots that name the board place of the pictures")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    places = {}
    for path in args.snapshots:
        for row in json.loads(path.read_text(encoding="utf-8"))["records"]:
            lattice = (row.get("read") or {}).get("lattice")
            if lattice and row["key"].endswith("/identity"):
                places[row["key"].rsplit("/", 1)[0]] = lattice
    checked, corrections = audit(places)
    args.output.write_text(json.dumps(
        dict(schema="tetris-label-corrections-1",
             rule=__doc__.split("\n\n")[1].replace("\n", " "),
             limits=dict(largest_gap_within=ALIKE, least_gap_to_others=UNLIKE,
                         faint_largest_gap_within=FAINT_ALIKE, faint_least_gap_to_others=FAINT_UNLIKE),
             pictures_checked=checked, frames=corrections), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{checked} pictures without a labelled ghost checked, {len(corrections)} labels corrected")
    for key, change in corrections.items():
        print(key, change["piece"], change["mark_colours"][0], change["largest_gap_within"],
              change["least_gap_to_others"], change["labelled_as"])


if __name__ == "__main__":
    main()
