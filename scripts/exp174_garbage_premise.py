"""EXP-174: is a board always a whole number of tetrominoes? Measured on the truth, no read.

EXP-173's rule - drop every connected group whose size is not a multiple of four - rests on one premise: the
board is made only of four-cell pieces. That premise is not a property of Tetris. Garbage rows arrive as ten-cell
rows with a hole, and a custom mode or a puzzle map may hold floating material that is not a piece at all.

This instrument measures the premise on the sampler's own truth at EXP-173's exact block, without a parser, an
image or a label: it reads the letters `World.locked` already carries, finds the four-connected groups, and asks
two questions. (1) How many true boards carry a group whose size is not a multiple of four? (2) If the EXP-173
rule were applied to a *perfect* read, how many true cells would it delete?

A rule that deletes true cells when the read is exact cannot be repaired by a better read, so this number bounds
the whole family from below.
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER  # noqa: E402

BOARDS = 40
SEED_BASE = 700000
HELD_OUT = tuple(client for client in REAL_MATCH_CLIENTS_V4 if client.held_out)


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    source = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip()),
            "src_dirty": bool(source.stdout.strip())}


def components(occupied):
    """The four-connected groups of occupied cells, as lists of `(row, column)`."""
    rows, columns = occupied.shape
    seen = np.zeros_like(occupied)
    out = []
    for row, column in zip(*np.nonzero(occupied)):
        if seen[row, column]:
            continue
        stack, group = [(int(row), int(column))], []
        seen[row, column] = True
        while stack:
            r, c = stack.pop()
            group.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r+dr, c+dc
                if 0 <= rr < rows and 0 <= cc < columns and occupied[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        out.append(group)
    return out


def rule_drops(letters, active):
    """The EXP-173 rule applied to a perfect board: the true cells it would delete, keeping floor row and active."""
    occupied = np.array([[cell is not None for cell in row] for row in letters])
    keep = {cell for cell in active} | {(0, column) for column in range(occupied.shape[1])}
    dropped = []
    for group in components(occupied):
        if len(group) % 4 == 0 or any(cell in keep for cell in group):
            continue
        dropped.extend(group)
    return dropped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT/"docs"/"exp174-garbage-premise.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    rows = []
    sizes = collections.Counter()
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = SEED_BASE+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            letters = [list(row) for row in world.locked]
            occupied = np.array([[cell is not None for cell in row] for row in letters])
            active = [(r, c) for c, r in world.active.cells]
            groups = components(occupied)
            wrong = [group for group in groups if len(group) % 4]
            for group in groups:
                sizes[len(group)] += 1
            garbage_cells = int(sum(1 for row in letters for cell in row if cell == "G"))
            wrong_garbage = sum(1 for group in wrong for r, c in group if letters[r][c] == "G")
            wrong_piece = sum(1 for group in wrong for r, c in group if letters[r][c] not in (None, "G"))
            dropped = rule_drops(letters, active)
            keep = {(0, column) for column in range(occupied.shape[1])} | {cell for cell in active}
            rows.append({"client": client.name, "seed": seed, "truth": int(occupied.sum()),
                         "garbage_cells": garbage_cells, "groups": len(groups),
                         "wrong_groups": len(wrong), "wrong_groups_with_garbage": sum(
                             1 for group in wrong if any(letters[r][c] == "G" for r, c in group)),
                         "wrong_groups_exempt": sum(1 for group in wrong if any(cell in keep for cell in group)),
                         "wrong_cells_garbage": wrong_garbage, "wrong_cells_piece": wrong_piece,
                         "rule_dropped_true_cells": len(dropped),
                         "rule_dropped_garbage_cells": sum(1 for r, c in dropped if letters[r][c] == "G"),
                         "largest_group": max((len(group) for group in groups), default=0)})
        print(f"  {client.name}: {arguments.boards} boards", flush=True)

    per_client = {}
    for client in HELD_OUT:
        entries = [row for row in rows if row["client"] == client.name]
        per_client[client.name] = {
            "boards": len(entries),
            "boards_with_garbage": sum(1 for row in entries if row["garbage_cells"]),
            "boards_with_a_wrong_sized_group": sum(1 for row in entries if row["wrong_groups"]),
            "wrong_groups": sum(row["wrong_groups"] for row in entries),
            "wrong_groups_with_garbage": sum(row["wrong_groups_with_garbage"] for row in entries),
            "wrong_groups_exempt": sum(row["wrong_groups_exempt"] for row in entries),
            "true_cells_dropped_by_the_rule": sum(row["rule_dropped_true_cells"] for row in entries),
            "true_garbage_cells_dropped": sum(row["rule_dropped_garbage_cells"] for row in entries),
            "boards_losing_a_true_cell": sum(1 for row in entries if row["rule_dropped_true_cells"])}

    totals = {
        "boards": len(rows),
        "truth_cells": sum(row["truth"] for row in rows),
        "boards_with_garbage": sum(1 for row in rows if row["garbage_cells"]),
        "garbage_cells": sum(row["garbage_cells"] for row in rows),
        "groups": sum(row["groups"] for row in rows),
        "wrong_groups": sum(row["wrong_groups"] for row in rows),
        "wrong_groups_with_garbage": sum(row["wrong_groups_with_garbage"] for row in rows),
        "wrong_groups_exempt": sum(row["wrong_groups_exempt"] for row in rows),
        "wrong_groups_pure_fragment": sum(row["wrong_groups"]-row["wrong_groups_with_garbage"] for row in rows),
        "wrong_cells_garbage": sum(row["wrong_cells_garbage"] for row in rows),
        "wrong_cells_piece": sum(row["wrong_cells_piece"] for row in rows),
        "true_cells_dropped_by_the_rule": sum(row["rule_dropped_true_cells"] for row in rows),
        "true_garbage_cells_dropped": sum(row["rule_dropped_garbage_cells"] for row in rows),
        "boards_losing_a_true_cell": sum(1 for row in rows if row["rule_dropped_true_cells"]),
        "true_cells_in_wrong_groups": sum(row["wrong_cells_garbage"]+row["wrong_cells_piece"] for row in rows)}
    determination = ({"kind": "premise-false",
                      "detail": "the EXP-173 rule deletes true cells on a perfect read, so a better read cannot "
                                "make the rule safe and no board-level cardinality rule is admissible"}
                     if totals["true_cells_dropped_by_the_rule"] else
                     {"kind": "premise-holds-on-this-corpus",
                      "detail": "every true group is a whole number of fours, so the corpus cannot price the rule "
                                "on a custom mode and the assumption stays unmeasured"})
    report = {"experiment": "EXP-174", "git": git_state(),
              "statement": ("the EXP-173 cardinality rule assumes a board is a whole number of tetrominoes; "
                            "this census applies that rule to the sampler's own truth at EXP-173's block"),
              "block": {"boards_per_client": arguments.boards, "seed_base": SEED_BASE},
              "component_sizes": dict(sorted(sizes.items())), "totals": totals, "per_client": per_client,
              "determination": determination, "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"totals": totals, "determination": determination["kind"],
                      "per_client": {name: entry["true_cells_dropped_by_the_rule"]
                                     for name, entry in per_client.items()},
                      "seconds": report["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
