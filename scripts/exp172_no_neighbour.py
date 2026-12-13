"""EXP-172: does a no-neighbour guard remove the shipped read's impossible cells, and does it pay?

The shipped document reads `0.455638` pooled per-cell F1 on EXP-154's `120` held-out boards with refusals counted as
failures. Every state term that depends on a box is walled: the panels are not detected (EXP-166 to EXP-168) and the
shipped path's own `align_hold` box misses the slot (EXP-171). This card touches no box and no model. It asks one
question about the board the document already reads.

**The rule.** Every cell of every tetromino has at least one face neighbour in the same piece, so an occupied cell with
no occupied face neighbour is impossible unless the read is blind around it. The guard flips exactly those cells: an
occupied cell whose four face neighbours are all **settled and empty**, which is not on the floor row and which the
document does not name as part of its active piece. A refused (`None`) neighbour is not evidence of a gap, a cell on the
floor row is kept, and the active piece may hover, so all three are preserved. The guard fits nothing, reads no label,
trains nothing, and the pilot on `12` boards is disclosed in the card.

**What is scored.** The same `120` boards, the same document, the same scoring function as EXP-154: pooled per-cell F1
with refusals as failures, before and after the guard, paired per board and per client. The guard is an **instrument**,
declared here and not on the inference path; nothing under `src/` changes.
"""
from __future__ import annotations

import argparse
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
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.tool import read_image  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER, truth_grid  # noqa: E402
from exp154_release_read import grid, pooled, score  # noqa: E402

BOARDS = 40
SEED_BASE = 700000
SHIPPED_F1 = 0.4556379977009091
BAR = 0.020                       # this programme's claim floor
ARTIFACT = ROOT/"src"/"tetris_vision"/"example-checkpoint"
HELD_OUT = tuple(client for client in REAL_MATCH_CLIENTS_V4 if client.held_out)
CARD = {
    "frame": "the shipped read's own predicted frame; no box and no lattice is used by this card",
    "boards_per_client": BOARDS,
    "seed_rule": "700000 + client_index*1000 + index for the three held-out clients (EXP-154's block)",
    "artifact": "src/tetris_vision/example-checkpoint",
    "guard": ("flip an occupied cell whose four face neighbours are all settled and empty, unless the cell is on the"
              " floor row or the document names it as part of its active piece; refused neighbours are not gaps"),
    "pilot": ("`12` boards at the same rule removed `23` false and `4` true cells, mean per-board F1 `0.3888` to"
              " `0.3970`; the pilot set the rule and no other constant"),
    "baseline": SHIPPED_F1,
    "claims": {
        "no_held_out_client_is_worse": {"bar": 0.0, "unit": "paired per-client pooled per-cell F1"},
        "the_guard_pays_on_the_pool": {"bar": BAR, "unit": "pooled per-cell F1, refusals as failures"},
    },
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    source = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip()),
            "src_dirty": bool(source.stdout.strip())}


def guard(predicted, settled, active):
    """Flip the occupied cells that no piece can occupy, keeping the floor and the document's active cells."""
    rows, columns = predicted.shape
    keep = np.zeros_like(predicted)
    for row, column in active:
        if 0 <= row < rows and 0 <= column < columns:
            keep[row, column] = True
    out = predicted.copy()
    flipped = []
    for row, column in zip(*np.nonzero(predicted)):
        if row == 0 or keep[row, column]:
            continue
        neighbours = [(row+dr, column+dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                      if 0 <= row+dr < rows and 0 <= column+dc < columns]
        if all(settled[r, c] and not predicted[r, c] for r, c in neighbours):
            out[row, column] = False
            flipped.append((int(row), int(column)))
    return out, flipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT/"docs"/"exp172-no-neighbour.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    read_parser = ImageParser.from_checkpoint(ARTIFACT)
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
            settled = np.array([[cell is not None for cell in row] for row in rows])
            predicted = np.array([[bool(cell) for cell in row] for row in rows])
            active = [(cell[1], cell[0]) for cell in (document["state"]["active"].get("cells") or [])]
            guarded, flipped = guard(predicted, settled, active)
            truth = truth_grid(drawn.state)
            records.append({"client": client.name, "seed": seed, "truth": truth, "settled": settled,
                            "predicted": predicted, "guarded": guarded, "flipped": flipped,
                            "true_cells": int(truth.sum()), "active": active,
                            "active_status": document["state"]["active"]["status"]})
        print(f"  {client.name}: {arguments.boards} boards", flush=True)

    gates = {
        "population_is_the_declared_block": len(records) == 3*arguments.boards,
        "every_board_was_parsed": all(record["settled"].any() for record in records),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
        "the_guard_only_removes_cells": all(not record["guarded"][r, c] for record in records
                                            for r, c in record["flipped"]),
        "no_flipped_cell_had_an_occupied_or_refused_neighbour": all(
            record["settled"][r+dr, c+dc] and not record["predicted"][r+dr, c+dc]
            for record in records for r, c in record["flipped"]
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= r+dr < record["predicted"].shape[0] and 0 <= c+dc < record["predicted"].shape[1]),
        "no_active_cell_was_flipped": all((r, c) not in set(record["active"])
                                          for record in records for r, c in record["flipped"]),
    }
    before = pooled([{"truth": r["truth"], "settled": r["settled"], "predicted": r["predicted"]} for r in records])
    after = pooled([{"truth": r["truth"], "settled": r["settled"], "predicted": r["guarded"]} for r in records])
    gates["the_document_reproduces_the_release_figure"] = bool(abs(before-SHIPPED_F1) <= 1e-6)

    per_client = {}
    for client in HELD_OUT:
        rows = [record for record in records if record["client"] == client.name]
        before_client = pooled([{"truth": r["truth"], "settled": r["settled"], "predicted": r["predicted"]}
                                for r in rows])
        after_client = pooled([{"truth": r["truth"], "settled": r["settled"], "predicted": r["guarded"]}
                               for r in rows])
        per_client[client.name] = {"boards": len(rows), "before": before_client, "after": after_client,
                                   "difference": after_client-before_client,
                                   "flipped_cells": int(sum(len(r["flipped"]) for r in rows)),
                                   "boards_with_a_flip": int(sum(1 for r in rows if r["flipped"])),
                                   "true_cells_removed": int(sum(r["truth"][r_, c_] for r in rows
                                                                 for r_, c_ in r["flipped"])),
                                   "false_cells_removed": int(sum((~r["truth"])[r_, c_] for r in rows
                                                                  for r_, c_ in r["flipped"]))}
    claims = {
        "no_held_out_client_is_worse": {
            "claim": "every held-out client's pooled per-cell F1 after the guard is at least its own before",
            "verdict": "met" if all(entry["difference"] >= 0.0 for entry in per_client.values()) else "refused",
            "per_client": {name: {"value": entry["difference"], "bar": 0.0, "before": entry["before"],
                                  "after": entry["after"]} for name, entry in per_client.items()}},
        "the_guard_pays_on_the_pool": {
            "claim": "the pooled per-cell F1 after the guard is at least `+0.020` over the shipped `0.455638`",
            "verdict": "met" if after-before >= BAR else "refused",
            "pooled": {"before": before, "after": after, "difference": after-before, "bar": BAR}},
    }
    gate_failed = not all(gates.values())
    if gate_failed:
        determination = {"kind": "void", "detail": "an admission gate failed",
                         "failed": [name for name, held in gates.items() if not held]}
    elif checks := [name for name, entry in claims.items() if entry["verdict"] == "met"]:
        if len(checks) == len(claims):
            determination = {"kind": "guard-pays", "detail": "no client worse and the pool clears the floor"}
        elif "no_held_out_client_is_worse" in checks:
            determination = {"kind": "guard-below-floor",
                             "detail": "no client worse, the pooled gain is under the `+0.020` floor"}
        else:
            determination = {"kind": "guard-pool-only", "detail": "the pool gains, a client loses"}
    else:
        determination = {"kind": "guard-hurts", "detail": "a held-out client loses and the pool does not clear"}

    report = {"experiment": "EXP-172", "git": git_state(),
              "question": ("does a no-neighbour guard, keeping the floor row and the active piece, remove the shipped"
                           " read's impossible cells and raise its pooled per-cell F1?"),
              "card": CARD, "block": {"boards_per_client": arguments.boards, "seed_base": SEED_BASE},
              "totals": {"before": before, "after": after, "difference": after-before,
                         "flipped_cells": int(sum(len(r["flipped"]) for r in records)),
                         "boards_with_a_flip": int(sum(1 for r in records if r["flipped"]))},
              "per_client": per_client, "gates": gates, "void": gate_failed, "deployable": False,
              "claims": claims, "determination": determination,
              "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "determination": determination["kind"], "before": round(before, 6),
                      "after": round(after, 6), "difference": round(after-before, 6),
                      "flipped": report["totals"]["flipped_cells"],
                      "per_client": {name: round(entry["difference"], 6) for name, entry in per_client.items()},
                      "seconds": report["seconds"]}, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
