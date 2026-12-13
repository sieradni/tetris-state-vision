"""EXP-173: the multiplicity error of the shipped board read, and a cardinality rule chosen from it.

EXP-172 showed the board read's error is not structural - only `1.3%` of cells are impossible - and that its error mass
is **multiplicity**: `fourwide` reads `72` cells on a board whose true count is `12`, and `11` on a board whose true
count is `56`. This instrument does two things.

`--pilot` measures what the multiplicity error is: for each board it prints the true count, the read's count, the read's
`4`-connected component sizes, where the false positive mass lives (inside a component that also holds correct cells, or
in a component of nothing but errors), and whether the read is a lattice offset or a doubling of the truth. The printed
table decides the rule; no rule is scored as evidence by the pilot.

The block run applies the rule the pilot chose, board level only, with no model and no box, and scores the paired
before/after on EXP-154's `120` boards at the same seeds as EXP-172.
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
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from tetris_vision.tool import read_image  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER, truth_grid  # noqa: E402
from exp154_release_read import grid, pooled, score  # noqa: E402

BOARDS = 40
SEED_BASE = 700000
SHIPPED_F1 = 0.4556379977009091
BAR = 0.020
ARTIFACT = ROOT/"src"/"tetris_vision"/"example-checkpoint"
HELD_OUT = tuple(client for client in REAL_MATCH_CLIENTS_V4 if client.held_out)


RULE = {
    "name": "tetromino-cardinality-component",
    "statement": ("a locked or active group of cells is a whole number of tetrominoes, so a connected group whose size"
                  " is not a multiple of four cannot be read as pieces and is dropped whole; the floor row and the"
                  " document's own active cells are never dropped"),
    "derived_from": ("the pilot on `18` boards: the read's error mass is `410` cells inside groups that also hold"
                     " correct cells against `41` in groups of nothing but errors, and `45` of `78` groups are of size"
                     " `1`-`3`, so per-cell and per-group trimming cannot separate error from truth and only a"
                     " whole-group cardinality rule can be tested"),
}


def RULE_FUNCTION(predicted, active):
    """Apply the rule: drop every connected group whose size is not a multiple of four, keeping floor and active cells."""
    rows, columns = predicted.shape
    keep = set(active) | {(0, column) for column in range(columns)}
    out = predicted.copy()
    for group in components(predicted):
        if len(group) % 4 == 0 or any(cell in keep for cell in group):
            continue
        for r, c in group:
            out[r, c] = False
    return out


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    source = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip()),
            "src_dirty": bool(source.stdout.strip())}


def components(predicted):
    """The `4`-connected components of the occupied cells, as lists of `(row, column)`."""
    rows, columns = predicted.shape
    seen = np.zeros_like(predicted)
    out = []
    for row, column in zip(*np.nonzero(predicted)):
        if seen[row, column]:
            continue
        stack, group = [(row, column)], []
        seen[row, column] = True
        while stack:
            r, c = stack.pop()
            group.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r+dr, c+dc
                if 0 <= rr < rows and 0 <= cc < columns and predicted[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        out.append(group)
    return out


def drop_small(predicted, settled, active, floor):
    """Rule A: drop every component of size below `floor` that holds no settled neighbour and no active cell."""
    keep = set(active)
    out = predicted.copy()
    for group in components(predicted):
        if len(group) >= floor or any(cell in keep for cell in group):
            continue
        for r, c in group:
            out[r, c] = False
    return out


def drop_short_of_four(predicted, settled, active, floor):
    """Rule B: drop every component whose size is not a multiple of `floor`, keeping active and floor cells."""
    keep = set(active)
    out = predicted.copy()
    for group in components(predicted):
        if len(group) % floor == 0 or any(cell in keep for cell in group):
            continue
        sizes = len(group)
        # a component of a wrong size is cut back to the largest multiple of four by removing its rim cells
        if sizes > floor:
            for r, c in group[sizes % floor:]:
                out[r, c] = False
        else:
            for r, c in group:
                out[r, c] = False
    return out


def drop_alone_errors(predicted, settled, active, truth):
    """Rule C (pilot only, uses truth): drop whole components that hold no true cell, to bound what a rule can win."""
    out = predicted.copy()
    for group in components(predicted):
        if not any(truth[r, c] for r, c in group):
            for r, c in group:
                out[r, c] = False
    return out


def offset_search(predicted, truth):
    """The row/column shift of the read that best matches the truth, and the overlap it reaches."""
    best = (0, 0, -1)
    rows, columns = predicted.shape
    for shift_row in range(-3, 4):
        for shift_column in range(-3, 4):
            shifted = np.zeros_like(predicted)
            source_rows = slice(max(0, shift_row), rows+min(0, shift_row))
            target_rows = slice(max(0, -shift_row), rows+min(0, -shift_row))
            source_columns = slice(max(0, shift_column), columns+min(0, shift_column))
            target_columns = slice(max(0, -shift_column), columns+min(0, -shift_column))
            shifted[target_rows, target_columns] = predicted[source_rows, source_columns]
            overlap = int((shifted & truth).sum())
            if overlap > best[2]:
                best = (shift_row, shift_column, overlap)
    return best


def load_boards(read_parser, boards_per_client, clients):
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out or (clients and client.name not in clients):
            continue
        for index in range(boards_per_client):
            seed = SEED_BASE+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            document = read_image(read_parser, drawn.image, threads=1)
            rows = grid(document)
            yield {"client": client.name, "seed": seed, "truth": truth_grid(drawn.state),
                   "settled": np.array([[cell is not None for cell in row] for row in rows]),
                   "predicted": np.array([[bool(cell) for cell in row] for row in rows]),
                   "active": [(cell[1], cell[0]) for cell in (document["state"]["active"].get("cells") or [])]}
        print(f"  {client.name}: {boards_per_client} boards", flush=True)


def pilot(read_parser, boards_per_client):
    sizes = collections.Counter()
    mass = collections.Counter()
    rows = []
    for record in load_boards(read_parser, boards_per_client, None):
        predicted, truth = record["predicted"], record["truth"]
        groups = components(predicted)
        errors_in_mixed = errors_in_pure = 0
        for group in groups:
            sizes[len(group)] += 1
            true_here = sum(1 for r, c in group if truth[r, c])
            false_here = len(group)-true_here
            if true_here:
                errors_in_mixed += false_here
            else:
                errors_in_pure += false_here
        shift = offset_search(predicted, truth)
        rows.append({"client": record["client"], "seed": record["seed"], "truth": int(truth.sum()),
                     "read": int(predicted.sum()), "components": len(groups),
                     "largest": max((len(group) for group in groups), default=0),
                     "errors_in_mixed_components": errors_in_mixed, "errors_in_pure_components": errors_in_pure,
                     "best_shift": shift, "true_positive": int((predicted & truth).sum()),
                     "missed": int((truth & ~predicted).sum())})
        print(f"  {record['client']} {record['seed']}: truth {int(truth.sum()):3d} read {int(predicted.sum()):3d}"
              f" comps {len(groups):2d} pure-FP {errors_in_pure:2d} mixed-FP {errors_in_mixed:2d}"
              f" shift {shift} tp {int((predicted & truth).sum())}", flush=True)
    mass["error_cells_in_pure_components"] = sum(row["errors_in_pure_components"] for row in rows)
    mass["error_cells_in_mixed_components"] = sum(row["errors_in_mixed_components"] for row in rows)
    return {"boards": len(rows), "rows": rows, "component_sizes": dict(sorted(sizes.items())), "mass": mass}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--report", type=Path, default=ROOT/"docs"/"exp173-cardinality.json")
    parser.add_argument("--pilot-report", type=Path, default=ROOT/"docs"/"exp173-cardinality-pilot.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    started = time.perf_counter()
    read_parser = ImageParser.from_checkpoint(ARTIFACT)
    if arguments.pilot:
        result = pilot(read_parser, arguments.pilot)
        arguments.pilot_report.write_text(json.dumps({**result, "git": git_state(),
                                                      "seconds": round(time.perf_counter()-started, 3)},
                                                     indent=1)+"\n", encoding="utf-8", newline="\n")
        print(json.dumps({"component_sizes": result["component_sizes"], "mass": result["mass"],
                          "boards": result["boards"]}, indent=1))
        return 0

    records = list(load_boards(read_parser, arguments.boards, None))
    gates = {
        "population_is_the_declared_block": len(records) == 3*arguments.boards,
        "every_board_was_parsed": all(record["settled"].any() for record in records),
        "the_shipped_source_is_untouched": not git_state()["src_dirty"],
    }
    before = pooled([{"truth": r["truth"], "settled": r["settled"], "predicted": r["predicted"]} for r in records])
    gates["the_document_reproduces_the_release_figure"] = bool(abs(before-SHIPPED_F1) <= 1e-6)
    after_rows = [RULE_FUNCTION(record["predicted"], record["active"]) for record in records]
    gates["the_rule_keeps_the_floor_and_the_active_piece"] = bool(all(
        not (record["predicted"][r, c] and not out[r, c])
        for record, out in zip(records, after_rows)
        for r, c in [(0, column) for column in range(record["predicted"].shape[1])] + record["active"]))
    def wrong_sized(record, out):
        groups = components(record["predicted"])
        removed = {(int(r), int(c)) for r, c in zip(*np.nonzero(record["predicted"] & ~out))}
        home = {cell: len(group) for group in groups for cell in group}
        return all(home[cell] % 4 != 0 for cell in removed)
    gates["every_removed_cell_lay_in_a_group_of_a_wrong_size"] = all(wrong_sized(record, out)
                                                                     for record, out in zip(records, after_rows))
    after = pooled([{"truth": r["truth"], "settled": r["settled"], "predicted": out}
                    for r, out in zip(records, after_rows)])
    per_client = {}
    for client in HELD_OUT:
        index = [i for i, record in enumerate(records) if record["client"] == client.name]
        before_client = pooled([{"truth": records[i]["truth"], "settled": records[i]["settled"],
                                 "predicted": records[i]["predicted"]} for i in index])
        after_client = pooled([{"truth": records[i]["truth"], "settled": records[i]["settled"],
                                "predicted": after_rows[i]} for i in index])
        per_client[client.name] = {"boards": len(index), "before": before_client, "after": after_client,
                                   "difference": after_client-before_client,
                                   "cells_removed": int(sum(int(records[i]["predicted"].sum()-after_rows[i].sum())
                                                            for i in index)),
                                   "true_cells_removed": int(sum(int((records[i]["predicted"] & ~after_rows[i]
                                                                     & records[i]["truth"]).sum()) for i in index)),
                                   "false_cells_removed": int(sum(int((records[i]["predicted"] & ~after_rows[i]
                                                                      & ~records[i]["truth"]).sum()) for i in index))}
    claims = {
        "no_held_out_client_is_worse": {
            "claim": "every held-out client's pooled per-cell F1 after the rule is at least its own before",
            "verdict": "met" if all(entry["difference"] >= 0.0 for entry in per_client.values()) else "refused",
            "per_client": {name: {"value": entry["difference"], "bar": 0.0, "before": entry["before"],
                                  "after": entry["after"]} for name, entry in per_client.items()}},
        "the_rule_pays_on_the_pool": {
            "claim": "the pooled per-cell F1 after the rule is at least `+0.020` over the shipped `0.455638`",
            "verdict": "met" if after-before >= BAR else "refused",
            "pooled": {"before": before, "after": after, "difference": after-before, "bar": BAR}},
    }
    gate_failed = not all(gates.values())
    checks = [name for name, entry in claims.items() if entry["verdict"] == "met"]
    if gate_failed:
        determination = {"kind": "void", "detail": "an admission gate failed",
                         "failed": [name for name, held in gates.items() if not held]}
    elif len(checks) == len(claims):
        determination = {"kind": "cardinality-pays", "detail": "no client worse and the pool clears the floor"}
    elif "no_held_out_client_is_worse" in checks:
        determination = {"kind": "cardinality-below-floor", "detail": "no client worse, gain under the floor"}
    elif "the_rule_pays_on_the_pool" in checks:
        determination = {"kind": "cardinality-pool-only", "detail": "the pool gains, a client loses"}
    else:
        determination = {"kind": "cardinality-hurts", "detail": "a client loses and the pool does not clear"}

    report = {"experiment": "EXP-173", "git": git_state(), "rule": RULE, "deployable": False,
              "block": {"boards_per_client": arguments.boards, "seed_base": SEED_BASE},
              "totals": {"before": before, "after": after, "difference": after-before},
              "per_client": per_client, "gates": gates, "void": gate_failed, "claims": claims,
              "determination": determination, "seconds": round(time.perf_counter()-started, 3)}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"gates": gates, "determination": determination["kind"], "before": round(before, 6),
                      "after": round(after, 6), "difference": round(after-before, 6),
                      "per_client": {name: round(entry["difference"], 6) for name, entry in per_client.items()},
                      "seconds": report["seconds"]}, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
