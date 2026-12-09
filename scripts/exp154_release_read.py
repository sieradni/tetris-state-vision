"""EXP-154: what does the released read settle, on the record's own held-out block?

The release surface is the read tool (`tetris_vision.tool.read_image`), and no receipt scores its own
document. Every published read figure is an instrument arm - the occupancy head at a granted or predicted
frame (`runtime.occupancy_at_frame`), a refit, a label-free map - and READ_TOOL says in as many words that
the tool makes no accuracy claim. This card scores the document the tool produces, on the `120` held-out
boards the read-side cards already fix, for two artifacts: the wheel's packaged `example-checkpoint` and
the record's own frozen `m20-two-path-control-r1` head whose `0.455638` every read-side card quotes.

The second artifact is the reproduction control: if the tool's document path carries the same head as the
instrument path, it reads the instrument's own figure. Nothing here refits, retrains, thresholds, chooses
a frame or moves a bar. Both artifacts are read at their own predicted frame, one thread, as a caller runs
them.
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
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser
from tetris_vision.tool import REVIEW_DENOMINATORS, exit_code, read_image, slot_refused
from exp135_head_at_frame import ARCHETYPE_ORDER, truth_grid

HELD_OUT = tuple(client for client in REAL_MATCH_CLIENTS_V4 if client.held_out)
BOARDS = 40
SEED_BASE = 700000
MARGIN = 0.020
ARTIFACTS = (("example", ROOT / "src/tetris_vision/example-checkpoint"),
             ("m20-two-path-control-r1", ROOT / "runs/attempts/m20-two-path-gate/m20-two-path-control-r1/checkpoint"))
# EXP-135/EXP-142/EXP-143 measure this same head at its own frame on these boards through
# `runtime.occupancy_at_frame`. The tool's document on the same artifact and block must reproduce it.
INSTRUMENT_OWN_FRAME = 0.4556379977009091
BAR = {
    "margin": MARGIN,
    "boards_per_client": BOARDS,
    "seed_rule": ("700000 + client_index*1000 + index for the held-out clients, the same block"
                  " EXP-143/144/145 draw"),
    "artifacts": [name for name, _ in ARTIFACTS],
    "instrument_own_frame": INSTRUMENT_OWN_FRAME,
    "refusal_rule": ("a refused cell is counted as a failure in both directions: a miss where the truth"
                     " is occupied and a false positive where the truth is empty, so no refused cell is"
                     " ever a true positive or a true negative (CORE_GOALS goal 6)"),
    "claims": {
        "document_matches_the_instrument": {"artifact": "m20-two-path-control-r1",
                                            "lower": INSTRUMENT_OWN_FRAME-MARGIN,
                                            "upper": INSTRUMENT_OWN_FRAME+MARGIN,
                                            "statistic": "pooled per-cell F1, refusals counted as failures"},
        "queue_and_hold_are_refused": {"artifacts": [name for name, _ in ARTIFACTS],
                                       "settled_queue_slots": 0, "hold_settled_boards": 0},
    },
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def grid(document):
    """The document's own occupancy: `True`, `False`, or `None` where the read refused the cell."""
    return [[cell["occupied"] for cell in row] for row in document["state"]["board"]["rows"]]


def score(truth, settled, predicted):
    """F1 in which a refused cell is a failure in both directions.

    A refused occupied cell is a miss; a refused empty cell is a false positive. So no refused cell is
    ever a true positive or a true negative, which is the release gate's abstention rule.
    """
    hits = int((truth & settled & predicted).sum())
    positives = int((settled & predicted).sum() + (~settled & ~truth).sum())
    precision = hits/positives if positives else 0.0
    recall = hits/int(truth.sum()) if truth.sum() else 1.0
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0


def pooled(records):
    settled = np.stack([record["settled"] for record in records])
    predicted = np.stack([record["predicted"] for record in records])
    truth = np.stack([record["truth"] for record in records])
    return score(truth, settled, predicted)


def review_rows(document):
    return [row["abstention"] for row in document["review"]["unresolved"]]


def read_artifact(name, path, boards):
    read = ImageParser.from_checkpoint(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    records = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(boards):
            seed = SEED_BASE+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            document = read_image(read, drawn.image, threads=1)
            rows = grid(document)
            records.append({
                "artifact": name, "client": client.name, "seed": seed, "document": document,
                "truth": truth_grid(drawn.state),
                "settled": np.array([[cell is not None for cell in row] for row in rows]),
                "predicted": np.array([[bool(cell) for cell in row] for row in rows]),
                "types": [[cell.semantic for cell in row] for row in drawn.state.board.rows],
                "semantic": [[cell["semantic"] for cell in row] for row in document["state"]["board"]["rows"]],
                "queue": {"visibility": drawn.state.queue.visibility,
                          "pieces": [item.piece for item in drawn.state.queue.items]},
                "hold": {"status": drawn.state.hold.status, "piece": drawn.state.hold.piece}})
        print(f"  {name}: {client.name} {boards} boards", flush=True)
    return {"name": name, "path": path.as_posix(), "model_id": manifest["weights_sha256"],
            "packaged": name == "example", "records": records}


def summarize(artifact):
    cells = []
    for record in artifact["records"]:
        document = record["document"]
        abstentions = document["abstentions"]
        own_queue, own_hold = document["state"]["queue"], document["state"]["hold"]
        cells.append({
            "client": record["client"], "seed": record["seed"],
            "f1": score(record["truth"], record["settled"], record["predicted"]),
            "exact": bool(record["settled"].all() and (record["predicted"] == record["truth"]).all()),
            "settled_cells": int(record["settled"].sum()),
            "unknown_cells": int(abstentions["unknown_board_cells"]),
            "hidden_cells": int(abstentions["hidden_board_cells"]),
            "queue_visibility": abstentions["queue_visibility"],
            "queue_reported_slots": int(abstentions["queue_reported_slots"]),
            "queue_unknown_slots": int(abstentions["queue_unknown_slots"]),
            "hold_status": abstentions["hold_status"],
            "queue_exact": bool(own_queue["visibility"] == record["queue"]["visibility"]
                                and [item["piece"] for item in own_queue["items"]]
                                == record["queue"]["pieces"]),
            "hold_exact": bool(own_hold["status"] == record["hold"]["status"]
                               and own_hold["piece"] == record["hold"]["piece"]),
            "queue_truth": record["queue"], "hold_truth": record["hold"]})
    typed_scored = typed_correct = 0
    for record in artifact["records"]:
        for r, row in enumerate(record["semantic"]):
            for c, value in enumerate(row):
                if value is None or not record["truth"][r, c]:
                    continue
                typed_scored += 1
                typed_correct += value == record["types"][r][c]
    clients = [client.name for client in HELD_OUT]
    figure = pooled(artifact["records"])
    quantised = {name: sum(1 for entry in cells if entry["client"] == name) for name in clients}
    return {"model_id": artifact["model_id"], "packaged": artifact["packaged"],
            "boards": len(cells),
            "pooled_f1_refusals_as_failures": figure,
            "board_median": float(np.median([entry["f1"] for entry in cells])),
            "client_median": {name: float(np.median([entry["f1"] for entry in cells
                                                     if entry["client"] == name])) for name in clients},
            "client_boards": quantised,
            "exact_boards": sum(1 for entry in cells if entry["exact"]),
            "settled_cells": sum(entry["settled_cells"] for entry in cells),
            "unknown_cells": sum(entry["unknown_cells"] for entry in cells),
            "hidden_cells": sum(entry["hidden_cells"] for entry in cells),
            "typed_cells_scored": typed_scored, "typed_cells_correct": typed_correct,
            "queue_visibility_settled_boards": sum(1 for entry in cells
                                                   if entry["queue_visibility"] == "visible"),
            "queue_reported_slots": sum(entry["queue_reported_slots"] for entry in cells),
            "queue_settled_slots": sum(entry["queue_reported_slots"]-entry["queue_unknown_slots"]
                                       for entry in cells),
            "queue_truth_slots": sum(len(entry["queue_truth"]["pieces"]) for entry in cells),
            "queue_exact_boards": sum(1 for entry in cells if entry["queue_exact"]),
            # settled, not merely equal to the truth: a truth status of `unknown` matched by the read's
            # `unknown` is an exact match and not a read, so the two counts are reported apart.
            "hold_settled_boards": sum(1 for entry in cells if not slot_refused(entry["hold_status"])),
            "hold_exact_boards": sum(1 for entry in cells if entry["hold_exact"]),
            "all_three_exact_boards": sum(1 for entry in cells
                                          if entry["exact"] and entry["queue_exact"] and entry["hold_exact"]),
            "records": cells}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--only", choices=[name for name, _ in ARTIFACTS])
    parser.add_argument("--output", type=Path, default=ROOT / "docs/exp154-release-read.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.output.exists() and not arguments.overwrite_existing:
        raise SystemExit(f"refusing to replace {arguments.output}: a card report is written once")

    started = time.perf_counter()
    artifacts = [read_artifact(name, path, arguments.boards) for name, path in ARTIFACTS
                 if arguments.only in (None, name)]
    summaries = {artifact["name"]: summarize(artifact) for artifact in artifacts}
    control = summaries["m20-two-path-control-r1"]["pooled_f1_refusals_as_failures"]
    gates = {
        "every_artifact_loads": bool(all(summary["model_id"] for summary in summaries.values())),
        "population_is_the_declared_block": bool(all(
            summary["boards"] == arguments.boards*len(HELD_OUT)
            and all(count == arguments.boards for count in summary["client_boards"].values())
            for summary in summaries.values())),
        "every_document_is_a_review_request": bool(all(
            record["document"]["decision"] == "needs_review" and exit_code(record["document"]) == 0
            for artifact in artifacts for record in artifact["records"])),
        "abstentions_are_the_documents_own": bool(all(
            record["document"]["abstentions"]["unknown_board_cells"]
            == sum(cell is None for row in grid(record["document"]) for cell in row)
            # the document builds `review` from its own abstentions, so a refused slot must be listed and a
            # denominator must not be: `board_cells` and `queue_reported_slots` count slots, not refusals.
            and set(review_rows(record["document"]))
            == {name for name, value in record["document"]["abstentions"].items()
                if name not in REVIEW_DENOMINATORS and slot_refused(value)}
            for artifact in artifacts for record in artifact["records"])),
    }
    claims = {
        "document_matches_the_instrument": {
            "artifact": "m20-two-path-control-r1", "statistic": control,
            "lower": INSTRUMENT_OWN_FRAME-MARGIN, "upper": INSTRUMENT_OWN_FRAME+MARGIN,
            "met": bool(INSTRUMENT_OWN_FRAME-MARGIN <= control <= INSTRUMENT_OWN_FRAME+MARGIN)},
        "queue_and_hold_are_refused": {
            "settled_queue_slots": {name: summary["queue_settled_slots"]
                                    for name, summary in summaries.items()},
            "hold_settled_boards": {name: summary["hold_settled_boards"]
                                    for name, summary in summaries.items()},
            "met": bool(all(summary["queue_settled_slots"] == 0 and summary["hold_settled_boards"] == 0
                            for summary in summaries.values()))},
    }
    void = not all(gates.values())
    report = {
        "card": "EXP-154",
        "question": ("what does the released read settle, and what does it refuse, on the `120` held-out"
                     " boards the read-side cards fix?"),
        "bar": BAR,
        "population": {"clients": [client.name for client in HELD_OUT], "boards_per_client": arguments.boards,
                       "boards": arguments.boards*len(HELD_OUT), "seed_rule": BAR["seed_rule"],
                       "frame": "each artifact's own predicted frame", "threads": 1,
                       "artifacts": [{"name": artifact["name"], "path": artifact["path"],
                                      "model_id": artifact["model_id"]} for artifact in artifacts]},
        "gates": gates,
        "board": {name: {key: value for key, value in summary.items() if key != "records"}
                  for name, summary in summaries.items()},
        "claims": claims,
        "verdicts": {name: ("void" if void else ("met" if claim["met"] else "refused"))
                     for name, claim in claims.items()},
        "void": bool(void),
        "verdict": "void" if void else "release-read-scored",
        "deployable": False,
        "records": {name: summary["records"] for name, summary in summaries.items()},
        "seconds": round(time.perf_counter()-started, 3),
        "git": git_state(),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"], "gates": gates, "claims": report["verdicts"],
                      "board": {name: {"f1": summary["pooled_f1_refusals_as_failures"],
                                       "exact": summary["exact_boards"],
                                       "typed": [summary["typed_cells_correct"], summary["typed_cells_scored"]],
                                       "queue_slots": summary["queue_settled_slots"],
                                       "hold_settled": summary["hold_settled_boards"]}
                                for name, summary in summaries.items()},
                      "seconds": report["seconds"]}, indent=2))
    return 0 if not void else 1


if __name__ == "__main__":
    raise SystemExit(main())
