"""Prove the queue and the hold round trip: generate a known scene, read it, draw it.

One run does five things and records all of them:

1. generates a documented synthetic demo whose `latent.json` carries the scene's own
   queue and hold - the ground truth this proof compares against;
2. reads each render through the release read path, with the checkpoint given;
3. compares the document's queue slots and hold, slot by slot, with the scene;
4. draws each document, so a person can see the same slots and the same refusals;
5. writes one report with every row and exits `0` only when every slot agrees.

The comparison is order-sensitive and piece-identity-sensitive. A slot the read
refuses is a mismatch against a scene that shows a piece: the proof is about the
read naming what the image shows, not about what it could have guessed.

    python scripts/verify_panels.py --output runs/panel-proof-r1 \\
        --report runs/panel-proof-r1.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tetris_vision.dataset import generate                      # noqa: E402
from tetris_vision.draw import draw                             # noqa: E402
from tetris_vision.example import resolve_checkpoint             # noqa: E402
from tetris_vision.runtime import ImageParser                    # noqa: E402
from tetris_vision.tool import open_image, read_image            # noqa: E402

SEED = 20261202
COUNT = 3
FAMILIES = ("clean", "no_grid", "independent_previews")


def scene_truth(latent):
    scene = latent["scene"]
    queue = list(scene["queue"]) if scene["queue_present"] else []
    hold = scene["hold"] if scene["hold_present"] else None
    return {"queue": queue, "hold": hold,
            "queue_present": scene["queue_present"], "hold_present": scene["hold_present"]}


def read_slots(state):
    queue = state["queue"]
    items = [(item["status"], item["piece"]) for item in queue["items"]]
    return {"queue": [item[1] for item in items if item[0] == "observed"],
            "queue_slots": items, "queue_visibility": queue["visibility"],
            "queue_end": queue["end_observed"], "hold_status": state["hold"]["status"],
            "hold": state["hold"]["piece"]}


def matches(truth, read):
    """Every visible piece slot agrees, and no refusal stands where a piece is shown."""
    queue_right = [piece for _, piece in read["queue_slots"]] == truth["queue"]
    hold_right = ((read["hold"] == truth["hold"] and read["hold_status"] == "observed")
                  if truth["hold"] else read["hold_status"] in {"empty", "absent"})
    return queue_right, hold_right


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
    with tempfile.TemporaryDirectory() as scratch:
        demo = Path(scratch) / "demo"
        receipt = generate(demo, count=COUNT, seed=SEED, profile="diverse")
        shutil.copytree(demo, args.output / "demo")
        parser_instance = ImageParser.from_checkpoint(resolve_checkpoint(args.checkpoint))
        rows = []
        for sample in sorted((args.output / "demo").iterdir()):
            if not sample.is_dir():
                continue
            truth = scene_truth(json.loads((sample / "latent.json").read_text(encoding="utf-8")))
            document = read_image(parser_instance, open_image(sample / "image.png"))
            read = read_slots(document["state"])
            queue_right, hold_right = matches(truth, read)
            picture = args.output / f"{sample.name}.png"
            draw(document, path=picture)
            rows.append({"sample": sample.name, "truth": truth, "read": read,
                         "queue_slot_match": queue_right, "hold_slot_match": hold_right,
                         "picture": picture.relative_to(args.output).as_posix(),
                         "decision": document["decision"],
                         "queue_abstention": document["abstentions"]["queue_unknown_slots"],
                         "queue_untyped": document["abstentions"]["queue_untyped_slots"],
                         "hold_abstention": document["abstentions"]["hold_status"]})
    queue_exact = sum(row["queue_slot_match"] for row in rows)
    hold_exact = sum(row["hold_slot_match"] for row in rows)
    report = {"check": "queue-hold-round-trip", "checkpoint": str(args.checkpoint),
              "seed": SEED, "count": COUNT, "generator": receipt,
              "rows": len(rows), "queue_slot_exact": f"{queue_exact}/{len(rows)}",
              "hold_slot_exact": f"{hold_exact}/{len(rows)}",
              "status": "passed" if queue_exact == hold_exact == len(rows) else "failed",
              "rule": "every visible queue slot and the hold must match the scene's own queue "
                      "and hold, order and piece identity, with no refusal where a piece is shown",
              "seconds": round(time.perf_counter() - started, 3), "details": rows}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in
                      ("check", "rows", "queue_slot_exact", "hold_slot_exact", "status")}))
    for row in rows:
        print(f"{row['sample']}: truth {row['truth']['queue']} hold {row['truth']['hold']} | "
              f"read {row['read']['queue_slots']} hold {row['read']['hold_status']} "
              f"{row['read']['hold']} | queue {row['queue_slot_match']} hold {row['hold_slot_match']}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
