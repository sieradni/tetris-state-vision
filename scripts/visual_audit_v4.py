"""Run the per-image usability checks over the fixed v4 evaluation slice.

The corpus audit proves the world and labels.  This audit proves the raster is usable: text
survives the capture resize, chrome stays out of the well, pieces and ghosts contrast with the
actual board fill, and the active piece separates from settled cells.  It is intentionally a
separate, streamed pass over the 500 fixed evaluation cases.

Usage (inside run_bounded.py):
    python scripts/visual_audit_v4.py --output runs/corpus-v4-visual-r1.json \
        --summary docs/corpus-v4-visual.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from m2_stream_v4 import EVAL_CASES_PER_CLIENT, EVAL_SEED, evaluation_cases_v4, sample_case_v4  # noqa: E402
from tetris_vision.clients_v4 import ALL_CLIENTS_V4  # noqa: E402
from tetris_vision.play import Placement, World  # noqa: E402
from tetris_vision.visual_v4 import (  # noqa: E402
    MIN_CONTRAST, MIN_TEXT_PX, check_rendered_v4,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--per-client", type=int, default=EVAL_CASES_PER_CLIENT)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    if not 1 <= args.per_client <= 256:
        raise SystemExit("--per-client must be 1..256")

    rows = evaluation_cases_v4(args.seed, args.per_client)
    defects = []
    metrics = defaultdict(list)
    per_client = defaultdict(lambda: {"cases": 0, "passed": 0, "defects": []})
    for index, row in enumerate(rows):
        case = sample_case_v4(row["group_index"], row["view"], row["split"], row["seed"])
        client = next(item for item in ALL_CLIENTS_V4 if item.name == row["client"])
        raw = case.record["world"]
        world = World(tuple(tuple(line) for line in raw["locked"]),
                      Placement(*raw["active"]), Placement(*raw["ghost"]),
                      tuple(raw["queue"]), raw["hold"], case.record["archetype"], raw["stats"])
        check = check_rendered_v4(case.frame, client, world,
                                  sample_id=case.record["sample_id"])
        entry = per_client[client.name]
        entry["cases"] += 1
        entry["passed"] += int(check["passed"])
        if not check["passed"]:
            entry["defects"].extend(check["defects"])
            defects.append({
                "sample_id": case.record["sample_id"], "client": client.name,
                "split": row["split"], "defects": check["defects"],
                "metrics": check["metrics"],
            })
        for key in ("min_text_px", "min_piece_contrast", "min_ghost_contrast",
                    "min_active_separation"):
            value = check["metrics"].get(key)
            if value is not None:
                metrics[key].append(value)
        if (index + 1) % 50 == 0:
            print(json.dumps({"checked": index + 1, "total": len(rows),
                              "defects": len(defects)}))
    summary_metrics = {key: (min(values) if values else None)
                       for key, values in metrics.items()}
    report = {
        "format": "corpus-visual-audit-v4/1",
        "corpus": "v4",
        "seed": args.seed,
        "per_client": args.per_client,
        "cases": len(rows),
        "clients": sorted(per_client),
        "thresholds": {"min_text_px": MIN_TEXT_PX, "min_contrast": MIN_CONTRAST},
        "metrics": summary_metrics,
        "per_client": dict(sorted(per_client.items())),
        "defects": defects,
        "verdict": "visual-valid" if not defects else "visual-invalid",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.summary:
        summary = {
            "format": report["format"], "corpus": report["corpus"],
            "seed": report["seed"], "per_client": report["per_client"],
            "cases": report["cases"], "clients": len(report["clients"]),
            "thresholds": report["thresholds"], "metrics": report["metrics"],
            "defect_count": len(defects), "verdict": report["verdict"],
            "source_report": Path(args.output).as_posix(),
            "source_receipt": Path(args.receipt).as_posix() if args.receipt else None,
        }
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"summary": str(args.summary)}))
    print(json.dumps({"status": "passed" if not defects else "failed",
                      "verdict": report["verdict"], "cases": len(rows),
                      "defects": len(defects), "metrics": summary_metrics}))
    if defects:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
