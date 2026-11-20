"""Print the admitted v4 population's declaration arithmetic (EXP-015).

Every number here is arithmetic over the committed client pools and the declared group space,
because that is what the card's admission and kill criteria read: training cases, training-drawable
configurations, and whether an admitted development client sits wholly outside the training cell
band.  Nothing is rendered, no model is loaded and no image is written, so this instrument is cheap
by construction and can be run before the bounded gate rather than after it.

Usage:
  .venv/Scripts/python.exe scripts/v4_declaration.py [--json runs/v4-declaration.json]

Exit status is 0 whenever the declaration was computed.  The verdict is the printed ``status``
field (``admitted`` / ``refused``) together with the per-condition booleans and the ``admitted``
flag, so a red declaration is a reading rather than a crash.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tetris_vision import holdout_v4  # noqa: E402
from tetris_vision.clients_v4 import (  # noqa: E402
    DEV_CLIENTS_V4B, TRAIN_CLIENTS_V4B,
)


def declaration():
    from m2_stream_v4 import APPEARANCE_RANGES, BLUR_RATE, CROP_RATE, INK_JITTER

    report = holdout_v4.declaration(TRAIN_CLIENTS_V4B, DEV_CLIENTS_V4B)
    report["format"] = "corpus-v4-declaration/1"
    report["continuous_axes"] = {
        "ranges": {key: list(value) for key, value in APPEARANCE_RANGES.items()},
        "crop_rate": CROP_RATE,
        "blur_rate": BLUR_RATE,
        "ink_jitter": list(INK_JITTER),
        "minimum_distinct_values": holdout_v4.CONTINUOUS_AXIS_MINIMUM,
    }
    report["status"] = "admitted" if report["admitted"] else "refused"
    report["policy"] = (
        "EXP-015 declaration arithmetic: training cases, training-drawable configurations, and "
        "the resolution holdout, computed from committed pools and geometry. No render, no model."
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = declaration()
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "admitted": report["admitted"],
                      "training_cases": report["training_cases"],
                      "training_configs": report["training_configs"],
                      "training_families": report["training_families"],
                      "resolution": report["resolution"]["status"],
                      "out_of_band_clients": report["out_of_band_clients"],
                      "conditions": report["conditions"]}))


if __name__ == "__main__":
    main()
