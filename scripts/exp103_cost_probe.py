"""Price EXP-103's fit population: feature extraction and the read fit per board of the training split."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
from pixel_ceiling import raster  # noqa: E402
import reader_trial_read as read  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402

GROUPS = 8
PROJECTED = 768


def features_for(groups):
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    rich, labels, seen = [], [], 0
    for group in groups:
        for view in (0, 1, 2):
            case = sample_case_v4(group, view, "training", channel.SEED, space=read.SPACE)
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != channel.CELLS:
                continue
            pixels = raster(case.frame.image)
            rich.append(channel.rich_features(pixels, channel.granted_lattice(case.frame.state))[known])
            labels.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
            seen += 1
    return np.vstack(rich), np.concatenate(labels), seen


def main():
    import torch
    account = json_path = None
    started = time.monotonic()
    groups = list(read._split_groups("training"))[:GROUPS]
    fit_rich, fit_labels, boards = features_for(groups)
    extraction = time.monotonic() - started
    fit_started = time.monotonic()
    channel.fit_mlp(fit_rich, fit_labels)
    fit_seconds = time.monotonic() - fit_started
    per_board_extraction = extraction / max(1, boards)
    cells = fit_rich.shape[1]
    report = {
        "instrument": "exp103-cost-probe", "groups": GROUPS, "boards": boards,
        "features": int(fit_rich.shape[1]), "cells_per_board": int(cells),
        "extraction_seconds": round(extraction, 3),
        "extraction_seconds_per_board": round(per_board_extraction, 4),
        "fit_seconds": round(fit_seconds, 3),
        "fit_seconds_per_thousand_boards": round(fit_seconds / boards * 1000.0, 2),
        "projected": {
            "boards": PROJECTED,
            "cells": PROJECTED * int(cells),
            "extraction_seconds": round(per_board_extraction * PROJECTED, 1),
            "fit_seconds": round(fit_seconds / boards * PROJECTED, 1),
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    print(f"probe: {boards} boards, extraction {report['extraction_seconds_per_board']} s/board, "
          f"fit {fit_seconds:.1f} s", flush=True)
    print(f"projected {PROJECTED} boards: extraction {report['projected']['extraction_seconds']} s, "
          f"fit {report['projected']['fit_seconds']} s", flush=True)
    out = ROOT / "runs" / "exp103" / "cost-probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("report", out.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    require_bounded_job()
    main()
