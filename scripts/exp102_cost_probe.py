"""EXP-102 pricing probe: what does the committed exact support decode cost per board?

Direction B changes the read's output, not the ranking of candidates: the reader's granted-lattice margins
are decoded under EXP-082's support invariant instead of thresholded at zero. That decode is a
broken-profile dynamic program, so this probe times it - and the truth replay that proves it - on real
census boards, together with the two reads the census control needs. It scores no board and claims nothing.
"""
import argparse
import json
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
import exp094_frame_regression as base  # noqa: E402
from exact_decode import decode_exact  # noqa: E402
import exp047_exactness_price as price  # noqa: E402

BOARDS = 3
REPLAY = 12.0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "exp102" / "probe.json")
    args = parser.parse_args(argv)
    require_bounded_job()

    import torch
    base.single_thread(torch)
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()
    with np.load(ROOT / "runs" / "exp094" / "cache" / "read.npz") as data:
        model = channel.fit_mlp(data["fit_rich"], data["fit_labels"])
    refit = time.monotonic() - started

    cases = []
    for group in list(read._split_groups("development"))[:BOARDS]:
        for view in (0, 1, 2):
            case = sample_case_v4(group, view, "development", channel.SEED, space=read.SPACE)
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) == channel.CELLS:
                cases.append((case, target))
    assert cases, "no census board was drawn"

    build_seconds = time.monotonic() - started
    read_seconds = decode_seconds = replay_seconds = 0.0
    supported = decoded_exact = replayed_exact = 0
    for case, target in cases:
        pixels = raster(case.frame.image)
        truth = channel.granted_lattice(case.frame.state)
        known = target["known"].reshape(-1).numpy().astype(bool)
        labels = target["occupied"].reshape(-1).numpy().astype(bool)
        mark = time.perf_counter()
        logits = channel.apply_mlp(model, channel.rich_features(pixels, truth))
        read_seconds += time.perf_counter() - mark
        margin = [float(value) if cell else 0.0 for cell, value in zip(known, logits)]
        supported += int(price.supported(list(labels)))
        mark = time.perf_counter()
        _, board, _, _ = decode_exact(margin)
        decode_seconds += time.perf_counter() - mark
        decoded_exact += int(np.array_equal(np.asarray(board, dtype=bool) & known, labels & known))
        fixed = [REPLAY if (cell and label) else (-REPLAY if cell else 0.0)
                 for cell, label, value in zip(known, labels, margin)]
        mark = time.perf_counter()
        _, replayed, _, _ = decode_exact(fixed)
        replay_seconds += time.perf_counter() - mark
        replayed_exact += int(np.array_equal(np.asarray(replayed, dtype=bool) & known, labels & known))

    boards = len(cases)
    report = {
        "instrument": "exp102-cost-probe", "card": "EXP-102",
        "boards": boards, "refit_seconds": round(refit, 3),
        "population_seconds": round(build_seconds, 3),
        "per_board": {"read_ms": round(1e3 * read_seconds / boards, 2),
                      "decode_ms": round(1e3 * decode_seconds / boards, 1),
                      "replay_ms": round(1e3 * replay_seconds / boards, 1)},
        "probe_truth_supported": f"{supported}/{boards}",
        "probe_decoded_exact": f"{decoded_exact}/{boards}",
        "probe_replay_exact": f"{replayed_exact}/{boards}",
        "projected": {"boards": 446,
                      "decode_seconds": round(decode_seconds / boards * 446, 1),
                      "replay_seconds": round(replay_seconds / boards * 446, 1),
                      "total_seconds": round(refit + build_seconds + (decode_seconds + replay_seconds)
                                             / boards * 446 + 120.0, 1)},
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
