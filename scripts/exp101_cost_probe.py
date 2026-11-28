"""EXP-101 pricing probe: what does a per-candidate pixel-agreement decision cost per candidate?

EXP-100's cadence (`runs/exp099-probe-job.json`) priced the read alone. EXP-101 adds one thing to each
candidate: per-cell pixel evidence sampled at that candidate's own cells. This probe times the three terms
separately on real census boards - features, the cached read-out, and the cell evidence - and reports the
projected pass, so the card declares a measured ceiling instead of an assumed one. It scores no board.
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
import exp096_grid_frame as grid  # noqa: E402

BOARDS = 2
CANDIDATES = 64
CEL = (channel._grid(0.2, 0.8, 0.2, 0.8, 3, 3),)


def cell_evidence(pixels, lattice):
    """The per-cell `|z|` of interior grey over the board's own cells: `(200,)`, theme-agnostic."""
    interior = channel._grey(channel._sample(pixels, lattice, CEL[0])).mean(axis=1)
    centre = float(np.median(interior))
    spread = float(np.median(np.abs(interior - centre)))
    return np.abs(interior - centre) / (spread + 1e-9)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "exp101" / "probe.json")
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
    with np.load(ROOT / "runs" / "exp096" / "cache" / "alphabet.npz") as data:
        vectors = np.asarray(data["classes_1535"], dtype=np.float64)[:CANDIDATES]
    net = torch.nn.Sequential(torch.nn.Linear(len(model["mean"]), channel.MLP_HIDDEN),
                              torch.nn.GELU(), torch.nn.Linear(channel.MLP_HIDDEN, 1))
    net.load_state_dict(model["state"])
    net.eval()

    def evaluate(features):
        matrix = np.clip((np.asarray(features, dtype=np.float64) - model["mean"]) / model["scale"],
                         -channel.CLIP, channel.CLIP)
        with torch.no_grad():
            return net(torch.tensor(matrix, dtype=torch.float32))[:, 0].numpy()

    cases = []
    for group in list(read._split_groups("development"))[:BOARDS]:
        for view in (0, 1, 2):
            case = sample_case_v4(group, view, "development", channel.SEED, space=read.SPACE)
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) == channel.CELLS:
                cases.append((case, known))
    assert cases, "no census board was drawn"

    pixels_list = [raster(case.frame.image) for case, _ in cases]
    stages = [base.stage_or_none(pixels) for pixels in pixels_list]
    assert all(stage is not None for stage in stages), "the stage refused a probe board"
    _ = evaluate(channel.rich_features(pixels_list[0], stages[0]))  # warm the read-out path

    feature_seconds = read_seconds = cell_seconds = 0.0
    for pixels, stage in zip(pixels_list, stages):
        for index in range(len(vectors)):
            lattice = grid.class_lattice(stage, vectors[index])
            mark = time.perf_counter()
            features = channel.rich_features(pixels, lattice)
            feature_seconds += time.perf_counter() - mark
            mark = time.perf_counter()
            logits = evaluate(features)
            read_seconds += time.perf_counter() - mark
            mark = time.perf_counter()
            evidence = cell_evidence(pixels, lattice)
            cell_seconds += time.perf_counter() - mark
            assert logits.shape == (channel.CELLS,) and evidence.shape == (channel.CELLS,)
    candidates = len(cases) * len(vectors)
    per = {"features_ms": 1e3 * feature_seconds / candidates,
           "readout_ms": 1e3 * read_seconds / candidates,
           "cell_evidence_ms": 1e3 * cell_seconds / candidates}
    per["total_ms"] = per["features_ms"] + per["readout_ms"] + per["cell_evidence_ms"]
    census_reads = 446 * 1536
    warm_reads = 191 * 1536
    projected = (per["total_ms"] / 1e3) * (census_reads + warm_reads)
    report = {
        "instrument": "exp101-cost-probe", "card": "EXP-101",
        "boards": len(cases), "candidates": len(vectors), "candidates_timed": candidates,
        "refit_seconds": round(refit, 3),
        "per_candidate": {key: round(value, 4) for key, value in per.items()},
        "projected": {"reads": census_reads + warm_reads,
                      "score_seconds": round(projected, 1),
                      "total_seconds": round(projected + refit + 180.0, 1)},
        "comparison": {"exp099_per_candidate_ms": 3.03,
                       "note": "EXP-099 measured 2.828 ms features plus 0.202 ms cached read-out"},
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
