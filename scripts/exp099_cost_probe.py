"""EXP-099 cost probe: what one candidate read costs, so the card is priced before it is written.

The alphabet EXP-096 measured holds `1,536` rows (identity plus every training target), and EXP-098's
record names the confidence decision over that alphabet as the next step. Before pre-registering it, this
probe times the pieces of one candidate read - the declared features, the committed read-out that rebuilds a
module per call, and a cached-module read-out of the same weights - on one census board, so the card's
ceiling is arithmetic rather than hope. It decides nothing and scores no arm.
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

CANDIDATES = 400
CENSUS_BOARDS = 446
WARM_BOARDS = 191
ALPHABET_ROWS = 1536
POPULATION = ROOT / "runs" / "exp094" / "cache"
ALPHABET = ROOT / "runs" / "exp096" / "cache" / "alphabet.npz"


def say(message):
    print(message, flush=True)


def cached_readout(torch, model):
    """The committed weights in one module, so a read does not rebuild the graph."""
    net = torch.nn.Sequential(torch.nn.Linear(len(model["mean"]), channel.MLP_HIDDEN),
                              torch.nn.GELU(), torch.nn.Linear(channel.MLP_HIDDEN, 1))
    net.load_state_dict(model["state"])
    net.eval()

    def evaluate(features):
        matrix = np.clip((np.asarray(features, dtype=np.float64) - model["mean"]) / model["scale"],
                         -channel.CLIP, channel.CLIP)
        with torch.no_grad():
            return net(torch.tensor(matrix, dtype=torch.float32))[:, 0].numpy()

    return evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "exp099" / "probe.json")
    parser.add_argument("--candidates", type=int, default=CANDIDATES)
    args = parser.parse_args(argv)
    require_bounded_job()

    import torch
    base.single_thread(torch)
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()
    with np.load(POPULATION / "read.npz") as data:
        model = channel.fit_mlp(data["fit_rich"], data["fit_labels"])
    refit = round(time.monotonic() - started, 3)
    say(f"read refit in {refit} s")

    with np.load(ALPHABET) as data:
        classes = np.asarray(data["classes_1535"], dtype=np.float64)
    say(f"alphabet rows: {len(classes)}")

    group = list(read._split_groups("development"))[0]
    case = sample_case_v4(group, 0, "development", channel.SEED, space=read.SPACE)
    prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
    targets_for(case.frame.state, prepared)
    pixels = raster(case.frame.image)
    stage = base.stage_or_none(pixels)
    if stage is None:
        raise SystemExit("the probe board has no stage lattice; nothing is timed")

    lattices = [grid.class_lattice(stage, vector) for vector in classes[:args.candidates]]

    tick = time.monotonic()
    features = [channel.rich_features(pixels, lattice) for lattice in lattices]
    feature_seconds = time.monotonic() - tick

    tick = time.monotonic()
    committed = [channel.apply_mlp(model, values) for values in features]
    committed_seconds = time.monotonic() - tick

    evaluate = cached_readout(torch, model)
    tick = time.monotonic()
    fast = [evaluate(values) for values in features]
    cached_seconds = time.monotonic() - tick

    difference = float(np.max(np.abs(np.array(fast) - np.array(committed))))
    count = len(lattices)
    cadence = {"candidates": count,
               "feature_s_per_read": round(feature_seconds / count, 6),
               "committed_s_per_read": round(committed_seconds / count, 6),
               "cached_s_per_read": round(cached_seconds / count, 6),
               "cached_vs_committed_max_abs": difference,
               "cached_matches_committed": bool(difference < 1e-5)}
    reads = CENSUS_BOARDS * ALPHABET_ROWS + WARM_BOARDS * ALPHABET_ROWS
    projection = {
        "census_reads": CENSUS_BOARDS * ALPHABET_ROWS,
        "warm_reads": WARM_BOARDS * ALPHABET_ROWS,
        "projected_seconds_committed": round(reads * (cadence["feature_s_per_read"]
                                                      + cadence["committed_s_per_read"]), 1),
        "projected_seconds_cached": round(reads * (cadence["feature_s_per_read"]
                                                   + cadence["cached_s_per_read"]), 1),
    }
    payload = {"probe": "exp099-cost", "seed": channel.SEED, "space": read.SPACE,
               "refit_seconds": refit, "cadence": cadence, "projection": projection,
               "alphabet_rows": int(len(classes)),
               "elapsed_seconds": round(time.monotonic() - started, 3)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    say(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
