"""Measure the neutral gray hold bars that the frozen labels split on (V-489).

Six committed frames carry a solid pale-gray four-cell horizontal bar in the hold panel.
The committed labels call the bar `empty` in four frames and a held `I` in two frames.
This instrument records, for each frame, the bar's pixel box (read from the image), its
size, mean RGB, standard deviation and grayscale statistics, and the pairwise normalised
correlation of the grayscale bars resampled to 160 x 40.  It supports the recorded finding
that no generic colour or size threshold separates the empty placeholder from a
cooldown-held `I`; it is a diagnostic instrument only and is not on the inference path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("data/real-clean-benchmark/independent-r2-expected.json", "20261013_211305",
     (69, 162, 215, 199)),
    ("data/real-clean-benchmark/video-varied-r1-expected.json", "Nzm3tagr68s_t067.00",
     (451, 183, 531, 204)),
    ("data/real-clean-benchmark/video-varied-r1-expected.json", "Wi_vR69GveQ_t073.00",
     (455, 405, 559, 430)),
    ("data/real-clean-benchmark/video-varied-r1-expected.json", "cgOp7-Mty34_t259.00",
     (231, 179, 323, 201)),
    ("data/real-clean-benchmark/video-varied-r1-expected.json", "yuBlGORFLmo_t242.00_L",
     (163, 173, 320, 213)),
    ("data/real-clean-benchmark/video-match-r3-expected.json", "b250_L",
     (209, 194, 292, 215)),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resample(gray: np.ndarray) -> np.ndarray:
    image = Image.fromarray(gray.astype(np.float32))
    return np.asarray(image.resize((160, 40), Image.BILINEAR), dtype=float)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=None)
    arguments = parser.parse_args(argv)

    summary = {"format": "gray-hold-bars-1",
               "method": ("bar boxes read from the committed images; statistics over each full bar box; "
                          "correlations over zero-mean grayscale bars resampled bilinearly to 160 x 40"),
               "frames": {}, "pairwise_correlation": []}
    patches = {}
    for fixture, sample_id, box in CASES:
        data = json.loads((ROOT / fixture).read_text(encoding="utf-8"))
        frame = next(row for row in data["frames"] if row["sample_id"] == sample_id)
        image_path = ROOT / data["image_root"] / frame["image"]
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=float)
        x0, y0, x1, y1 = box
        patch = image[y0:y1, x0:x1]
        gray = patch.mean(axis=2)
        patches[sample_id] = resample(gray)
        summary["frames"][sample_id] = {
            "fixture": fixture,
            "image": f"{data['image_root']}/{frame['image']}",
            "image_sha256": sha256(image_path),
            "expected_hold": frame.get("hold"),
            "bar_box_xyxy": list(box),
            "bar_size_wh": [x1 - x0, y1 - y0],
            "mean_rgb": [round(float(value), 2) for value in patch.reshape(-1, 3).mean(axis=0)],
            "std_rgb": round(float(patch.std()), 2),
            "gray_mean": round(float(gray.mean()), 2),
            "gray_std": round(float(gray.std()), 2),
            "gray_min": int(gray.min()),
            "gray_max": int(gray.max()),
        }
    ids = list(patches)
    for index, first in enumerate(ids):
        for second in ids[index + 1:]:
            left = patches[first] - patches[first].mean()
            right = patches[second] - patches[second].mean()
            correlation = float((left * right).sum()
                                / np.sqrt((left * left).sum() * (right * right).sum()))
            summary["pairwise_correlation"].append({
                "a": first, "b": second,
                "labels": [summary["frames"][first]["expected_hold"],
                           summary["frames"][second]["expected_hold"]],
                "correlation": round(correlation, 3),
            })
    by_label = {}
    for entry in summary["frames"].values():
        label = entry["expected_hold"]
        group = by_label.setdefault(label, {"frames": 0, "gray_mean": [], "bar_size_wh": []})
        group["frames"] += 1
        group["gray_mean"].append(entry["gray_mean"])
        group["bar_size_wh"].append(entry["bar_size_wh"])
    summary["by_label"] = {
        label: {"frames": group["frames"],
                "gray_mean_range": [min(group["gray_mean"]), max(group["gray_mean"])],
                "bar_size_wh": group["bar_size_wh"]}
        for label, group in by_label.items()
    }
    summary["correlation_range"] = [
        min(row["correlation"] for row in summary["pairwise_correlation"]),
        max(row["correlation"] for row in summary["pairwise_correlation"]),
    ]
    if arguments.report is not None:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
