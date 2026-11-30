"""EXP-107 cause probe: why the translation ladder reaches none of the tail client's boards.

This is a **diagnostic of the scored pass**, not an arm: it runs after `runs/exp107/report-r1.json`
exists, decides nothing, and moves no threshold. It measures, for every census board, the relation
between the stage's basis and the granted one - pitch ratio along `u` and `v`, the angle between the
two axes, and the origin error in cells - and cross-references the scored report's reach so the
statement "no translation candidate is ever exact" can be read against the basis error that caused it.

No read is fitted and no label is used beyond the granted lattice the corpus already carries.
"""
import argparse
import json
import math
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

VIEWS = (0, 1, 2)
CENSUS_GROUPS = 200
BAND_PITCH = 0.006           # EXP-106's declared pitch band, read as the reference scale
BAND_ANGLE = 0.5             # degrees; the sub-cell band's own rotation tolerance
SCORED = ROOT / "runs" / "exp107" / "report-r1.json"


def say(message):
    print(message, flush=True)


def angle_degrees(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return round(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))), 6)


def evaluate(card_commit, output, census_groups, declared_ceiling):
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()
    scored = {}
    if SCORED.is_file():
        for row in json.loads(SCORED.read_text(encoding="utf-8"))["boards"]:
            scored[(row["client"], row["case"])] = row

    rows = []
    for group in list(read._split_groups("development"))[:census_groups]:
        for view in VIEWS:
            case = sample_case_v4(group, view, "development", channel.SEED, space=read.SPACE)
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            if int(target["known"].reshape(-1).numpy().astype(bool).sum()) != channel.CELLS:
                continue
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = base.stage_or_none(pixels)
            if stage is None:
                continue
            unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
            name = case.record.get("sample_id") or case.record.get("name")
            linked = scored.get((case.record.get("client"), name))
            rows.append({
                "client": case.record.get("client"), "case": name,
                "pitch_u": round(float(np.linalg.norm(stage.u) / np.linalg.norm(truth.u)), 6),
                "pitch_v": round(float(np.linalg.norm(stage.v) / np.linalg.norm(truth.v)), 6),
                "angle_u": angle_degrees(stage.u, truth.u),
                "angle_v": angle_degrees(stage.v, truth.v),
                "displacement": round(base.displacement(stage, truth, unit), 6),
                "reach_exact": linked["reach_exact"] if linked else None,
                "stage_exact": linked["c_stage_exact"] if linked else None,
            })
        if len(rows) % 100 < 3:
            say(f"probe {len(rows)} boards at {time.monotonic() - started:.1f} s")

    def summary(group):
        pitch = [max(abs(row["pitch_u"] - 1.0), abs(row["pitch_v"] - 1.0)) for row in group]
        angle = [max(row["angle_u"], row["angle_v"]) for row in group]
        return {
            "boards": len(group),
            "pitch_median": round(float(np.median(pitch)), 6),
            "pitch_p95": round(float(np.percentile(pitch, 95)), 6),
            "pitch_max": round(float(np.max(pitch)), 6),
            "angle_median": round(float(np.median(angle)), 6),
            "angle_p95": round(float(np.percentile(angle, 95)), 6),
            "angle_max": round(float(np.max(angle)), 6),
            "within_pitch_band": sum(1 for value in pitch if value <= BAND_PITCH),
            "within_angle_band": sum(1 for value in angle if value <= BAND_ANGLE),
            "within_both": sum(1 for row, p, a in zip(group, pitch, angle)
                               if p <= BAND_PITCH and a <= BAND_ANGLE),
            "translation_only_boards": sum(1 for row, p, a in zip(group, pitch, angle)
                                           if p <= BAND_PITCH and a <= BAND_ANGLE),
            "reach_exact": sum(1 for row in group if row["reach_exact"]),
            "reach_exact_within_basis_band": sum(1 for row, p, a in zip(group, pitch, angle)
                                                 if p <= BAND_PITCH and a <= BAND_ANGLE
                                                 and row["reach_exact"]),
        }

    clients = sorted({row["client"] for row in rows})
    report = {
        "instrument": "exp107-cause-probe", "card": "EXP-107", "card_commit": card_commit,
        "scored_report": SCORED.as_posix(), "linked": bool(scored),
        "declared": {"census_groups": census_groups, "censused_boards": len(rows),
                     "band_pitch": BAND_PITCH, "band_angle_degrees": BAND_ANGLE,
                     "note": "diagnostic only; no arm, no fit, no threshold"},
        "by_client": {client: summary([row for row in rows if row["client"] == client])
                      for client in clients},
        "boards": rows,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= declared_ceiling),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for client in clients:
        entry = report["by_client"][client]
        say(f"{client}: pitch median {entry['pitch_median']:.6f} p95 {entry['pitch_p95']:.6f}, "
            f"angle median {entry['angle_median']:.4f} deg, within band {entry['within_both']} of "
            f"{entry['boards']}, reach {entry['reach_exact']}")
    say(f"report {path.as_posix()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--card-commit", default="")
    parser.add_argument("--census-groups", type=int, default=CENSUS_GROUPS)
    parser.add_argument("--declared-ceiling", type=int, default=900)
    args = parser.parse_args()
    require_bounded_job()
    evaluate(args.card_commit, args.output, args.census_groups, args.declared_ceiling)


if __name__ == "__main__":
    main()
