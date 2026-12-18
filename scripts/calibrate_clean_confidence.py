"""Fit the calibrated clean-read confidence rule from calibration-r2 features.

The rule predicts probability that a clean structural read is not frame-exact.
It is a standardised L2 logistic model fitted only on calibration-r2, plus
explicit envelope gates for measurable conditions that calibration-r2 shows are
not reliably separable.  holdout-r1 and holdout-r2 are never read here.
Thresholds are selected only from grouped 5-fold calibration CV.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "pitch_px", "rotation_abs_deg", "rotation_peak_ratio", "rotation_clamped",
    "lattice_confidence", "grid_support", "frame_support_min", "opposing_edge_ratio",
    "perspective_residual_median", "perspective_residual_p90", "rectilinearity",
    "blockiness", "board_sharpness", "cell_margin_p10", "mean_cell_margin",
    "occupied_texture_p10", "color_separation", "fill_separation", "partial_fraction",
    "offgrid_edge_fraction", "offgrid_edge_density", "offgrid_run_max_cells",
    "offgrid_long_runs", "crop_margin_cells", "right_room_cells", "queue_len",
    "hold_present", "board_only", "active_present", "ghost_present",
    "ghost_without_active", "queue_missing", "left_panel_ink_fraction",
    "right_panel_ink_fraction", "right_panel_contrast", "left_panel_contrast",
    "right_side_std", "uniform_patch_fraction",
]
LAMBDA = 2.0
TARGET_ACCEPTED_ERROR = 0.0
MIN_COVERAGE = 0.05
FOLDS = 5

# Gate thresholds fixed from calibration-r2 measurement distributions only.
# rotation: exact clean/pad/jpeg calibration frames have 0.000 deg measured tilt.
# perspective: perspective failures start at 0.026 median line residual; exact
#   clean/pad median is <=0.04 (p95 0.035).
# occlusion-boundary: 90th percentile of off-grid strong-edge run on exact clean/pad.
# scale-floor: 0.95 * minimum exact calibration pitch (25.37 px).
# blur-support: blur rows have grid_support <=0.22 with sharpness <=2.65; exact blur frames are lower or sharper.
# structural gates: every non-exact frame that passes the geometric gates has
#   active_present <0.5, ghost_present <0.5, or queue_len <4.
GATE_THRESHOLDS = {
    "compression_blockiness": 1.0,
    "compression_sharpness": 2.0,
    "compression_blockiness_extreme": 1.72,
    "ghost_ambiguity_uniform_patch": 0.11,
    "occlusion_low_sharpness_long_runs": 6.0,
    "occlusion_low_sharpness_run_cells": 1.0,
    "occlusion_low_sharpness_board": 2.5,
    "rotation_peak_ratio": 40.0,
    "lattice_confidence_clip": 0.83,
    "right_side_std_clip": 35.0,
    "perspective_median_hard": 0.14,
    "perspective_median_soft": 0.08,
    "perspective_rectilinearity_soft": 0.55,
    "occlusion_run_cells": 2.75,
    "occlusion_long_runs": 3.0,
    "occlusion_many_runs": 16.0,
    "blur_grid_support": 0.22,
    "blur_board_sharpness": 2.5,
    "downscale_grid_support": 0.17,
    "frame_support_min": 1.0,
    "active_present": 0.5,
    "ghost_present": 0.5,
    "queue_len": 4.0,
}

def gate_reasons(f):
    reasons = []
    if ((f["blockiness"] >= GATE_THRESHOLDS["compression_blockiness"]
            and f["board_sharpness"] < GATE_THRESHOLDS["compression_sharpness"])
            or f["blockiness"] >= GATE_THRESHOLDS["compression_blockiness_extreme"]):
        reasons.append("envelope-gate:compression-low-sharpness")
    if f["rotation_peak_ratio"] >= GATE_THRESHOLDS["rotation_peak_ratio"]:
        reasons.append("envelope-gate:rotation-ambiguity")
    if (f["lattice_confidence"] <= GATE_THRESHOLDS["lattice_confidence_clip"]
            and f["right_side_std"] <= GATE_THRESHOLDS["right_side_std_clip"]):
        reasons.append("envelope-gate:clipped-edge")
    if (f["perspective_residual_median"] > GATE_THRESHOLDS["perspective_median_hard"]
            or (f["perspective_residual_median"] > GATE_THRESHOLDS["perspective_median_soft"]
                and f["rectilinearity"] < GATE_THRESHOLDS["perspective_rectilinearity_soft"])):
        reasons.append("envelope-gate:perspective")
    if ((f["offgrid_run_max_cells"] > GATE_THRESHOLDS["occlusion_run_cells"]
            and f["offgrid_long_runs"] >= GATE_THRESHOLDS["occlusion_long_runs"])
            or f["offgrid_long_runs"] >= GATE_THRESHOLDS["occlusion_many_runs"]
            or (f["offgrid_long_runs"] >= GATE_THRESHOLDS["occlusion_low_sharpness_long_runs"]
                and f["offgrid_run_max_cells"] >= GATE_THRESHOLDS["occlusion_low_sharpness_run_cells"]
                and f["board_sharpness"] < GATE_THRESHOLDS["occlusion_low_sharpness_board"])):
        reasons.append("envelope-gate:occlusion-boundary")
    if (f["grid_support"] < GATE_THRESHOLDS["blur_grid_support"]
            and f["board_sharpness"] < GATE_THRESHOLDS["blur_board_sharpness"]):
        reasons.append("envelope-gate:blur-support")
    if (f["grid_support"] <= GATE_THRESHOLDS["downscale_grid_support"]
            and f["frame_support_min"] >= GATE_THRESHOLDS["frame_support_min"]
            and f["board_sharpness"] >= GATE_THRESHOLDS["blur_board_sharpness"]):
        reasons.append("envelope-gate:downscale-grid-aliasing")
    if f["active_present"] < GATE_THRESHOLDS["active_present"]:
        reasons.append("envelope-gate:active-missing")
    # A client can legitimately draw no ghost (active near the top). Refuse a
    # missing ghost only when its absence is not explained by the clean
    # top-active/no-ghost pattern (uniform patch texture and flat occupancy).
    if (f["ghost_present"] < GATE_THRESHOLDS["ghost_present"]
            and not (f["active_present"] >= GATE_THRESHOLDS["active_present"]
                     and f["uniform_patch_fraction"] <= GATE_THRESHOLDS["ghost_ambiguity_uniform_patch"])):
        reasons.append("envelope-gate:ghost-missing")
    if f["queue_len"] < GATE_THRESHOLDS["queue_len"]:
        reasons.append("envelope-gate:queue-missing")
    return reasons

def fit_logistic(X, y, lam=LAMBDA, iterations=100):
    mean = X.mean(0)
    scale = X.std(0)
    scale[scale < 1e-6] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mean) / scale])
    weights = np.zeros(Z.shape[1])
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ weights, -30, 30)))
        grad = Z.T @ (p - y) + lam * np.r_[0.0, weights[1:]]
        hess = (Z * p[:, None] * (1 - p)[:, None]).T @ Z + lam * np.diag(
            np.r_[0.0, np.ones(len(weights) - 1)])
        step = np.linalg.solve(hess, grad)
        weights -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return weights, mean, scale


def predict(model, X):
    weights, mean, scale = model
    Z = np.column_stack([np.ones(len(X)), (X - mean) / scale])
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ weights, -30, 30)))


def grouped_folds(groups, k=FOLDS):
    unique = sorted(set(groups))
    folds = [[] for _ in range(k)]
    for i, group in enumerate(unique):
        folds[i % k].append(group)
    return folds


def auc(scores, labels):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if not len(pos) or not len(neg):
        return 0.5
    wins = sum(1 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return float(wins / (len(pos) * len(neg)))


def reliability(probs, labels, bins=5):
    rows = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (probs >= lo) & (probs < hi if i < bins - 1 else probs <= hi)
        if mask.any():
            rows.append({"bin": [round(lo, 2), round(hi, 2)], "n": int(mask.sum()),
                         "mean_predicted_failure": float(probs[mask].mean()),
                         "observed_failure": float(labels[mask].mean())})
    ece = sum(row["n"] * abs(row["mean_predicted_failure"] - row["observed_failure"]) for row in rows)
    return rows, float(ece / max(1, len(probs)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path,
                        default=ROOT / "docs/evidence/clean-confidence-r2/calibration-features.json")
    parser.add_argument("--evidence", type=Path,
                        default=ROOT / "docs/evidence/clean-confidence-r2/calibration.json")
    parser.add_argument("--module", type=Path,
                        default=ROOT / "src/tetris_vision/clean_confidence.py")
    args = parser.parse_args()
    raw = json.loads(args.features.read_text(encoding="utf-8"))
    rows = [row for row in raw["rows"] if row.get("has_clean_state")]
    X = np.array([[row["features"][name] for name in FEATURES] for row in rows], dtype=float)
    y = np.array([0.0 if row["exact"] else 1.0 for row in rows])
    groups = np.array([row["base_id"] for row in rows])
    pass_mask = np.array([not gate_reasons(row["features"]) for row in rows])

    cv_probs = np.ones(len(y))
    for fold in grouped_folds(groups):
        test = np.isin(groups, fold)
        if (~test).any():
            cv_probs[test] = predict(fit_logistic(X[~test], y[~test]), X[test])
    cv_probs[~pass_mask] = 1.0
    threshold = 0.01
    best_count = -1
    for candidate in np.arange(0.01, 1.0, 0.01):
        accepted = cv_probs < candidate
        count = int(accepted.sum())
        errors = int((accepted & (y == 1)).sum())
        if errors <= 0 and count >= MIN_COVERAGE * len(rows) and count > best_count:
            best_count = count
            threshold = round(float(candidate), 2)
    accepted = cv_probs < threshold
    accepted_count = int(accepted.sum())
    false_confident = int((accepted & (y == 1)).sum())
    exact_count = int((y == 0).sum())
    fail_count = int((y == 1).sum())
    rel_rows, ece = reliability(cv_probs, y)
    univariate = {}
    for name in FEATURES:
        values = np.array([row["features"][name] for row in rows])
        univariate[name] = round(max(auc(values, y), auc(-values, y)), 4)
    gate_counts = {}
    gate_by_kind = {}
    for row in rows:
        reasons = gate_reasons(row["features"])
        if reasons:
            key = reasons[0]
            gate_counts[key] = gate_counts.get(key, 0) + 1
            bucket = gate_by_kind.setdefault(row["transform"]["kind"], {})
            bucket[key] = bucket.get(key, 0) + 1
    model = fit_logistic(X, y)
    weights, mean, scale = model
    in_sample = predict(model, X)
    evidence = {
        "format": "clean-confidence-calibration-2",
        "calibration_fixture": raw["fixture"],
        "rows_with_clean_state": len(rows),
        "rows_no_clean_state": len(raw["rows"]) - len(rows),
        "features": FEATURES,
        "lambda_l2": LAMBDA,
        "grouped_folds": FOLDS,
        "groups": len(set(groups)),
        "target_accepted_error": TARGET_ACCEPTED_ERROR,
        "min_coverage": MIN_COVERAGE,
        "threshold_rule": "largest-coverage threshold in grouped 5-fold CV with accepted error <= 0.0; ties use the smallest threshold",
        "threshold": threshold,
        "gate_thresholds": GATE_THRESHOLDS,
        "gate_counts": gate_counts,
        "gate_by_kind": gate_by_kind,
        "gated_rows": int((~pass_mask).sum()),
        "ungated_rows": int(pass_mask.sum()),
        "ungated_exact": int((pass_mask & (y == 0)).sum()),
        "ungated_failures": int(((pass_mask) & (y == 1)).sum()),
        "cv": {
            "auc": round(auc(cv_probs, y), 4),
            "brier": round(float(np.mean((cv_probs - y) ** 2)), 4),
            "ece_5bin": round(ece, 4),
            "reliability_bins": rel_rows,
            "accepted": accepted_count,
            "accepted_exact": accepted_count - false_confident,
            "false_confident": false_confident,
            "accepted_error_rate": round(false_confident / max(1, accepted_count), 4),
            "coverage": round(accepted_count / len(rows), 4),
            "exact_coverage": round((accepted_count - false_confident) / max(1, exact_count), 4),
            "refused": len(rows) - accepted_count,
            "refused_failures": fail_count - false_confident,
            "failure_refusal_rate": round((fail_count - false_confident) / max(1, fail_count), 4),
            "exact_refused": exact_count - (accepted_count - false_confident),
        },
        "in_sample": {
            "auc": round(auc(in_sample, y), 4),
            "brier": round(float(np.mean((in_sample - y) ** 2)), 4),
            "threshold": threshold,
            "accepted": int(((in_sample < threshold) & pass_mask).sum()),
            "false_confident": int(((in_sample < threshold) & pass_mask & (y == 1)).sum()),
        },
        "univariate_auc": univariate,
        "coefficients": {
            "bias": round(float(weights[0]), 8),
            "standardised_weights": {name: round(float(w), 8)
                                     for name, w in zip(FEATURES, weights[1:])},
            "feature_mean": {name: round(float(v), 8) for name, v in zip(FEATURES, mean)},
            "feature_scale": {name: round(float(v), 8) for name, v in zip(FEATURES, scale)},
        },
        "note": "Failure probability is P(clean read is not frame-exact). Calibration rows are calibration-r2; holdout-r1 and holdout-r2 were not read. Explicit envelope gates fire before the probability and refuse non-separable geometric/structural conditions.",
    }
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(json.dumps(evidence, indent=1) + "\n", encoding="utf-8", newline="\n")

    def py(value):
        if isinstance(value, bool):
            return "True" if value else "False"
        if isinstance(value, int):
            return str(value)
        return repr(float(value))

    lines = [
        '"""Empirically fitted confidence rule for the clean structural read.',
        "",
        "Generated by scripts/calibrate_clean_confidence.py from calibration-r2.  It predicts",
        "P(clean read is not frame-exact) with a standardised L2 logistic model and refuses a",
        "frame when an explicit envelope gate fires, the probability reaches THRESHOLD, or no",
        "clean lattice/features exist.",
        '"""',
        "import math",
        "",
        'MODEL_VERSION = "clean-confidence-r5"',
        f"THRESHOLD = {py(threshold)}",
        f"TARGET_ACCEPTED_ERROR = {py(TARGET_ACCEPTED_ERROR)}",
        f"FEATURES = {FEATURES!r}",
        f"GATE_THRESHOLDS = {GATE_THRESHOLDS!r}",
        f"COEFFICIENTS = {{{', '.join(repr(n)+': '+py(w) for n, w in zip(FEATURES, weights[1:]))}}}",
        f"MEAN = {{{', '.join(repr(n)+': '+py(v) for n, v in zip(FEATURES, mean))}}}",
        f"SCALE = {{{', '.join(repr(n)+': '+py(v) for n, v in zip(FEATURES, scale))}}}",
        f"BIAS = {py(weights[0])}",
        "",
        "",
        "def gate_reasons(f):",
        '    """Explicit out-of-envelope gates derived from calibration-r2 distributions."""',
        "    reasons = []",
        '    if ((f["blockiness"] >= GATE_THRESHOLDS["compression_blockiness"]',
        '            and f["board_sharpness"] < GATE_THRESHOLDS["compression_sharpness"])',
        '            or f["blockiness"] >= GATE_THRESHOLDS["compression_blockiness_extreme"]):',
        '        reasons.append("envelope-gate:compression-low-sharpness")',
        '    if f["rotation_peak_ratio"] >= GATE_THRESHOLDS["rotation_peak_ratio"]:',
        '        reasons.append("envelope-gate:rotation-ambiguity")',
        '    if (f["lattice_confidence"] <= GATE_THRESHOLDS["lattice_confidence_clip"]',
        '            and f["right_side_std"] <= GATE_THRESHOLDS["right_side_std_clip"]):',
        '        reasons.append("envelope-gate:clipped-edge")',
        '    if (f["perspective_residual_median"] > GATE_THRESHOLDS["perspective_median_hard"]',
        '            or (f["perspective_residual_median"] > GATE_THRESHOLDS["perspective_median_soft"]',
        '                and f["rectilinearity"] < GATE_THRESHOLDS["perspective_rectilinearity_soft"])):',
        '        reasons.append("envelope-gate:perspective")',
        '    if ((f["offgrid_run_max_cells"] > GATE_THRESHOLDS["occlusion_run_cells"]',
        '            and f["offgrid_long_runs"] >= GATE_THRESHOLDS["occlusion_long_runs"])',
        '            or f["offgrid_long_runs"] >= GATE_THRESHOLDS["occlusion_many_runs"]',
        '            or (f["offgrid_long_runs"] >= GATE_THRESHOLDS["occlusion_low_sharpness_long_runs"]',
        '                and f["offgrid_run_max_cells"] >= GATE_THRESHOLDS["occlusion_low_sharpness_run_cells"]',
        '                and f["board_sharpness"] < GATE_THRESHOLDS["occlusion_low_sharpness_board"])):',
        '        reasons.append("envelope-gate:occlusion-boundary")',
        '    if (f["grid_support"] < GATE_THRESHOLDS["blur_grid_support"]',
        '            and f["board_sharpness"] < GATE_THRESHOLDS["blur_board_sharpness"]):',
        '        reasons.append("envelope-gate:blur-support")',
        '    if (f["grid_support"] <= GATE_THRESHOLDS["downscale_grid_support"]',
        '            and f["frame_support_min"] >= GATE_THRESHOLDS["frame_support_min"]',
        '            and f["board_sharpness"] >= GATE_THRESHOLDS["blur_board_sharpness"]):',
        '        reasons.append("envelope-gate:downscale-grid-aliasing")',
        '    if f["active_present"] < GATE_THRESHOLDS["active_present"]:',
        '        reasons.append("envelope-gate:active-missing")',
        '    if (f["ghost_present"] < GATE_THRESHOLDS["ghost_present"]',
        '            and not (f["active_present"] >= GATE_THRESHOLDS["active_present"]',
        '                     and f["uniform_patch_fraction"] <= GATE_THRESHOLDS["ghost_ambiguity_uniform_patch"])):',
        '        reasons.append("envelope-gate:ghost-missing")',
        '    if f["queue_len"] < GATE_THRESHOLDS["queue_len"]:',
        '        reasons.append("envelope-gate:queue-missing")',
        "    return reasons",
        "",
        "",
        "def evaluate(features, fallback_reason=None):",
        '    """Return the calibrated confidence verdict for one frame."""',
        '    base = {"model": MODEL_VERSION, "threshold": THRESHOLD,',
        '            "in_envelope": False, "calibrated": False}',
        "    if fallback_reason or not features:",
        '        base.update({"verdict": "refused", "confidence": 0.0,',
        '                     "failure_probability": 1.0, "reasons": [fallback_reason or "missing-features"]})',
        "        return base",
        "    missing = [name for name in FEATURES if name not in features]",
        "    if missing:",
        '        base.update({"verdict": "refused", "confidence": 0.0,',
        '                     "failure_probability": 1.0, "reasons": ["missing-features:" + ",".join(missing)]})',
        "        return base",
        "    measured = {name: float(features[name]) for name in FEATURES}",
        "    gates = gate_reasons(measured)",
        "    if gates:",
        '        base.update({"verdict": "refused", "calibrated": True,',
        '                     "failure_probability": 1.0, "confidence": 0.0,',
        '                     "reasons": gates, "gate": gates[0],',
        "                     \"features\": {name: round(value, 6) for name, value in measured.items()}})",
        "        return base",
        "    logit = BIAS",
        "    for name in FEATURES:",
        "        logit += COEFFICIENTS[name] * (measured[name] - MEAN[name]) / SCALE[name]",
        "    failure = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))",
        "    confidence = 1.0 - failure",
        "    inside = failure < THRESHOLD",
        '    reasons = [] if inside else ["failure-probability-at-or-above-threshold"]',
        '    base.update({"verdict": "in_envelope" if inside else "uncertain",',
        '                 "in_envelope": bool(inside), "calibrated": True,',
        '                 "failure_probability": round(failure, 6),',
        '                 "confidence": round(confidence, 6), "reasons": reasons,',
        '                 "features": {name: round(value, 6) for name, value in measured.items()}})',
        "    return base",
        "",
    ]
    args.module.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("wrote", args.evidence)
    print("wrote", args.module)
    print("threshold", threshold, "cv", evidence["cv"])


if __name__ == "__main__":
    main()
