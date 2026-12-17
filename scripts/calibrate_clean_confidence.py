"""Fit the calibrated clean-read confidence rule from calibration-r1 features.

The rule predicts probability that a clean structural read is not frame-exact.  It is a
standardised L2 logistic model fitted only on calibration-r1 (robustness-r1 plus stress variants);
holdout-r1 is never read.  The refusal threshold is selected by grouped 5-fold cross-validation
(groups are source base frames) to maximise accepted coverage subject to accepted error <= 5%.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "pitch_px", "rotation_abs_deg", "rotation_clamped", "lattice_confidence",
    "grid_support", "frame_support_min", "blockiness", "board_sharpness",
    "mean_cell_margin", "ghost_center_spread", "crop_margin_cells", "right_room_cells",
    "queue_len", "hold_present", "board_only", "active_present", "ghost_present",
    "ghost_without_active", "queue_missing", "partial_fraction", "offgrid_edge_fraction",
]
LAMBDA = 2.0
TARGET_ACCEPTED_ERROR = 0.05
FOLDS = 5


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
                        default=ROOT / "docs/evidence/clean-confidence-r1/calibration-features.json")
    parser.add_argument("--evidence", type=Path,
                        default=ROOT / "docs/evidence/clean-confidence-r1/calibration.json")
    parser.add_argument("--module", type=Path,
                        default=ROOT / "src/tetris_vision/clean_confidence.py")
    args = parser.parse_args()
    raw = json.loads(args.features.read_text(encoding="utf-8"))
    rows = [row for row in raw["rows"] if row.get("has_clean_state")]
    for row in rows:
        f = row["features"]
        if "queue_missing" not in f:
            f["queue_missing"] = float((not f["board_only"]) and f["right_room_cells"] >= 1.2
                                       and f["queue_len"] == 0)
    X = np.array([[row["features"][name] for name in FEATURES] for row in rows], dtype=float)
    y = np.array([0.0 if row["exact"] else 1.0 for row in rows])
    groups = np.array([row["base_id"] for row in rows])

    cv_probs = np.zeros(len(y))
    for fold in grouped_folds(groups):
        test = np.isin(groups, fold)
        cv_probs[test] = predict(fit_logistic(X[~test], y[~test]), X[test])
    threshold = None
    best = None
    for candidate in np.arange(0.01, 0.91, 0.01):
        accepted = cv_probs < candidate
        count = int(accepted.sum())
        errors = int((accepted & (y == 1)).sum())
        error_rate = errors / max(1, count)
        if error_rate <= TARGET_ACCEPTED_ERROR and (best is None or count > best):
            best, threshold = count, round(float(candidate), 2)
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

    model = fit_logistic(X, y)
    weights, mean, scale = model
    in_sample = predict(model, X)
    evidence = {
        "format": "clean-confidence-calibration-1",
        "calibration_fixture": raw["fixture"],
        "rows_with_clean_state": len(rows),
        "rows_no_clean_state": len(raw["rows"]) - len(rows),
        "features": FEATURES,
        "lambda_l2": LAMBDA,
        "grouped_folds": FOLDS,
        "groups": len(set(groups)),
        "threshold_rule": "maximise accepted count in grouped 5-fold CV subject to accepted error <= 0.05",
        "threshold": threshold,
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
            "accepted": int((in_sample < threshold).sum()),
            "false_confident": int(((in_sample < threshold) & (y == 1)).sum()),
        },
        "univariate_auc": univariate,
        "coefficients": {
            "bias": round(float(weights[0]), 8),
            "standardised_weights": {name: round(float(w), 8)
                                     for name, w in zip(FEATURES, weights[1:])},
            "feature_mean": {name: round(float(v), 8) for name, v in zip(FEATURES, mean)},
            "feature_scale": {name: round(float(v), 8) for name, v in zip(FEATURES, scale)},
        },
        "note": "Failure probability is P(clean read is not frame-exact). Calibration rows are robustness-r1 plus stress variants from robustness-r1 bases; holdout-r1 was not read.",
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
        "Generated by scripts/calibrate_clean_confidence.py from calibration-r1.  It predicts",
        "P(clean read is not frame-exact) with a standardised L2 logistic model and refuses a",
        "frame when that probability reaches THRESHOLD or when no clean lattice/features exist.",
        '"""',
        "import math",
        "",
        f"MODEL_VERSION = \"clean-confidence-r1\"",
        f"THRESHOLD = {py(threshold)}",
        f"TARGET_ACCEPTED_ERROR = {py(TARGET_ACCEPTED_ERROR)}",
        f"FEATURES = {FEATURES!r}",
        f"COEFFICIENTS = {{{', '.join(repr(n)+': '+py(w) for n, w in zip(FEATURES, weights[1:]))}}}",
        f"MEAN = {{{', '.join(repr(n)+': '+py(v) for n, v in zip(FEATURES, mean))}}}",
        f"SCALE = {{{', '.join(repr(n)+': '+py(v) for n, v in zip(FEATURES, scale))}}}",
        f"BIAS = {py(weights[0])}",
        "",
        "",
        "def evaluate(features, fallback_reason=None):",
        '    """Return the calibrated confidence verdict for one frame."""',
        "    base = {\"model\": MODEL_VERSION, \"threshold\": THRESHOLD,",
        "            \"in_envelope\": False, \"calibrated\": False}",
        "    if fallback_reason or not features:",
        "        base.update({\"verdict\": \"refused\", \"confidence\": 0.0,",
        "                     \"failure_probability\": 1.0, \"reasons\": [fallback_reason or \"missing-features\"]})",
        "        return base",
        "    missing = [name for name in FEATURES if name not in features]",
        "    if missing:",
        "        base.update({\"verdict\": \"refused\", \"confidence\": 0.0,",
        "                     \"failure_probability\": 1.0, \"reasons\": [\"missing-features:\" + \",\".join(missing)]})",
        "        return base",
        "    logit = BIAS",
        "    for name in FEATURES:",
        "        logit += COEFFICIENTS[name] * (float(features[name]) - MEAN[name]) / SCALE[name]",
        "    failure = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))",
        "    confidence = 1.0 - failure",
        "    inside = failure < THRESHOLD",
        "    reasons = [] if inside else [\"failure-probability-at-or-above-threshold\"]",
        "    base.update({\"verdict\": \"in_envelope\" if inside else \"uncertain\",",
        "                 \"in_envelope\": bool(inside), \"calibrated\": True,",
        "                 \"failure_probability\": round(failure, 6),",
        "                 \"confidence\": round(confidence, 6), \"reasons\": reasons,",
        "                 \"features\": {name: round(float(features[name]), 6) for name in FEATURES}})",
        "    return base",
        "",
    ]
    args.module.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("wrote", args.evidence)
    print("wrote", args.module)
    print("threshold", threshold, "cv", evidence["cv"])


if __name__ == "__main__":
    main()
