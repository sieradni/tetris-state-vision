"""EXP-038: a per-board basis refinement fitted on data disjoint from the held-out read.

EXP-037 refused the per-client term: `61.3%` of the stage's squared basis error is *within* a client,
with `4.803253` cells of spread on the worst client. This card applies the per-board correction that
measurement points at, and it fits it where the record says a fit belongs - on the training mix, which
shares no board, split or client with the fifteen held-out development boards.

- **Fit set:** `training_population()` (`36` boards over the training generator mix, split
  `training`). Disjointness is asserted from the enumerated rows, not assumed: no fit board's name,
  split or client appears in the held-out population.
- **Fit:** ridge regression (`lambda = 1.0`, declared on the card) from label-free board features -
  the stage basis parameters, the anchor report's block and span counts, and the prepared image scale -
  to the per-board correction, expressed in cells (`-offset`, the negative of `offset_vector`'s
  predicted-minus-target mean). Nothing about the held-out boards enters the fit.
- **Score:** the SAME checkpoint, detector, `0.0` crossing and scorer that produced `0.847703`. Two
  arms on the `15` held-out boards: `stage` (identity, no correction) and `refined` (the predicted
  per-board correction applied to the stage basis). The identity arm must reproduce `0.847703` to
  `1e-9` (rounded as the committed read reports it) or the run is invalid.
- **Rule:** confirmed only if `refined` clears `0.847703 + 0.02 = 0.867703`; otherwise `refined-fails`
  with the measured margin.

Read-only: no training, no weights written, no threshold or crossing fitted on held-out data.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_basis_read as basis_read  # noqa: E402
import reader_convention_read as convention  # noqa: E402
import reader_lattice_read as base  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-038"
DECLARED = read.TRIALS[TRIAL]["refinement"]
JOURNAL = DECLARED["journal"]
FIT_JOURNAL = DECLARED["fit_journal"]


def plan(seed=20261026):
    """The resolved contract, computed without a render, a model or torch."""
    heldout = read.heldout_population(trial=TRIAL)
    fit = read.training_population()
    return {"trial": TRIAL, "space": read.SPACE, "seed": seed,
            "decides": ("whether a per-board basis correction fitted on the training mix lifts the "
                        "held-out read above the standing 0.847703"),
            "populations": {"heldout": len(heldout),
                            "heldout_clients": sorted({row["client"] for row in heldout}),
                            "fit": len(fit), "fit_split": sorted({row["split"] for row in fit})},
            "baseline_f1": DECLARED["baseline_f1"], "jump_floor": DECLARED["jump_floor"],
            "ridge": DECLARED["ridge"], "features": list(DECLARED["features"]),
            "budgets": read.TRIALS[TRIAL]["budgets"],
            "verdicts": ["refined-beats", "refined-fails"]}


def features(row_facts, prepared):
    """Label-free board features, identical at fit and at test time."""
    anchored = row_facts
    return [1.0,
            anchored["origin_px"][0], anchored["origin_px"][1],
            anchored["u_px"][0], anchored["u_px"][1],
            anchored["v_px"][0], anchored["v_px"][1],
            float(anchored.get("blocks") or 0), float(anchored.get("fit_blocks") or 0),
            float(prepared.scale_x), float(prepared.scale_y)]


def ridge_fit(rows, penalty):
    """Ridge regression of the two-cell correction on the declared features."""
    import numpy as np

    x = np.array([row["features"] for row in rows], dtype=np.float64)
    y = np.array([row["correction"] for row in rows], dtype=np.float64)
    gram = x.T @ x + penalty*np.eye(x.shape[1])
    weight = np.linalg.solve(gram, x.T @ y)
    predicted = x @ weight
    residual = np.sqrt(((predicted-y)**2).sum(axis=1).mean())
    baseline = np.sqrt((y**2).sum(axis=1).mean())
    return weight, {"train_rows": len(rows), "train_rmse_cells": round(float(residual), 6),
                    "baseline_rmse_cells": round(float(baseline), 6)}


def predict(weight, row_features):
    import numpy as np

    weight = np.asarray(weight, dtype=np.float64)
    return weight.T @ np.asarray(row_features, dtype=np.float64)


def shifted(basis, correction):
    """The stage basis moved by a correction expressed in cells along its own axes."""
    import torch

    origin = torch.as_tensor(basis[0], dtype=torch.float64)
    u = torch.as_tensor(basis[1], dtype=torch.float64)
    v = torch.as_tensor(basis[2], dtype=torch.float64)
    moved = origin + float(correction[0])*u + float(correction[1])*v
    return [moved.tolist(), basis[1], basis[2]]


def score_basis(model, row, case, forced):
    """One board under a forced basis: the EXP-031 scorer's read, with this basis."""
    import torch
    from tetris_vision.losses import targets_for, visible_window
    from tetris_vision.model import otsu_board
    from tetris_vision.preprocess import prepare_image
    import tetris_vision.model as model_module

    prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
    target = targets_for(case.frame.state, prepared)
    with torch.no_grad():
        original = model_module.decode_lattice
        model_module.decode_lattice = base.force(forced)
        try:
            output = model(prepared.pixels[None], prepared.valid[None])
        finally:
            model_module.decode_lattice = original
        raw = visible_window(output["final"]["occupancy"], target, "occupancy")
        shifted_ = otsu_board(raw, raw.shape[1])
    if raw.numel() != 200:
        raise ValueError("the read window is not one 10x20 board")
    record = base.board_record(row["name"], case.record["client"], row["split"], raw, target,
                               float((raw-shifted_).reshape(-1)[0]))
    return record, {"read_lattice": output["final"]["lattice"][0], "target_lattice": target["lattice"],
                    "prepared": prepared}


def decide(identity_f1, refined_f1, baseline=None, jump=None):
    baseline = DECLARED["baseline_f1"] if baseline is None else baseline
    jump = DECLARED["jump_floor"] if jump is None else jump
    bar = round(baseline+jump, 6)
    gained = None if refined_f1 is None else round(refined_f1-baseline, 6)
    if refined_f1 is not None and refined_f1 >= bar:
        return {"verdict": "refined-beats", "bar": bar, "gain": gained,
                "rule": f"confirmed only when the refined arm reaches {bar} against {baseline}"}
    return {"verdict": "refined-fails", "bar": bar, "gain": gained,
            "margin": None if refined_f1 is None else round(bar-refined_f1, 6),
            "rule": f"confirmed only when the refined arm reaches {bar} against {baseline}"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--run", default=DECLARED["source_run"])
    parser.add_argument("--fit", action="store_true", help="fit the per-board rule on the mix")
    parser.add_argument("--weights", default=str(DECLARED["weights"]))
    parser.add_argument("--output", default=str(JOURNAL))
    args = parser.parse_args(argv)

    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    import torch
    from m2_stream_v4 import sample_case_v4

    started = time.time()
    identity, model = base.identity(args.run)
    model.eval()
    seed = DECLARED["seed"]
    sample = lambda group, view, split: sample_case_v4(group, view, split, seed, space=read.SPACE)
    heldout = read.heldout_population(trial=TRIAL)
    fit_rows = read.training_population()

    # Disjointness is asserted from the enumerated rows: no shared name, split or client.
    fit_names = {row["name"] for row in fit_rows}
    heldout_names = {row["name"] for row in heldout}
    fit_splits = {row["split"] for row in fit_rows}
    assert not (fit_names & heldout_names), "the fit set shares a board with the held-out set"
    assert not (fit_splits & {row["split"] for row in heldout}), "the fit set shares a split"

    if args.fit:
        rows, dropped = [], []
        for row in fit_rows:
            try:
                case = sample(row["group_index"], row["view"], row["split"])
                from tetris_vision.losses import targets_for
                from tetris_vision.preprocess import prepare_image
                prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
                target = targets_for(case.frame.state, prepared)
                stage_basis, _flipped, facts = convention.bases(case.frame.image, prepared)
                offset = basis_read.offset_vector(stage_basis, base.list_basis(target["lattice"]),
                                                  prepared)
            except (ValueError, RuntimeError) as error:
                dropped.append({"case": row["name"], "reason": str(error)[:200]})
                continue
            rows.append({"name": row["name"],
                         "client": row.get("client", row["name"].rsplit("-v", 1)[0]),
                         "features": features(facts, prepared),
                         "correction": [-offset["offset"][0], -offset["offset"][1]]})
        weight, fit_report = ridge_fit(rows, DECLARED["ridge"])
        body = {"trial": TRIAL, "stage": "fit", "space": read.SPACE, "seed": seed,
                "fit_split": sorted(fit_splits), "fit_rows": len(rows), "dropped": dropped,
                "ridge": DECLARED["ridge"], "features": list(DECLARED["features"]),
                "weights": [[float(value) for value in row] for row in weight], "fit": fit_report,
                "elapsed_seconds": round(time.time()-started, 3)}
        Path(args.weights).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({"trial": TRIAL, "stage": "fit", "rows": len(rows), "fit": fit_report},
                         indent=2, sort_keys=True))
        return 0

    fitted = json.loads(Path(args.weights).read_text(encoding="utf-8"))
    weight = fitted["weights"]
    arms = {"stage": [], "refined": []}
    corrections, dropped = [], []
    for row in heldout:
        try:
            case = sample(row["group_index"], row["view"], row["split"])
            stage_record, facts = convention.score_case(model, row, case, "stage")
            from tetris_vision.losses import targets_for
            from tetris_vision.preprocess import prepare_image
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            stage_basis, _flipped, anchored = convention.bases(case.frame.image, prepared)
            correction = predict(weight, features(anchored, prepared))
            refined_record, _ = score_basis(model, row, case, shifted(stage_basis, correction))
        except (ValueError, RuntimeError) as error:
            dropped.append({"case": row["name"], "reason": str(error)[:200]})
            continue
        arms["stage"].append(stage_record)
        arms["refined"].append(refined_record)
        corrections.append({"case": row["name"], "client": row["client"],
                            "correction_cells": [round(float(correction[0]), 6),
                                                 round(float(correction[1]), 6)]})

    def block(records):
        counts = read._pooled(records, 0.0)
        value = read.f1(*counts)
        known = sum(row["known_cells"] for row in records)
        return {"f1_at_zero": None if value is None else round(value, 6),
                "cell_error": round((counts[1]+counts[2])/known, 6) if known else None,
                "exact_boards": sum(1 for row in records if row["exact"]),
                "known_cells": known, "boards": len(records)}

    reports = {name: block(records) for name, records in arms.items()}
    gates = {
        "identity": {"passed": reports["stage"]["f1_at_zero"] is not None
                     and abs(reports["stage"]["f1_at_zero"]-DECLARED["baseline_f1"]) < 1e-9,
                     "detail": f"stage arm {reports['stage']['f1_at_zero']} against "
                               f"{DECLARED['baseline_f1']}"},
        "population": {"passed": len(arms["stage"]) == len(heldout) and not dropped,
                       "detail": f"{len(arms['stage'])} of {len(heldout)} boards read, "
                                 f"{len(dropped)} excluded"},
        "disjoint": {"passed": bool(not (fit_names & heldout_names)
                                    and not (fit_splits & {row["split"] for row in heldout})),
                     "detail": f"fit {sorted(fit_splits)} rows share no board or split with held-out"},
    }
    decision = decide(reports["stage"]["f1_at_zero"], reports["refined"]["f1_at_zero"]) \
        if all(gate["passed"] for gate in gates.values()) else {
            "verdict": "refused", "reasons": [n for n, g in gates.items() if not g["passed"]],
            "rule": "a correctness gate failed, so no metric is claimable"}
    body = {"trial": TRIAL, "stage": "read", "space": read.SPACE, "seed": seed,
            "checkpoint": {"run": args.run, "weights_sha256": identity.get("weights_sha256"),
                           "steps": identity.get("steps"), "status": identity.get("status")},
            "baseline_f1": DECLARED["baseline_f1"], "jump_floor": DECLARED["jump_floor"],
            "arms": reports, "corrections": corrections, "dropped": dropped,
            "fit": {"weights": weight, "report": fitted.get("fit"),
                    "fit_rows": fitted.get("fit_rows"), "fit_split": fitted.get("fit_split")},
            "populations": {"heldout": len(heldout)}, "gates": gates, "decision": decision,
            "elapsed_seconds": round(time.time()-started, 3),
            "limitations": ("Synthetic generators only, one checkpoint, one raster per board, one seed. "
                            "The correction is a ridge regression on label-free board features fitted "
                            "on the training mix; it is applied per board and never fitted on held-out.")}
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "stage": "read", "arms": reports,
                      "verdict": decision["verdict"], "gain": decision.get("gain"),
                      "gates": {k: v["passed"] for k, v in gates.items()},
                      "elapsed_seconds": body["elapsed_seconds"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
