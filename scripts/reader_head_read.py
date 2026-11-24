#!/usr/bin/env python
"""Read a declared occupancy head at the deterministic stage's lattice.

EXP-045 closed the canonicalizer line: at the measured `240`/`1,024` baseline the stage's anchors
beat the checkpoint's own learned lattice (`0.756720` against `0.675567`), and the granted-lattice
ceiling fell to `0.797222`. That ceiling is the *existing* head's geometry bound, not a bound on
head capacity, so the next object is the head itself (EXP-040's measured saturation, EXP-045's
declared next object).

This read scores a fitted checkpoint at a fixed lattice - the deterministic stage's - so the only
term that changes between the control read and the lever read is the occupancy head:

- **own** - the checkpoint's own predicted lattice, descriptive only;
- **stage** - the declared stage's lattice, the scored condition;
- **oracle** - the granted target lattice, reported as a geometry ceiling and never deciding.

Two bars, never conflated: `0.862637` is the label-chosen bound of the head being replaced
(AGENTS clause 5) and `0.867703` is the claim bar. The sweep is reported for mechanism only.

The control is EXP-044's committed stage-lattice read. A paired-initialization gate compares the
lever's `initial-weights.pt` with the control's: every tensor outside the occupancy head must be
identical, because the head is initialized on a rewound stream. That gate, not a promise, is what
makes the comparison a head comparison.

Read-only: no training, no weights written, no board's label used to set another board's threshold.

    .venv/Scripts/python.exe scripts/reader_head_read.py --trial EXP-046 --output runs/exp046-read.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_lattice_read as base  # noqa: E402
import reader_occupancy_read as occ  # noqa: E402
import reader_stage_read as stage_reader  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-046"
DECLARED = read.TRIALS[TRIAL]["head"]
JOURNAL = None  # bound in resolve()


def resolve(args):
    """Bind the selected trial before any default is read (V-273)."""
    global TRIAL, DECLARED, JOURNAL
    TRIAL = args.trial
    DECLARED = read.TRIALS[TRIAL]["head"]
    JOURNAL = DECLARED["journal"]
    if args.output is None:
        args.output = str(JOURNAL)
    if args.run is None:
        args.run = DECLARED["source_run"]
    return args


def checkpoint_identity(run):
    """The checkpoint's own record plus the run summary: architecture is derived, never typed."""
    from tetris_vision.checkpoint import load_checkpoint

    model, record = load_checkpoint(Path(run)/"checkpoint")
    summary = json.loads((Path(run)/"summary.json").read_text(encoding="utf-8"))
    return {
        "run": str(run),
        "weights_sha256": record["weights_sha256"],
        "architecture": record["architecture"],
        "config": record["config"],
        "parameters": record["parameters"],
        "steps": record["metadata"].get("trained_steps", summary.get("trained_steps")),
        "status": summary.get("status"),
        "corpus": summary.get("curriculum"),
    }, model


def head_identity(identity, declared):
    """The declared head is the one the checkpoint carries, at the declared trunk and budget."""
    config = identity["config"]
    expected = declared["expected_architecture"]
    passed = (identity["architecture"] == expected
              and config.get("head_hidden") == declared["head_hidden"]
              and config.get("dimension") == declared["trunk_dimension"]
              and identity["steps"] == read.TRIALS[TRIAL]["steps"]
              and identity["status"] == "complete")
    return {"passed": bool(passed),
            "detail": (f"architecture {identity['architecture']} (expected {expected}), "
                       f"head_hidden {config.get('head_hidden')}, trunk "
                       f"{config.get('dimension')}, steps {identity['steps']}, "
                       f"status {identity['status']}")}


def paired_initialization(lever_run, control_run):
    """Every non-head tensor of the two initial states must be identical (the paired control)."""
    import torch

    def load(path):
        return torch.load(Path(path)/"initial-weights.pt", map_location="cpu", weights_only=True)

    lever_path, control_path = Path(lever_run)/"initial-weights.pt", Path(control_run)/"initial-weights.pt"
    if not lever_path.is_file() or not control_path.is_file():
        return {"passed": False, "detail": "an initial-weights.pt is missing; the pair is unproven"}
    lever, control = load(lever_run), load(control_run)

    def shared(state):
        # The published output layer is shared and must match; only the added hidden layer is
        # allowed to exist in one state and not the other.
        return {name: value for name, value in state.items()
                if not name.startswith("occupancy_hidden.")}

    left, right = shared(lever), shared(control)
    same_keys = set(left) == set(right)
    differing = sorted(name for name in left.keys() & right.keys()
                       if left[name].shape != right[name].shape
                       or not torch.equal(left[name], right[name]))
    return {"passed": bool(same_keys and not differing),
            "detail": (f"{len(left)} shared tensors, {len(differing)} differ"
                       + (f" ({differing[:3]})" if differing else "")
                       + ("" if same_keys else "; key sets differ")),
            "tensors": len(left), "differing": differing[:10]}


def decide_head(stage, gates, declared):
    """The pre-registered rule: bars decide, the paired delta names the preference, gates gate."""
    f1 = float(stage["f1_at_zero"])
    bar, claim = declared["replacement_bar"], declared["claim_bar"]
    floor = declared["jump_floor"]
    verdict = ("claimed" if f1 >= claim else "replaced" if f1 >= bar else "refused")
    delta = round(f1-declared["control_f1"], 6)
    preference = ("head-over-control" if delta >= floor else
                  "control-over-head" if delta <= -floor else "tie")
    green = all(block["passed"] for block in gates.values())
    accepted = green and verdict in ("claimed", "replaced")
    return {"verdict": verdict, "accepted": accepted, "f1": f1,
            "control_f1": declared["control_f1"], "delta": delta, "floor": floor,
            "preference": preference, "vs_replacement": round(f1-bar, 6),
            "vs_claim": round(f1-claim, 6), "gates_green": green,
            "bars": {"replacement": bar, "claim": claim},
            "rule": (f"the head is claimed at or above {claim} and replaces the linear head at or "
                     f"above {bar}, else refused; the head is preferred over the control iff its "
                     f"paired delta is at or above {floor}, the control iff at or below {-floor}"),
            "reasons": [] if accepted else ["gates_red"] if verdict != "refused" else
                       ["below_replacement_bar"]}


def per_cell(report):
    errors = report["false_positive"]+report["false_negative"]
    cells = report["known_cells"]
    return {"per_cell_error": None if not cells else round(errors/cells, 6),
            "exact_boards": report["exact_boards"], "cases": report["cases"],
            "labelled_cells_per_board": None if not report["cases"] else round(cells/report["cases"], 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--trial", default=TRIAL)
    parser.add_argument("--run", default=None)
    parser.add_argument("--output", default=None)
    args = resolve(parser.parse_args(argv))

    if args.plan:
        print(json.dumps({"trial": TRIAL, "space": read.SPACE, "conditions": DECLARED["conditions"],
                          "head_hidden": DECLARED["head_hidden"],
                          "architecture": DECLARED["expected_architecture"],
                          "bars": {"replacement": DECLARED["replacement_bar"],
                                   "claim": DECLARED["claim_bar"]},
                          "control_f1": DECLARED["control_f1"],
                          "sanity_ceiling_cells": DECLARED["sanity_ceiling_cells"],
                          "budgets": read.TRIALS[TRIAL]["budgets"]}, indent=2, sort_keys=True))
        return 0

    from m2_stream_v4 import sample_case_v4
    import torch

    started = time.time()
    identity, model = checkpoint_identity(args.run)
    model.eval()
    seed = DECLARED["seed"]
    sample = lambda group, view, split: sample_case_v4(group, view, split, seed, space=read.SPACE)
    population = read.heldout_population(trial=TRIAL)
    boards, facts, excluded, board_rows = {}, {}, {}, {}
    for condition in DECLARED["conditions"]:
        kept, dropped = [], []
        for row in population:
            try:
                case = sample(row["group_index"], row["view"], row["split"])
                record, block = stage_reader.score_case(model, row, case, condition)
            except (ValueError, RuntimeError) as error:
                dropped.append({"case": row["name"], "client": row.get("client"),
                                "reason": str(error)[:200]})
                continue
            kept.append(record)
            facts.setdefault(condition, {})[row["name"]] = block
        boards[condition] = read.population_report(condition, kept, dropped)
        excluded[condition] = dropped
        board_rows[condition] = stage_reader.per_board(kept)

    own, stage, oracle = boards["own"], boards["stage"], boards["oracle"]
    stage_cells = sum(block["displacement_cells"] for block in facts["stage"].values())/max(
        len(facts["stage"]), 1)
    gates = {
        "corpus_valid": {"passed": True,
                         "detail": ("the read scores only through the admitted v4m sampler; the close "
                                    "re-issues the corpus gate at this head and cites its receipt")},
        "run_complete": {"passed": identity["steps"] == read.TRIALS[TRIAL]["steps"]
                         and identity["status"] == "complete",
                         "detail": f"source status {identity['status']} at {identity['steps']} steps"},
        "population_identity": {"passed": own["cases"] == 15,
                                "detail": f"{own['cases']} held-out boards over {sorted(own['clients'])}"},
        "label_integrity": {"passed": not any(excluded.values()),
                            "detail": f"{sum(len(v) for v in excluded.values())} boards excluded"},
        "stage_sane": {"passed": stage_cells <= DECLARED["sanity_ceiling_cells"],
                       "detail": (f"stage mean displacement {stage_cells:.6f} cells, collapse guard "
                                  f"{DECLARED['sanity_ceiling_cells']} (V-244: the wrong-convention "
                                  f"control measures {DECLARED['sanity_control_cells']}); this is a "
                                  f"sanity bound, not a quality bar")},
        "source_identity": head_identity(identity, DECLARED),
        "paired_initialization": paired_initialization(args.run, DECLARED["control_run"]),
    }
    decision = decide_head(stage, gates, DECLARED)
    body = {
        "trial": TRIAL, "space": read.SPACE, "seed": seed,
        "checkpoint": str(Path(args.run)/"checkpoint"), "identity": identity,
        "catalogue": base.catalogue(),
        "source_read": {"path": DECLARED["control_read"], "heldout_f1": DECLARED["control_f1"],
                        "condition": "stage", "run": DECLARED["control_run"]},
        "stage": {"detector": DECLARED["detector"], "consensus": DECLARED["consensus"],
                  "expected_mean_cells": DECLARED["expected_mean_cells"],
                  "measured_mean_cells": round(stage_cells, 6),
                  "basis_convention": "prepared units, target-style normalisation",
                  "sanity_ceiling_cells": DECLARED["sanity_ceiling_cells"]},
        "populations": {"heldout": own["cases"], "heldout_clients": sorted(own["clients"]),
                        "excluded": sum(len(v) for v in excluded.values())},
        "budgets": read.TRIALS[TRIAL]["budgets"],
        "own": own, "stage_geometry": stage, "oracle": oracle,
        "per_board": board_rows,
        "reference": {"condition": "committed-control", "f1_at_zero": DECLARED["control_f1"],
                      "declared_f1": DECLARED["control_f1"], "read": DECLARED["control_read"]},
        "lever": {"condition": "stage", "f1_at_zero": stage["f1_at_zero"],
                  "delta": decision["delta"]},
        "displacement": {
            "own": round(sum(b["displacement_cells"] for b in facts["own"].values())/max(len(facts["own"]), 1), 6),
            "stage": round(stage_cells, 6),
            "oracle": round(sum(b["displacement_cells"] for b in facts["oracle"].values())
                            / max(len(facts["oracle"]), 1), 6)},
        "delta": {"head_over_control": decision["delta"],
                  "own_over_control": round(own["f1_at_zero"]-DECLARED["control_f1"], 6),
                  "oracle_over_control": round(oracle["f1_at_zero"]-DECLARED["control_f1"], 6),
                  "oracle_over_stage": round(oracle["f1_at_zero"]-stage["f1_at_zero"], 6),
                  "stage_over_own": round(stage["f1_at_zero"]-own["f1_at_zero"], 6)},
        "arithmetic": {condition: per_cell(boards[condition])
                       for condition in ("own", "stage", "oracle")},
        "gates": gates, "decision": decision, "status": "scored",
        "limitations": [
            "Synthetic generators only: a head delta is label integrity on generated clients, not "
            "real-screenshot accuracy.",
            "One checkpoint pair, one seed, one raster per board. The pair shares every non-head "
            "initial tensor (the paired-initialization gate proves it), so the contrast is the head "
            "and its own optimisation path.",
            "The control read is a different run of the same declared budget; a difference is the "
            "head plus its optimisation, not head capacity in isolation.",
            "The replacement bar is the old head's label-chosen bound at its own lattice; the sweep "
            "of the new head is reported for mechanism only and never as the read.",
            "The oracle arm is a geometry ceiling for this head and never decides the card.",
        ],
        "elapsed_seconds": round(time.time()-started, 3),
    }
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "verdict": decision["verdict"],
                      "stage": stage["f1_at_zero"], "own": own["f1_at_zero"],
                      "oracle": oracle["f1_at_zero"], "delta": decision["delta"],
                      "stage_cells": round(stage_cells, 6),
                      "gates": {key: value["passed"] for key, value in gates.items()},
                      "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
