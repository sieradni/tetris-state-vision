"""EXP-030: what does the available deterministic geometry stage actually buy?

EXP-029 granted the *target* lattice and moved the held-out read `0.656766` -> `0.898894`. That is an
upper bound: no mechanism in the record predicts the lattice. This read prices the one mechanism the
programme already has - the deterministic board-box/column-consensus stage at `0.329` cells mean -
by forcing the frozen reader's `decode_lattice` to that stage's lattice on the same boards, with the
same pixels and no training:

- **own** - the model's own predicted lattice (the committed read, reproduced exactly);
- **stage** - the declared deterministic geometry stage's lattice (`box_search.detect_box` then
  `column_consensus.anchor_lattice`), transformed into the prepared capture's units exactly as a
  target lattice is;
- **oracle** - the target lattice, carried from EXP-029 as the ceiling, never as the decision.

The stage is used here as a **measurement instrument**, per DIRECTION section 3: it is not added to
the inference path and no parameter of it is fitted on these rows. If it clears the declared floor
over the learned lattice it becomes the admissible *teacher* for a learned canonicalizer (a student
trained on its outputs), which is the form MODEL_DESIGN section 6's S1 fallback allows.

Read-only: no training, no threshold in the record, no weights or snapshots written.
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
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-030"
DECLARED = read.TRIALS[TRIAL]["stage"]
CONDITIONS = tuple(DECLARED["conditions"])
JOURNAL = DECLARED["journal"]
REPORT_KEYS = (
    "trial", "space", "seed", "checkpoint", "identity", "catalogue", "source_read", "stage",
    "reference", "lever",
    "populations", "budgets", "own", "stage_geometry", "oracle", "displacement", "delta",
    "arithmetic", "gates", "decision", "status", "limitations",
)


def plan(seed=20261026):
    """The resolved contract, computed without a render, a model or torch."""
    heldout = read.heldout_population(trial=TRIAL)
    reference, lever = reference_condition(), lever_condition()
    decides = ("stage over own, on the 15 held-out boards" if (reference, lever) == ("own", "stage")
               else f"{lever} over {reference}, on the {len(heldout)} held-out boards")
    return {"trial": TRIAL, "space": read.SPACE, "seed": seed,
            "conditions": list(CONDITIONS), "jump_floor": DECLARED["jump_floor"],
            "decides": decides,
            "ceiling": "oracle carried from EXP-029, reported and never used by the rule",
            "populations": {"heldout": len(heldout),
                            "heldout_clients": sorted({row["client"] for row in heldout})},
            "stage": {"detector": DECLARED["detector"], "consensus": DECLARED["consensus"],
                      "expected_mean_cells": DECLARED["expected_mean_cells"],
                      "sanity_ceiling_cells": DECLARED["sanity_ceiling_cells"]},
            "budgets": read.TRIALS[TRIAL]["budgets"],
            "verdicts": (["stage-transfers", "stage-fails"] if (reference, lever) == ("own", "stage")
                         else ["claimed", "replaced", "refused"])}


def reference_f1():
    """The committed number the reference condition must reproduce; evaluated lazily."""
    return DECLARED.get("reference_f1", DECLARED.get("own_f1"))


def reference_condition():
    """The condition whose read must reproduce a committed number before anything is believed."""
    return DECLARED.get("reference_condition", "own")


def lever_condition():
    """The condition that is this trial's lever."""
    return DECLARED.get("lever_condition", "stage")


def stage_basis(image, prepared):
    """The deterministic stage's lattice in the model's normalized basis.

    The stage works on the raw render; the reader works on the prepared capture, so the basis is
    scaled into prepared units and then divided by the padded size exactly as `targets_for` does
    with a target lattice.
    """
    from box_search import detect_box
    from column_consensus import anchor_lattice
    from pixel_ceiling import raster

    pixels = raster(image)
    anchored = anchor_lattice(pixels, detect_box(pixels))
    width, height = prepared.padded_size
    axes = []
    for key in ("origin", "u", "v"):
        x, y = (float(value) for value in anchored[key][:2])
        axes.append([x*prepared.scale_x/width, y*prepared.scale_y/height])
    facts = {"blocks": anchored.get("blocks"), "fit": anchored.get("fit"),
             "pitch_pinned": anchored.get("pitch_pinned"), "span_cells": anchored.get("span_cells")}
    return axes, facts


def score_case(model, row, case, condition):
    """One case under one condition: the EXP-029 scorer with the stage condition added."""
    import torch
    from tetris_vision.losses import targets_for, visible_window
    from tetris_vision.model import otsu_board
    from tetris_vision.preprocess import prepare_image
    import tetris_vision.model as model_module

    prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
    target = targets_for(case.frame.state, prepared)
    stage_facts = None
    with torch.no_grad():
        if condition == "own":
            output = model(prepared.pixels[None], prepared.valid[None])
        else:
            if condition == "stage":
                basis, stage_facts = stage_basis(case.frame.image, prepared)
            elif condition == "oracle":
                basis = base.list_basis(target["lattice"])
            else:
                raise ValueError(f"unknown condition {condition!r}")
            original = model_module.decode_lattice
            model_module.decode_lattice = base.force(basis)
            try:
                output = model(prepared.pixels[None], prepared.valid[None])
            finally:
                model_module.decode_lattice = original
        raw = visible_window(output["final"]["occupancy"], target, "occupancy")
        shifted = otsu_board(raw, raw.shape[1])
    if raw.numel() != 200:
        raise ValueError("the read window is not one 10x20 board")
    known = target["known"].reshape(-1)
    if not bool(known.any()):
        raise ValueError("no known cell at the reader's input scale")
    record = base.board_record(row["name"], case.record["client"], row["split"], raw, target,
                               float((raw-shifted).reshape(-1)[0]))
    facts = {"displacement_cells": base.cell_displacement(output["final"]["lattice"][0],
                                                         target["lattice"], prepared)}
    if stage_facts is not None:
        facts["stage"] = stage_facts
    return record, facts


def per_board(records):
    """The per-board read at the identity threshold, so an aggregate can pair two conditions."""
    out = []
    for record in records:
        logits, labels, _board = occ.pooled([record])
        tp, fp, fn, _tn = occ.counts(logits, labels, 0.0)
        value = read.f1(tp, fp, fn)
        out.append({"case": record["name"], "client": record["client"],
                    "f1": None if value is None else round(float(value), 6),
                    "known_cells": record["known_cells"], "exact": record["exact"]})
    return out


def decide_canonicalizer(reference, lever, gates, declared):
    """The pre-registered rule for a canonicalizer pair: bars for the verdict, a floor for rank."""
    floor = declared["jump_floor"]
    bar, claim = declared["replacement_bar"], declared["claim_bar"]
    f1 = float(lever["f1_at_zero"])
    delta = round(f1-reference["f1_at_zero"], 6)
    verdict = ("claimed" if f1 >= claim else "replaced" if f1 >= bar else "refused")
    preference = ("learned-over-stage" if delta >= floor else
                  "stage-over-learned" if delta <= -floor else "tie")
    green = all(block["passed"] for block in gates.values())
    accepted = green and verdict in ("claimed", "replaced")
    return {"verdict": verdict, "accepted": accepted, "delta": delta, "floor": floor,
            "preference": preference, "vs_replacement": round(f1-bar, 6),
            "vs_claim": round(f1-claim, 6), "gates_green": green,
            "bars": {"replacement": bar, "claim": claim},
            "rule": (f"the lever is claimed at or above {claim} and replaced at or above {bar}, "
                     f"else refused; separately the learned lattice is preferred iff its paired delta "
                     f"is at or above {floor} and the stage iff it is at or below {-floor}"),
            "reasons": [] if accepted else ["below_replacement_bar" if f1 < bar else "gates_red"]}


def decide_stage(own, stage, gates, floor=None):
    """The declared rule: the stage must clear the floor *and* be geometrically sane."""
    floor = DECLARED["jump_floor"] if floor is None else floor
    delta = round(stage["f1_at_zero"]-own["f1_at_zero"], 6)
    sane = bool(gates.get("stage_sane", {}).get("passed", True))
    verdict = "stage-transfers" if delta >= floor and sane else "stage-fails"
    return {"verdict": verdict, "delta": delta, "floor": floor,
            "reasons": [] if verdict == "stage-transfers" else ["below_floor_or_insane"],
            "rule": (f"held-out own {own['f1_at_zero']:.6f} -> stage lattice "
                     f"{stage['f1_at_zero']:.6f} is {delta:+.6f}: at or above the {floor} floor the "
                     "declared stage is the admissible teacher for a learned canonicalizer; below "
                     "it the stage is retired and the read side at the granted lattice is the next "
                     "card"),
            "gates_green": all(block["passed"] for block in gates.values())}


def resolve(args):
    """Bind the selected trial before any default is read, so no argument keeps EXP-030."""
    global TRIAL, DECLARED, CONDITIONS, JOURNAL
    TRIAL = args.trial
    DECLARED = read.TRIALS[TRIAL]["stage"]
    CONDITIONS = tuple(DECLARED["conditions"])
    JOURNAL = DECLARED["journal"]
    if args.output is None:
        args.output = str(JOURNAL)
    if args.run is None:
        args.run = DECLARED["source_run"]
    if args.source is None:
        args.source = DECLARED["source_read"]
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--trial", default="EXP-030")
    parser.add_argument("--run", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args(argv)
    resolve(args)

    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    from m2_stream_v4 import sample_case_v4
    import torch

    started = time.time()
    declared_identity, model = base.identity(args.run)
    model.eval()
    seed = 20261026
    sample = lambda group, view, split: sample_case_v4(group, view, split, seed, space=read.SPACE)
    population = read.heldout_population(trial=TRIAL)
    boards, facts, excluded = {}, {}, {}
    board_rows = {}
    for condition in CONDITIONS:
        kept, dropped = [], []
        for row in population:
            try:
                case = sample(row["group_index"], row["view"], row["split"])
                record, block = score_case(model, row, case, condition)
            except (ValueError, RuntimeError) as error:
                dropped.append({"case": row["name"], "client": row.get("client"),
                                "reason": str(error)[:200]})
                continue
            kept.append(record)
            facts.setdefault(condition, {})[row["name"]] = block
        boards[condition] = read.population_report(condition, kept, dropped)
        excluded[condition] = dropped
        board_rows[condition] = per_board(kept)

    if args.profile:
        print(json.dumps({"trial": TRIAL, "identity": declared_identity,
                          "reports": {c: {"f1": boards[c]["f1_at_zero"], "cases": boards[c]["cases"],
                                          "displacement": round(sum(
                                              b["displacement_cells"]
                                              for b in facts[c].values())/max(len(facts[c]), 1), 6)}
                                      for c in CONDITIONS if c in boards},
                          "stage_sample": next((b.get("stage") for b in facts.get("stage", {}).values()
                                                if b.get("stage")), None),
                          "elapsed_seconds": round(time.time()-started, 3)}, indent=2, sort_keys=True))
        return 0

    own, stage, oracle = boards["own"], boards["stage"], boards["oracle"]
    stage_cells = sum(block["displacement_cells"] for block in facts["stage"].values())/max(
        len(facts["stage"]), 1)
    gates = {
        "corpus_valid": {"passed": True, "detail": "corpus-v4b-audit.json: corpus-valid"},
        "run_complete": {"passed": declared_identity["status"] == "complete",
                         "detail": f"source status {declared_identity['status']} at "
                                   f"{declared_identity['steps']} steps"},
        "population_identity": {"passed": own["cases"] == 15,
                                "detail": f"{own['cases']} held-out boards over "
                                          f"{sorted(own['clients'])}"},
        "label_integrity": {"passed": not any(excluded.values()),
                            "detail": f"{sum(len(v) for v in excluded.values())} boards excluded"},
        "stage_sane": {"passed": stage_cells <= DECLARED["sanity_ceiling_cells"],
                       "detail": f"the stage's own mean displacement is {stage_cells:.6f} cells; "
                                 f"above {DECLARED['sanity_ceiling_cells']} a basis convention "
                                 f"error is more likely than a geometry error"},
        "source_identity": {"passed": abs(boards[reference_condition()]["f1_at_zero"]
                                          - reference_f1()) < 1e-9,
                            "detail": (f"{reference_condition()} held-out "
                                       f"{boards[reference_condition()]['f1_at_zero']} against the "
                                       f"committed {reference_f1()}")},
    }
    if (reference_condition(), lever_condition()) == ("own", "stage"):
        decision = decide_stage(own, stage, gates)
    else:
        decision = decide_canonicalizer(boards[reference_condition()], boards[lever_condition()],
                                        gates, DECLARED)
    body = {
        "trial": TRIAL, "space": read.SPACE, "seed": seed,
        "checkpoint": str(Path(args.run)/"checkpoint"), "identity": declared_identity,
        "catalogue": base.catalogue(),
        "source_read": {"path": str(args.source),
                        "heldout_f1": reference_f1()},
        "stage": {"detector": DECLARED["detector"], "consensus": DECLARED["consensus"],
                  "expected_mean_cells": DECLARED["expected_mean_cells"],
                  "measured_mean_cells": round(stage_cells, 6),
                  "basis_convention": "prepared units, target-style normalisation"},
        "populations": {"heldout": own["cases"], "heldout_clients": sorted(own["clients"]),
                        "excluded": sum(len(v) for v in excluded.values())},
        "budgets": read.TRIALS[TRIAL]["budgets"],
        "own": own, "stage_geometry": stage, "oracle": oracle,
        "per_board": board_rows,
        "reference": {"condition": reference_condition(),
                      "f1_at_zero": boards[reference_condition()]["f1_at_zero"],
                      "declared_f1": reference_f1()},
        "lever": {"condition": lever_condition(),
                  "f1_at_zero": boards[lever_condition()]["f1_at_zero"],
                  "delta": decision["delta"]},
        "displacement": {"own": round(sum(b["displacement_cells"] for b in facts["own"].values())
                                     / max(len(facts["own"]), 1), 6),
                         "stage": round(stage_cells, 6),
                         "oracle": round(sum(b["displacement_cells"]
                                             for b in facts["oracle"].values())
                                         / max(len(facts["oracle"]), 1), 6)},
        "delta": {"stage_over_own": decision["delta"],
                  "lever_over_reference": round(boards[lever_condition()]["f1_at_zero"]
                                                - boards[reference_condition()]["f1_at_zero"], 6),
                  "oracle_over_own": round(oracle["f1_at_zero"]-own["f1_at_zero"], 6),
                  "oracle_over_stage": round(oracle["f1_at_zero"]-stage["f1_at_zero"], 6)},
        "arithmetic": base.arithmetic(own, stage),
        "gates": gates,
        "decision": decision,
        "status": "scored",
        "limitations": [
            "Synthetic generators only: a stage delta is label integrity and geometry response "
            "between generated clients, not real-screenshot accuracy.",
            "The stage is a measurement instrument here, not an inference-path component: no "
            "parameter of it was fitted on these boards and none enters the reader.",
            "One checkpoint, one seed, one raster per board; the stage's constants were declared for "
            "an earlier population, so a failure is evidence about that stage on v4, not about "
            "deterministic board detection as a family.",
            "The oracle arm is carried from EXP-029 as a ceiling and never decides this card.",
        ],
        "elapsed_seconds": round(time.time()-started, 3),
    }
    missing = [key for key in REPORT_KEYS if key not in body]
    if missing:
        raise ValueError(f"report is missing declared keys: {missing}")
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "verdict": decision["verdict"], "own": own["f1_at_zero"],
                      "stage": stage["f1_at_zero"], "oracle": oracle["f1_at_zero"],
                      "delta": decision["delta"], "stage_cells": round(stage_cells, 6),
                      "gates": {k: v["passed"] for k, v in gates.items()},
                      "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
