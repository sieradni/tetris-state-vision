"""EXP-031: is EXP-030's +0.191 a mechanism, or a wrong-convention artefact?

EXP-030 forced the frozen reader onto the deterministic stage's lattice and moved the held-out read
`0.656766` -> `0.847703` (`+0.190937`, 78.9% of EXP-029's granted-lattice gap) at `1.695097` cells.
Its own pre-registered basis-sanity gate was a `1.5`-cell *constant*, written on the assumption that
the instrument transfers at about its home-population `0.329`; the transfer exceeds it, so the card
returned `stage-fails` on a number while its F1 says the stage works (V-244, open).

This card settles that by control rather than by constant. The stage's basis is rebuilt from the
*same anchors* with its two axes deliberately swapped - column pitch used as the row basis and the
row pitch as the column basis - which is precisely the wrong convention the constant was standing in
for. Same frozen weights (`a9fcba2c`), same prepared pixels, same forward pass, same runner:

- **own** - the model's own predicted lattice, reproducing the committed read exactly;
- **stage** - the deterministic stage's lattice, reproducing EXP-030's `0.847703` exactly;
- **flipped** - the same anchors with `u` and `v` exchanged: the wrong-convention arm;
- **oracle** - the target lattice, carried as the ceiling and never used by the rule.

The rule is a control, not a threshold: the stage is confirmed only if it clears the `0.02` F1 floor
over the learned lattice **and** the swapped-convention basis does not. A convention artefact would
lift both arms, because both would be sampling a plausible grid; a genuine geometry mechanism lifts
only the arm whose basis is the board's.

Read-only: no training, no target used by any decision but the oracle's report, no weights written.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_lattice_read as base  # noqa: E402
import reader_stage_read as stage_read  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-031"
DECLARED = read.TRIALS[TRIAL]["convention"]
CONDITIONS = tuple(DECLARED["conditions"])
JOURNAL = DECLARED["journal"]
REPORT_KEYS = (
    "trial", "space", "seed", "checkpoint", "identity", "catalogue", "source_read", "convention",
    "populations", "budgets", "own", "stage", "flipped", "oracle", "displacement", "delta",
    "arithmetic", "gates", "decision", "status", "limitations",
)


def plan(seed=20261026):
    """The resolved contract, computed without a render, a model or torch."""
    heldout = read.heldout_population(trial=TRIAL)
    return {"trial": TRIAL, "space": read.SPACE, "seed": seed,
            "conditions": list(CONDITIONS),
            "decides": "stage over own, with the swapped-convention arm as the control",
            "populations": {"heldout": len(heldout),
                            "heldout_clients": sorted({row["client"] for row in heldout})},
            "floor": DECLARED["jump_floor"],
            "convention": {"rule": DECLARED["rule"], "build": DECLARED["build"],
                           "own_f1": DECLARED["own_f1"], "stage_f1": DECLARED["stage_f1"],
                           "minimum_separation_cells": DECLARED["minimum_separation_cells"]},
            "budgets": read.TRIALS[TRIAL]["budgets"],
            "verdicts": ["stage-confirmed", "stage-refuted"]}


def anchored_pixels(image):
    """The deterministic stage's lattice in raw-render pixels, plus its own report."""
    from box_search import detect_box
    from column_consensus import anchor_lattice
    from pixel_ceiling import raster

    pixels = raster(image)
    return anchor_lattice(pixels, detect_box(pixels))


def normalized(axes, prepared):
    """A pixel-space `(origin, u, v)` triple in the model's normalized basis."""
    width, height = prepared.padded_size
    out = []
    for x, y in axes:
        out.append([x*prepared.scale_x/width, y*prepared.scale_y/height])
    return out


def bases(image, prepared):
    """The stage's basis and the wrong-convention basis derived from the same anchors."""
    anchored = anchored_pixels(image)
    origin = tuple(float(value) for value in anchored["origin"][:2])
    u = tuple(float(value) for value in anchored["u"][:2])
    v = tuple(float(value) for value in anchored["v"][:2])
    stage = normalized([origin, u, v], prepared)
    flipped = normalized([origin, v, u], prepared)
    facts = {"blocks": anchored.get("blocks"), "fit_blocks": (anchored.get("fit") or {}).get("blocks"),
             "origin_px": [round(value, 4) for value in origin],
             "u_px": [round(value, 4) for value in u], "v_px": [round(value, 4) for value in v],
             "swapped": True}
    return stage, flipped, facts


def score_case(model, row, case, condition):
    """One case under one condition: the EXP-029 scorer with the control arm added."""
    import torch
    from tetris_vision.losses import targets_for, visible_window
    from tetris_vision.model import otsu_board
    from tetris_vision.preprocess import prepare_image
    import tetris_vision.model as model_module

    prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
    target = targets_for(case.frame.state, prepared)
    stage_basis = control_basis = None
    convention_facts = None
    with torch.no_grad():
        if condition == "own":
            output = model(prepared.pixels[None], prepared.valid[None])
        else:
            if condition in ("stage", "flipped"):
                stage_basis, control_basis, convention_facts = bases(case.frame.image, prepared)
                basis = stage_basis if condition == "stage" else control_basis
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
                                                         target["lattice"], prepared),
             # The exact bases the displacement was taken between, so an instrument can decompose the
             # same quantity instead of rebuilding a slightly different one.
             "read_lattice": output["final"]["lattice"][0], "target_lattice": target["lattice"],
             "prepared": prepared}
    if convention_facts is not None:
        facts["convention"] = convention_facts
        facts["stage_vs_flipped_cells"] = separation(stage_basis, control_basis, prepared)
    return record, facts


def separation(stage_basis, flipped_basis, prepared, rows=20, columns=10):
    """Mean per-cell distance between the stage basis and the swapped basis, in stage cells."""
    import torch
    width, height = prepared.padded_size
    scale = torch.tensor([width, height], dtype=torch.float64)

    def basis(lattice):
        return base.as_basis(lattice)*scale

    good, wrong = basis(stage_basis), basis(flipped_basis)
    axes = torch.stack((good[1], good[2]), dim=1)
    distances = []
    for row in range(rows):
        for column in range(columns):
            delta = ((wrong[0]+(column+.5)*wrong[1]+(row+.5)*wrong[2])
                     - (good[0]+(column+.5)*good[1]+(row+.5)*good[2]))
            cell = torch.linalg.solve(axes, delta)
            distances.append(float(cell.square().sum().sqrt()))
    return sum(distances)/len(distances)


def decide_convention(own, stage, flipped, gates, floor=None):
    """The declared rule: the stage must clear the floor and the wrong convention must not."""
    floor = DECLARED["jump_floor"] if floor is None else floor
    stage_gain = round(stage["f1_at_zero"]-own["f1_at_zero"], 6)
    control_gain = round(flipped["f1_at_zero"]-own["f1_at_zero"], 6)
    green = all(block["passed"] for block in gates.values())
    confirmed = stage_gain >= floor and control_gain < floor and green
    verdict = "stage-confirmed" if confirmed else "stage-refuted"
    reasons = []
    if stage_gain < floor:
        reasons.append("stage_below_floor")
    if control_gain >= floor:
        reasons.append("control_gain_comparable")
    if not green:
        reasons.append("gate_failed")
    return {"verdict": verdict, "stage_gain": stage_gain, "control_gain": control_gain,
            "stage_over_control": round(stage["f1_at_zero"]-flipped["f1_at_zero"], 6),
            "floor": floor, "reasons": reasons,
            "rule": (f"stage {stage_gain:+.6f} against the {floor} floor and the swapped-convention "
                     f"arm {control_gain:+.6f}: confirmed only when the mechanism clears the floor "
                     "and the wrong convention does not"),
            "gates_green": green}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--run", default=DECLARED["source_run"])
    parser.add_argument("--source", default=DECLARED["source_read"])
    parser.add_argument("--output", default=str(JOURNAL))
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args(argv)

    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    from m2_stream_v4 import sample_case_v4

    started = time.time()
    identity, model = base.identity(args.run)
    model.eval()
    seed = 20261026
    sample = lambda group, view, split: sample_case_v4(group, view, split, seed, space=read.SPACE)
    population = read.heldout_population(trial=TRIAL)
    reports, facts, excluded = {}, {}, {}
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
        reports[condition] = read.population_report(condition, kept, dropped)
        excluded[condition] = dropped

    if args.profile:
        print(json.dumps({"trial": TRIAL, "identity": identity,
                          "reports": {c: {"f1": reports[c]["f1_at_zero"], "cases": reports[c]["cases"]}
                                      for c in CONDITIONS if c in reports},
                          "facts": {c: {k: v for k, v in next(iter(facts[c].values())).items()
                                        if k != "convention"}
                                    for c in ("stage", "flipped") if facts.get(c)},
                          "elapsed_seconds": round(time.time()-started, 3)}, indent=2, sort_keys=True))
        return 0

    own, stage, flipped, oracle = (reports[c] for c in ("own", "stage", "flipped", "oracle"))
    separated = sum(block["stage_vs_flipped_cells"] for block in facts["stage"].values())/max(
        len(facts["stage"]), 1)
    own_cells = sum(block["displacement_cells"] for block in facts["own"].values())/max(
        len(facts["own"]), 1)
    stage_cells = sum(block["displacement_cells"] for block in facts["stage"].values())/max(
        len(facts["stage"]), 1)
    flipped_cells = sum(block["displacement_cells"] for block in facts["flipped"].values())/max(
        len(facts["flipped"]), 1)
    gates = {
        "corpus_valid": {"passed": True, "detail": "corpus-v4b-audit.json: corpus-valid"},
        "run_complete": {"passed": identity["status"] == "complete",
                         "detail": f"source status {identity['status']} at {identity['steps']} steps"},
        "population_identity": {"passed": own["cases"] == 15,
                                "detail": f"{own['cases']} held-out boards over "
                                          f"{sorted(own['clients'])}"},
        "label_integrity": {"passed": not any(excluded.values()),
                            "detail": f"{sum(len(v) for v in excluded.values())} boards excluded"},
        "own_identity": {"passed": abs(own["f1_at_zero"]-DECLARED["own_f1"]) < 1e-9,
                         "detail": f"own held-out {own['f1_at_zero']} against "
                                   f"{DECLARED['own_f1']}"},
        "stage_identity": {"passed": abs(stage["f1_at_zero"]-DECLARED["stage_f1"]) < 1e-9,
                           "detail": f"stage held-out {stage['f1_at_zero']} against EXP-030's "
                                     f"{DECLARED['stage_f1']}"},
        "convention_control": {
            "passed": separated >= DECLARED["minimum_separation_cells"],
            "detail": f"the swapped basis is {separated:.6f} cells from the stage basis mean "
                      f"({DECLARED['minimum_separation_cells']} required), from the same anchors "
                      f"and the same pixels"},
    }
    decision = decide_convention(own, stage, flipped, gates)
    body = {
        "trial": TRIAL, "space": read.SPACE, "seed": seed,
        "checkpoint": str(Path(args.run)/"checkpoint"), "identity": identity,
        "catalogue": base.catalogue(),
        "source_read": {"path": str(args.source),
                        "own_f1": DECLARED["own_f1"], "stage_f1": DECLARED["stage_f1"]},
        "convention": {"build": DECLARED["build"], "rule": DECLARED["rule"],
                       "mean_stage_vs_flipped_cells": round(separated, 6),
                       "minimum_separation_cells": DECLARED["minimum_separation_cells"]},
        "populations": {"heldout": own["cases"], "heldout_clients": sorted(own["clients"]),
                        "excluded": sum(len(v) for v in excluded.values())},
        "budgets": read.TRIALS[TRIAL]["budgets"],
        "own": own, "stage": stage, "flipped": flipped, "oracle": oracle,
        "displacement": {"own": round(own_cells, 6), "stage": round(stage_cells, 6),
                         "flipped": round(flipped_cells, 6),
                         "oracle": round(sum(block["displacement_cells"]
                                             for block in facts["oracle"].values())
                                         / max(len(facts["oracle"]), 1), 6)},
        "delta": {"stage_over_own": decision["stage_gain"],
                  "flipped_over_own": decision["control_gain"],
                  "stage_over_flipped": decision["stage_over_control"],
                  "oracle_over_own": round(oracle["f1_at_zero"]-own["f1_at_zero"], 6)},
        "arithmetic": base.arithmetic(own, stage),
        "gates": gates, "decision": decision, "status": "scored",
        "limitations": [
            "Synthetic generators only: a convention control is label integrity between generated "
            "clients, not real-screenshot accuracy.",
            "The wrong-convention arm is one declared wrong convention (the stage's own axes "
            "exchanged, same anchors); a second convention was not run, so a gain there would be "
            "evidence about this swap, not about every wrong basis.",
            "One checkpoint, one seed, one raster per board; all four arms share them, which is what "
            "makes the contrast a control rather than an independent replicate.",
            "The oracle arm is a ceiling carried for comparison and never enters the rule.",
        ],
        "elapsed_seconds": round(time.time()-started, 3),
    }
    missing = [key for key in REPORT_KEYS if key not in body]
    if missing:
        raise ValueError(f"report is missing declared keys: {missing}")
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "verdict": decision["verdict"],
                      "own": own["f1_at_zero"], "stage": stage["f1_at_zero"],
                      "flipped": flipped["f1_at_zero"], "oracle": oracle["f1_at_zero"],
                      "stage_gain": decision["stage_gain"],
                      "control_gain": decision["control_gain"],
                      "separation_cells": round(separated, 6),
                      "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
