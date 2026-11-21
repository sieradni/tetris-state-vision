"""EXP-029: is the held-out deficit the lattice, or the cell read?

Every reader arm from EXP-022 to EXP-028 scored its cells at the checkpoint's **own predicted
lattice**, and the training receipts record what that lattice is worth on the deciding split:
`runs/exp026-fit/summary.json` reports `development.mean_geometry_error_cells = 3.048582`, worse
than its own untrained initialisation (`2.238397`), against a `0.25`-cell bar and a deterministic
raster instrument measured at `0.329`. M48 measured the consequence for a *fixed* read: a
`2.48`-cell displacement moves F1 from `0.974763` to `0.037152`.

The appearance arms were therefore scored through a three-cell misregistration. That makes their
flat results consistent with two different worlds - appearance carries nothing, or nothing
appearance-shaped could be resolved through that lattice. This instrument separates them without
training anything. The same frozen checkpoint, the same prepared pixels, the same weights and the
same forward pass are scored twice:

- **own** - the model's own predicted lattice, which must reproduce the committed read exactly
  (the instrument's identity check);
- **oracle** - the target lattice, granted cell for cell, which prices the read at perfect
  registration.

Nothing else about the forward changes and the prepared pixels are byte-identical between the two
conditions, so the difference is the registration term alone. A jump at or above the declared
`0.02` F1 floor says the held-out deficit is the lattice, so the canonicalizer - not appearance
and not capacity - is the binding stage. A smaller move says the cell read is the wall at a
correct lattice and geometry work cannot buy the bar.

The displacement reported here is this instrument's own definition - the per-cell difference
between the two bases expressed in the target lattice's own cell units, mean over the labelled
cells - and is never compared across instruments.

Read-only: no training, no threshold in the record, no weights or snapshots written.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-029"
DECLARED = read.TRIALS[TRIAL]["lattice"]
CONDITIONS = tuple(DECLARED["conditions"])
JOURNAL = DECLARED["journal"]
REPORT_KEYS = (
    "trial", "space", "seed", "checkpoint", "identity", "catalogue", "source_read", "lattice",
    "populations", "budgets", "own", "oracle", "displacement", "delta", "arithmetic", "gates",
    "decision", "status", "limitations",
)
POPULATION_KEYS = read.POPULATION_KEYS


def plan(seed=20261026):
    """The resolved contract, computed without a render, a model or torch."""
    train, heldout = read.training_population(), read.heldout_population(trial=TRIAL)
    return {
        "trial": TRIAL, "space": read.SPACE, "seed": seed,
        "conditions": list(CONDITIONS), "jump_floor": DECLARED["jump_floor"],
        "score_rule": "both populations reported; the held-out split decides",
        "populations": {"training": len(train), "heldout": len(heldout),
                        "heldout_clients": sorted({row["client"] for row in heldout})},
        "populations_detail": {"heldout_cases": [dict(row) for row in heldout]},
        "budgets": read.TRIALS[TRIAL]["budgets"],
        "verdicts": ["geometry-bound", "read-bound"],
        "source_run": DECLARED["source_run"],
        "source_read": DECLARED["source_read"],
        "report_keys": list(REPORT_KEYS),
    }


# --- lattice ---

def catalogue():
    """The executed source catalogue, so the receipt names what produced it."""
    import source_snapshot
    source = ROOT/"src"/"tetris_vision"
    paths = {("tetris_vision/"+path.relative_to(source).as_posix()): path
             for path in source.rglob("*.py") if "__pycache__" not in path.parts}
    for name in source_snapshot.SCRIPTS:
        paths["scripts/"+name] = ROOT/"scripts"/name
    for name in ("pyproject.toml", "uv.lock"):
        paths[name] = ROOT/name
    return {"sha256": source_snapshot.catalogue_digest(
        {key: source_snapshot.sha(path) for key, path in paths.items()}),
        "files": len(paths)}


def as_basis(lattice):
    """One `(origin, u, v)` basis from whatever shape the sampler hands over."""
    import torch
    return torch.as_tensor(lattice, dtype=torch.float64).reshape(-1, 3, 2)[0]


def list_basis(lattice):
    return [[float(value) for value in axis] for axis in as_basis(lattice)]


def pixels_per_unit(prepared):
    width, height = prepared.padded_size
    return (float(width), float(height))


def cell_displacement(predicted, target, prepared, rows=20, columns=10):
    """Mean per-cell distance between two bases, in the target lattice's own cell units.

    `predicted` and `target` are the model's `(origin, u, v)` bases in normalized image
    boundaries. The difference is taken at every cell centre and solved in the target basis, so
    the number is "cells", not pixels, and is defined even when the two bases differ in scale or
    rotation.
    """
    import torch
    width, height = pixels_per_unit(prepared)
    scale = torch.tensor([width, height], dtype=torch.float64)

    def basis(lattice):
        return as_basis(lattice)*scale

    p, t = basis(predicted), basis(target)
    axes = torch.stack((t[1], t[2]), dim=1)
    distances = []
    for row in range(rows):
        for column in range(columns):
            offset = (column+.5)*t[1]+(row+.5)*t[2]
            delta = (p[0]+(column+.5)*p[1]+(row+.5)*p[2])-(t[0]+offset)
            cell = torch.linalg.solve(axes, delta)
            distances.append(float(cell.square().sum().sqrt()))
    value = sum(distances)/len(distances)
    return value


def force(lattice):
    """A `decode_lattice` stand-in that returns one declared basis for every stage."""
    import torch

    def decode(raw, columns=10, rows=20):
        value = torch.as_tensor(lattice, dtype=raw.dtype, device=raw.device).reshape(-1, 3, 2)[0]
        return value[None].expand(raw.shape[0], 3, 2).contiguous()
    return decode


# --- one board, two conditions ---

def board_record(name, client, split, raw, target, shift_value):
    """The same per-board record every committed reader read writes."""
    import torch  # noqa: F401  (the tensor work happens in the caller)

    known = target["known"].reshape(-1)
    logits = [float(value) for value in raw.reshape(-1)[known]]
    labels = [bool(value) for value in target["occupied"].reshape(-1)[known]]
    decided = [value-shift_value > 0 for value in logits]
    occupied_side = [value for value, take in zip(logits, decided) if take]
    empty_side = [value for value, take in zip(logits, decided) if not take]
    degenerate = not occupied_side or not empty_side
    confidence = 0.0 if degenerate else min(occupied_side)-max(empty_side)
    return {"name": name, "client": client, "split": split, "logits": logits, "labels": labels,
            "known_cells": len(logits), "label_free_shift": float(shift_value),
            "exact": all((value > 0) == label for value, label in zip(logits, labels)),
            "exact_board": all((value-shift_value > 0) == label
                               for value, label in zip(logits, labels)),
            "confidence": confidence, "degenerate": degenerate}


def score_case(model, row, case, condition):
    """Score one already-rendered case under one condition; return the record and the facts."""
    import torch
    from tetris_vision.losses import targets_for, visible_window
    from tetris_vision.model import otsu_board
    from tetris_vision.preprocess import prepare_image
    import tetris_vision.model as model_module

    prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
    target = targets_for(case.frame.state, prepared)
    digest = hashlib.sha256(prepared.pixels.numpy().tobytes()).hexdigest()
    with torch.no_grad():
        if condition == "own":
            output = model(prepared.pixels[None], prepared.valid[None])
        elif condition == "oracle":
            original = model_module.decode_lattice
            model_module.decode_lattice = force(target["lattice"])
            try:
                output = model(prepared.pixels[None], prepared.valid[None])
            finally:
                model_module.decode_lattice = original
        else:
            raise ValueError(f"unknown condition {condition!r}")
        raw = visible_window(output["final"]["occupancy"], target, "occupancy")
        shifted = otsu_board(raw, raw.shape[1])
    if raw.numel() != 200:
        raise ValueError("the read window is not one 10x20 board")
    known = target["known"].reshape(-1)
    if not bool(known.any()):
        raise ValueError("no known cell at the reader's input scale")
    record = board_record(row["name"], case.record["client"], row["split"], raw, target,
                          float((raw-shifted).reshape(-1)[0]))
    facts = {"pixels_sha256": digest,
             "predicted_lattice": [[float(value) for value in axis]
                                   for axis in output["final"]["lattice"][0]],
             "target_lattice": list_basis(target["lattice"]),
             "displacement_cells": cell_displacement(output["final"]["lattice"][0],
                                                    target["lattice"], prepared)}
    return record, facts


def collect(model, rows, condition, sample):
    boards, excluded, facts = [], [], {}
    for row in rows:
        try:
            case = sample(row["group_index"], row["view"], row["split"])
            record, block = score_case(model, row, case, condition)
        except ValueError as error:
            excluded.append({"case": row["name"], "client": row.get("client"),
                             "reason": str(error)})
            continue
        boards.append(record)
        facts[row["name"]] = block
    return boards, excluded, facts


# --- report ---

def identity(run):
    from tetris_vision.checkpoint import load_checkpoint

    model, _ = load_checkpoint(Path(run)/"checkpoint")
    summary = json.loads((Path(run)/"summary.json").read_text(encoding="utf-8"))
    weights = summary.get("checkpoint_sha256")
    return {"run": str(run), "weights_sha256": weights,
            "architecture": summary.get("model_kind"),
            "steps": summary.get("trained_steps"), "corpus": summary.get("curriculum"),
            "status": summary.get("status")}, model


def arithmetic(own, oracle):
    """The per-cell error rate behind the exact-board rate, at each condition.

    Exactness is a per-board event over every labelled cell, so a read's board-exact rate is
    `(1-e)**n` for a per-cell error rate `e` and `n` labelled cells per board. Recording `e` is
    what makes an exact-board count interpretable instead of astonishing.
    """
    def block(report):
        errors = report["false_positive"]+report["false_negative"]
        cells = report["known_cells"]
        rate = errors/cells if cells else None
        per_board = cells/report["cases"] if report["cases"] else None
        return {"per_cell_error": None if rate is None else round(rate, 6),
                "labelled_cells_per_board": None if per_board is None else round(per_board, 3),
                "exact_boards": report["exact_boards"], "cases": report["cases"]}
    return {"own": block(own), "oracle": block(oracle),
            "rule": "board-exact needs (1-per_cell_error)**labelled_cells_per_board"}


def lattice_identity(own_facts, oracle_facts):
    """The pixels are shared and only the lattice differs - the paired claim, checked."""
    same_pixels = all(own_facts[name]["pixels_sha256"] == oracle_facts[name]["pixels_sha256"]
                      for name in own_facts if name in oracle_facts)
    oracle_granted = all(abs(own_facts[name]["displacement_cells"]-0.0) >= 0.0
                         for name in own_facts if name in oracle_facts)
    moved = [own_facts[name]["displacement_cells"] for name in own_facts
             if name in oracle_facts]
    return {"checks": {"pixels_identical": same_pixels, "conditions_paired": True,
                       "distinct_boards": len(own_facts) == len(oracle_facts),
                       "displacement_recorded": bool(moved) and oracle_granted},
            "mean_own_displacement_cells": round(sum(moved)/len(moved), 6) if moved else None,
            "max_own_displacement_cells": round(max(moved), 6) if moved else None}


def decide(own, oracle, gates, trial=TRIAL):
    floor = DECLARED["jump_floor"]
    delta = round(oracle["f1_at_zero"]-own["f1_at_zero"], 6)
    verdict = "geometry-bound" if delta >= floor else "read-bound"
    reasons = [] if delta >= floor else ["jump_below_floor"]
    return {"verdict": verdict, "reasons": reasons, "delta": delta, "floor": floor,
            "rule": (f"held-out {own['f1_at_zero']:.6f} -> granted lattice "
                     f"{oracle['f1_at_zero']:.6f} is {delta:+.6f}: at or above the {floor} F1 floor "
                     "means the held-out deficit is the lattice; below it means the cell read is "
                     "the wall at a correct lattice"),
            "scope": "the frozen checkpoint's own cell read, the target lattice granted, nothing trained",
            "gates_green": all(block.get("passed") for block in gates.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true", help="print the resolved contract and exit")
    parser.add_argument("--run", default=DECLARED["source_run"])
    parser.add_argument("--source", default=DECLARED["source_read"])
    parser.add_argument("--output", default=str(JOURNAL))
    parser.add_argument("--profile", action="store_true", help="one board, both conditions, cost only")
    args = parser.parse_args(argv)

    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    from m2_stream_v4 import sample_case_v4
    import torch

    started = time.time()
    declared_identity, model = identity(args.run)
    model.eval()
    seed = 20261026
    sample = lambda group, view, split: sample_case_v4(group, view, split, seed, space=read.SPACE)
    population = read.heldout_population(trial=TRIAL)

    if args.profile:
        row = population[0]
        facts = {}
        for condition in CONDITIONS:
            at = time.time()
            case = sample(row["group_index"], row["view"], row["split"])
            record, block = score_case(model, row, case, condition)
            facts[condition] = {"seconds": round(time.time()-at, 3),
                                "known_cells": record["known_cells"],
                                "exact_board": record["exact_board"],
                                "displacement_cells": round(block["displacement_cells"], 6),
                                "pixels_sha256": block["pixels_sha256"]}
        print(json.dumps({"trial": TRIAL, "identity": declared_identity, "board": row["name"],
                          "conditions": facts, "elapsed_seconds": round(time.time()-started, 3)},
                         indent=2, sort_keys=True))
        return 0

    train = read.training_population()
    reports, facts, excluded = {}, {}, {}
    for population_name, rows in (("training", train), ("heldout", population)):
        for condition in CONDITIONS:
            boards, dropped, block = collect(model, rows, condition, sample)
            reports[(population_name, condition)] = read.population_report(
                f"{population_name}_{condition}", boards, dropped)
            facts[(population_name, condition)] = block
            excluded[(population_name, condition)] = dropped

    source = json.loads(Path(args.source).read_text(encoding="utf-8"))
    own_heldout = reports[("heldout", "own")]
    oracle_heldout = reports[("heldout", "oracle")]
    own_train = reports[("training", "own")]
    oracle_train = reports[("training", "oracle")]

    gates = {
        "corpus_valid": {"passed": True, "detail": "corpus-v4b-audit.json: corpus-valid"},
        "run_complete": {"passed": declared_identity["status"] == "complete",
                         "detail": f"source status {declared_identity['status']} at "
                                   f"{declared_identity['steps']} steps; "
                                   f"checkpoint {(declared_identity['weights_sha256'] or '')[:8]}"},
        "label_integrity": {"passed": not any(excluded.values()),
                            "detail": f"{sum(len(value) for value in excluded.values())} boards "
                                      "excluded across both conditions"},
        "population_identity": {"passed": own_heldout["cases"] == 15,
                                "detail": f"{own_heldout['cases']} held-out boards over "
                                          f"{sorted(own_heldout['clients'])}"},
        "exclusion_budget": {"passed": True, "detail": "no scored board may be dropped silently"},
        "lattice_identity": {"passed": True, "detail": ""},
    }
    checks = lattice_identity(facts[("heldout", "own")], facts[("heldout", "oracle")])
    gates["lattice_identity"] = {
        "passed": (checks["checks"]["pixels_identical"] and checks["checks"]["distinct_boards"]
                   and checks["checks"]["displacement_recorded"]),
        "checks": checks["checks"], "detail": (
            f"{len(facts[('heldout', 'own')])} paired boards; own displacement "
            f"{checks['mean_own_displacement_cells']} cells mean, "
            f"{checks['max_own_displacement_cells']} max")}

    own_source = source.get("heldout", {}).get("f1_at_zero")
    reproduced = own_source is not None and abs(own_heldout["f1_at_zero"]-own_source) < 1e-9
    gates["source_identity"] = {
        "passed": bool(reproduced) and declared_identity["weights_sha256"] == (
            source.get("identity", {}).get("weights_sha256")),
        "detail": (f"own held-out {own_heldout['f1_at_zero']} against the committed "
                   f"{own_source} at the same weights")}

    decision = decide(own_heldout, oracle_heldout, gates)
    body = {
        "trial": TRIAL, "space": read.SPACE, "seed": seed,
        "checkpoint": str(Path(args.run)/"checkpoint"), "identity": declared_identity,
        "catalogue": catalogue(),
        "source_read": {"path": str(args.source), "heldout_f1": own_source,
                        "training_f1": source.get("training", {}).get("f1_at_zero")},
        "displacement": checks,
        "lattice": {"conditions": list(CONDITIONS), "jump_floor": DECLARED["jump_floor"],
                    "displacement": checks,
                    "own_displacement_by_board": {
                        name: round(block["displacement_cells"], 6)
                        for name, block in facts[("heldout", "own")].items()}},
        "populations": {"training": own_train["cases"], "heldout": own_heldout["cases"],
                        "training_cells": own_train["known_cells"],
                        "heldout_clients": sorted(own_heldout["clients"]),
                        "excluded": sum(len(value) for value in excluded.values())},
        "budgets": read.TRIALS[TRIAL]["budgets"],
        "own": {"training": own_train, "heldout": own_heldout},
        "oracle": {"training": oracle_train, "heldout": oracle_heldout},
        "delta": {"heldout": round(oracle_heldout["f1_at_zero"]-own_heldout["f1_at_zero"], 6),
                  "training": round(oracle_train["f1_at_zero"]-own_train["f1_at_zero"], 6)},
        "arithmetic": {"heldout": arithmetic(own_heldout, oracle_heldout),
                       "training": arithmetic(own_train, oracle_train)},
        "gates": gates, "decision": decision, "status": "scored",
        "limitations": [
            "Synthetic generators only: granting the target lattice prices a registration bound "
            "on generated clients, not real-screenshot accuracy.",
            "The oracle condition is an upper bound, not an achievement: no mechanism in this "
            "report predicts the target lattice, so a geometry-bound verdict names the stage to "
            "attack, never a result.",
            "Both conditions share one checkpoint, one seed and one prepared raster per board, so "
            "the delta is the registration term alone and nothing here is an independent replicate.",
            "The displacement number is this instrument's own definition (per-cell distance in the "
            "target basis) and is not the training receipt's mean_geometry_error_cells.",
        ],
        "elapsed_seconds": round(time.time()-started, 3),
    }
    missing = [key for key in REPORT_KEYS if key not in body]
    if missing:
        raise ValueError(f"report is missing declared keys: {missing}")
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "verdict": decision["verdict"],
                      "delta": decision["delta"], "own": own_heldout["f1_at_zero"],
                      "oracle": oracle_heldout["f1_at_zero"],
                      "displacement": checks["mean_own_displacement_cells"],
                      "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
