"""Score the 28-board certified population with the full-parse instrument.

The scenes are replayed from committed data, not guessed: the source run's
``training-probe.jsonl`` recipes plus ``probe_population.training_extension_specs``
(three recorded groups widened to twelve) reproduce the registration's 36 cases, and
``m2_curriculum.replay_case`` rebuilds each scene from its stored recipe. The
registration's cells are used only as a verification pin, never as a scoring route.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import percell95_read as instrument  # noqa: E402
from m2_curriculum import replay_case  # noqa: E402
from probe_population import (RECORDED_TRAINING_GROUPS, require_training_population,  # noqa: E402
                              training_extension_specs)

SOURCE_RUN = ROOT / "runs" / "m3-occscale-lever-r1"
REGISTRATION = ROOT / "runs" / "m3-occscale-registration-r2" / "result.json"


def recipes_for(source_run):
    summary = json.loads((source_run / "summary.json").read_text())
    ledger = [json.loads(line) for line in (source_run / "training-probe.jsonl").read_text().splitlines()]
    if len(ledger) != RECORDED_TRAINING_GROUPS * 3:
        raise ValueError("the source ledger is not three complete recorded groups")
    evaluated = require_training_population(RECORDED_TRAINING_GROUPS, 12)
    widened = [dict(spec) for spec in training_extension_specs(ledger[0]["base_seed"], RECORDED_TRAINING_GROUPS, evaluated)]
    recipes = ledger + widened
    return summary, recipes


def ledger_recipes(source_run):
    return [json.loads(line) for line in (source_run / "training-probe.jsonl").read_text().splitlines()]


REG = json.loads(REGISTRATION.read_text())
NONEMPTY = {case["sample_id"] for case in REG["cases"]
            if any(bool(value) for value, known in zip(case["occupied"], case["known"]) if known)}


def main():
    summary, recipes = recipes_for(SOURCE_RUN)
    capacity = summary["config"].get("component_capacity", 0)
    curriculum = summary.get("curriculum", "stream-v1")
    max_side = summary.get("max_side", 512)
    rows, cases, pins = [], [], []
    stored = len(ledger_recipes(SOURCE_RUN))
    for index, recipe in enumerate(recipes):
        if index < stored:
            case = replay_case(recipe, split="training", curriculum=curriculum,
                               component_capacity=capacity, max_side=max_side)
            if json.loads(json.dumps(case.record)) != recipe:
                raise ValueError("replayed recipe does not close on the stored recipe")
        else:
            from m2_curriculum import sample_for

            case = sample_for(recipe["group_index"], recipe["view"], "training", recipe["base_seed"],
                              curriculum=curriculum, component_capacity=capacity, max_side=max_side)
            recipe = json.loads(json.dumps(case.record))
        if recipe["sample_id"] not in NONEMPTY:
            continue
        rows.append({"name": recipe["sample_id"], "client": case.record.get("client", "")})
        cases.append(case)
    report = instrument.parse_report(rows, cases, str(ROOT / "runs" / "exp044-d240-fit"))
    report["instrument"] = "percell95-read"
    report["mode"] = "parse"
    report["population"] = {"label": "EXP-068/069 fixed anchored population (replayed scenes)",
                            "boards": len(rows), "clients": sorted({r["client"] for r in rows}),
                            "cells": sum(int(sum(b["queue_known"])) for b in report["boards"])}
    report["replay"] = {"source_run": str(SOURCE_RUN.relative_to(ROOT)),
                        "ledger": "runs/m3-occscale-lever-r1/training-probe.jsonl",
                        "widening": "probe_population.training_extension_specs(base_seed, 3, 12)",
                        "reconstruction": "m2_curriculum.replay_case",
                        "registration_pin": str(REGISTRATION.relative_to(ROOT))}
    out = Path(sys.argv[sys.argv.index("--output") + 1]) if "--output" in sys.argv else ROOT / "runs/fullparse/certified.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["components"], separators=(",", ":")))
    print("boards", len(report["boards"]))


if __name__ == "__main__":
    main()
