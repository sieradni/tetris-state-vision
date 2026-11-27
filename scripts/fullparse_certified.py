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



def cell_pin(case, registered):
    """Exact full-cell reproduction of the registration's committed cells."""
    rows = case.frame.state.board.rows
    mapping, known, occupied = registered["mapping"], registered["known"], registered["occupied"]
    def occupancy(cell):
        return bool(getattr(cell, "occupied", False))

    best = None
    for orientation in ("bottom-first", "top-first"):
        agree = total = 0
        for index, target in enumerate(mapping):
            if target is None or not known[target]:
                continue
            total += 1
            r, c = target // 10, target % 10
            row = rows[r] if orientation == "bottom-first" else rows[len(rows) - 1 - r]
            agree += int(occupancy(row[c]) == bool(occupied[target]))
        score = (agree, total)
        if best is None or score > best[0]:
            best = (score, orientation, total)
    (agree, total), orientation, _ = best
    return {"cells": total, "agree": agree, "orientation": orientation,
            "exact": total > 0 and agree == total}


def hand_check(case):
    """Decode the committed component tokens against the scene's own queue and hold."""
    from tetris_vision.components import component_tensors

    labels = component_tensors([case.frame.state], capacity=64)
    tokens = [int(v) for v in labels["queue_tokens"][0]]
    mask = [bool(v) for v in labels["queue_token_known"][0]]
    pieces = "IOTSZJL"
    decoded = ["EOS" if token == 7 else pieces[token] for token, k in zip(tokens, mask) if k]
    items = [item.piece for item in case.frame.state.queue.items]
    with_end = decoded + (["EOS"] if decoded and decoded[-1] != "EOS" else [])
    scene = [str(piece) for piece in items]
    queue_agree = decoded[:-1] == scene if decoded and decoded[-1] == "EOS" else decoded == scene
    hold_index = int(labels["hold_piece"][0])
    hold_piece = str(case.frame.state.hold.piece)
    return {"case": None, "committed_tokens": decoded, "scene_queue_items": scene,
            "token_order_matches_scene": queue_agree,
            "committed_hold_index": hold_index,
            "committed_hold_piece": pieces[hold_index] if 0 <= hold_index < 7 else None,
            "scene_hold": hold_piece,
            "hold_matches_scene": hold_piece in pieces and pieces.index(hold_piece) == hold_index}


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
    registered = {case["sample_id"]: case for case in REG["cases"]}
    pins, checks = [], []
    for row, case in zip(rows, cases):
        pin = cell_pin(case, registered[row["name"]])
        pin["board"] = row["name"]
        pins.append(pin)
        if len(checks) < 3:
            check = hand_check(case)
            check["case"] = row["name"]
            checks.append(check)
    report = instrument.parse_report(rows, cases, str(ROOT / "runs" / "exp044-d240-fit"))
    report["cell_pin"] = {"boards": len(pins), "exact_boards": sum(int(pin["exact"]) for pin in pins),
                          "cells": sum(pin["cells"] for pin in pins),
                          "agreement": sum(pin["agree"] for pin in pins), "per_board": pins}
    report["hand_check"] = checks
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
