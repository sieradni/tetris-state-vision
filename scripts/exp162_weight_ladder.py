"""EXP-162: does any single global weight hold all three held-out clients?

EXP-161 read the union at `w = 8` on `1,440` boards and refused the compound by `0.005965` on `fourtris` and
`0.000663` on `fourwide`'s direction check, while the pooled read cleared its `+0.030` bar by `+0.041209`. Its
per-client paired means are separable on both sides of the trade at both spent weights - the two same-kind clients
lose, `fourwide` gains at the control end - so the question this card decides is whether the trade has a window: is
there a weight on the declared ladder at which all four components clear at once?

Two rungs are read, `w = 16` and `w = 32`, the ones EXP-160 read at `720` boards and nobody has read at this
population. Nothing else moves: the same `1,490,400` cells, the same fit, the same `1,440` boards, the same four
components. The selection rule is declared before the run - the smallest clearing rung is selected and a run with no
clearing rung selects nothing - so the ladder cannot be chosen after its result.

Every spent object is a gate: the deployed read, the `540`-board refit with its medians, the `w = 1` control, and
EXP-161's own `w = 8` rung with its base on these same boards.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
from power_check import measure  # noqa: E402
from tetris_vision.holdout_v4 import split_groups  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from exp139_surface_distillation import Features  # noqa: E402
from exp156_fit_scale import BOARDS, REPRO_BOARDS, REPRO_SEED, REPRO_STRIDE, fit_head, read_fit_block  # noqa: E402
from exp157_corpus_kind import CORPUS_SEED, GROUPS  # noqa: E402
from exp159_weighted_union import (CONTROL, EXP158_UNION_POOLED, git_state, head_from,  # noqa: E402
                                   totals_for, union_design)
from exp161_client_unit import DECISION_BOARDS, PREFIX_BOARDS, score_boards  # noqa: E402

RUNGS = (16, 32)                # the two weights this card reads; `w = 8` is EXP-161's and is a gate
EXP161_W8 = 0.581148938130557   # EXP-160's `720`-board prefix figure, re-read here as a gate
EXP161 = {"pooled": 0.5787458776319734, "base_pooled": 0.5375370309136429, "board_median": 0.6146230007616146,
          "client_median": {"realmatch_blueprint": 0.6896551724137931,
                            "realmatch_fourtris": 0.6911335578002245,
                            "realmatch_fourwide": 0.39999999999999997}}
EXP160 = {"refit": 0.5363716514072566, "control": 0.5781936764497377}   # EXP-160's `720`-board prefix
MARGIN = 0.030      # the pooled bar, carried from EXP-160/161 unchanged
HOLD = 0.020        # the two same-kind clients' non-inferiority margin
FOURWIDE_MARGIN = 0.020  # `fourwide`'s direction check, below its own resolution
BAR = {
    "frame": "own",
    "replaces": ("EXP-161's single `w = 8` client-unit card; this card reads the two rungs that population has not"
                 " seen and carries every bar unchanged"),
    "record_fit_boards": 540,
    "record_pooled_f1": 0.5400303927057506,
    "record_board_median": 0.616516,
    "record_client_median": {"realmatch_fourtris": 0.708277,
                             "realmatch_fourwide": 0.401248,
                             "realmatch_blueprint": 0.687293},
    "baseline_pooled_f1": 0.4556379977009091,
    "control_pooled_f1": EXP158_UNION_POOLED,
    "margin": MARGIN,
    "hold": HOLD,
    "fourwide_margin": FOURWIDE_MARGIN,
    "deciding_boards": DECISION_BOARDS,
    "gate_boards": BOARDS,
    "rungs": list(RUNGS),
    "control_weight": CONTROL,
    "exp161_reproduction": EXP161,
    "exp160_prefix": EXP161_W8,
    "selection_rule": ("the smallest declared rung that clears all four components is selected; a run with no"
                       " clearing rung selects nothing and its claim is refused, never re-priced"),
    "corpus_cases": GROUPS*3,
    "resolvable": {
        "unit": "board",
        "gate_cases": BOARDS*3,
        "cases": DECISION_BOARDS*3,
        "pooled_sd": 0.198680, "pooled_mde": 0.014678,
        "per_client": {"realmatch_blueprint": {"sd": 0.104154, "mde": 0.013346},
                       "realmatch_fourtris": {"sd": 0.106521, "mde": 0.013649},
                       "realmatch_fourwide": {"sd": 0.308292, "mde": 0.039503}},
        "note": ("EXP-161 measured these per-client paired spreads on this same `1,440`-board population; the two"
                 " same-kind bars sit above their own `0.0133`/`0.0136` resolution and `fourwide`'s `+0.020` stays"
                 " below its `0.039503`, so it is a direction check and never an effect claim"),
        "fourwide_decision_boards": 1950},
    "note": ("every bar is read on the same `1,440`-board population EXP-161 declares, against this run's own"
             " reproduced same-kind refit on those boards; the gates reproduce EXP-161's `w = 8` rung and its base"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--groups", type=int, default=GROUPS)
    parser.add_argument("--seed", type=int, default=CORPUS_SEED)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp162-weight-ladder.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    capture = Features(read.model)
    started = time.perf_counter()

    same = read_fit_block(capture, read, REPRO_SEED, REPRO_STRIDE, REPRO_BOARDS)
    repro_name = f"repro_{REPRO_BOARDS*len(same)}"
    heads = {repro_name: fit_head(same, REPRO_BOARDS)}
    heads[repro_name]["weight_value"] = None
    heads[repro_name]["weight_scale"] = 1.0
    rungs, control, coverage, cell_counts = [], {}, {}, {}
    if not arguments.gate_only:
        groups = list(split_groups("training"))[:arguments.groups]
        from exp157_corpus_kind import read_corpus_block
        corpus, case_names = read_corpus_block(capture, read, groups, arguments.seed)
        for name in case_names:
            coverage[name] = coverage.get(name, 0)+1
        design, target, mask, mean, deviation = union_design(same, corpus)
        del corpus
        cell_counts = {"total": int(design.shape[0]), "same_kind": int(mask.sum()),
                       "corpus": int((~mask).sum())}
        print(f"  design cells {cell_counts['total']} same-kind {cell_counts['same_kind']} "
              f"corpus {cell_counts['corpus']}", flush=True)
        # `w = 8` is EXP-161's rung and is re-read here so its own figures are this card's gate.
        for weight in [CONTROL, 8]+list(RUNGS):
            name = "control_w1" if weight == CONTROL else f"w{weight}"
            heads[name] = head_from(design, target, mask, weight, mean, deviation)
            heads[name]["weight_value"] = weight
            print(f"  fit {name}: weight {weight} cells {heads[name]['cells']} "
                  f"iterations {heads[name]['iterations']} train_f1 {heads[name]['train_f1']:.6f} "
                  f"penalty_scale {heads[name]['weight_scale']:.6f}", flush=True)
            if weight == CONTROL:
                control = {"name": name}
            else:
                rungs.append(name)
        del design, target, mask
    for name, head in heads.items():
        if head.get("weight_value") is None:
            print(f"  fit {name}: boards {head['fit_boards']} cells {head['cells']} "
                  f"iterations {head['iterations']} train_f1 {head['train_f1']:.6f}", flush=True)

    names = [repro_name]+([control["name"]] if control else [])+rungs
    rows_gate, base_gate, pooled_gate = score_boards(heads, BOARDS, read, capture, prefix=BOARDS)
    rows, base_pooled, pooled = score_boards(heads, DECISION_BOARDS, read, capture, prefix=PREFIX_BOARDS)
    capture.close()

    gate = totals_for(rows_gate, base_gate["all"], {name: pooled_gate[name]["all"] for name in names},
                      names, heads)
    claim = totals_for(rows, base_pooled["all"], {name: pooled[name]["all"] for name in names}, names, heads)

    gates = {
        "population_is_the_declared_block": bool(len(rows_gate) == BOARDS*3 and len(rows) == DECISION_BOARDS*3),
        "baseline_reproduced": bool(abs(base_gate["all"]-BAR["baseline_pooled_f1"]) <= 1e-12),
        "record_refit_reproduced": bool(abs(gate[repro_name]["pooled_f1"]-BAR["record_pooled_f1"]) <= 1e-6),
        "record_board_median_reproduced": bool(abs(gate[repro_name]["board_median"]
                                                   - BAR["record_board_median"]) <= 1e-6),
        "record_client_medians_reproduced": bool(all(
            abs(gate[repro_name]["client_median"][client]-value) <= 1e-6
            for client, value in BAR["record_client_median"].items())),
        "exp161_w8_reproduced": bool(
            "w8" in claim
            and abs(claim["w8"]["pooled_f1"]-EXP161["pooled"]) <= 1e-9
            and abs(claim[repro_name]["pooled_f1"]-EXP161["base_pooled"]) <= 1e-9
            and abs(claim["w8"]["board_median"]-EXP161["board_median"]) <= 1e-6
            and all(abs(claim["w8"]["client_median"][client]-value) <= 1e-6
                    for client, value in EXP161["client_median"].items())),
        "exp160_prefix_reproduced": bool(
            "w8" in pooled
            and abs(pooled["w8"]["prefix"]-EXP161_W8) <= 1e-9
            and abs(pooled[repro_name]["prefix"]-EXP160["refit"]) <= 1e-9
            and abs(pooled[control["name"]]["prefix"]-EXP160["control"]) <= 1e-9),
    }
    if control:
        gates["weighted_path_reproduces_exp159_control"] = bool(
            abs(gate[control["name"]]["pooled_f1"]-BAR["control_pooled_f1"]) <= 1e-6)
    gate_failed = not all(gates.values())

    report = {"experiment": "EXP-162", "git": git_state(),
              "question": ("does any declared global weight (`w = 16` or `w = 32`) hold all three held-out clients"
                           " at once on the `1,440`-board population, at bars the population can decide?"),
              "bar": BAR, "gates": gates, "gate_only": bool(arguments.gate_only),
              "gate_population": {"boards_per_client": BOARDS, "boards": len(rows_gate), "totals": gate},
              "population": {"boards_per_client": DECISION_BOARDS, "boards": len(rows),
                             "prefix_boards_per_client": PREFIX_BOARDS, "totals": claim},
              "boards": rows, "seconds": round(time.perf_counter()-started, 3)}

    if arguments.gate_only:
        report.update({"verdict": "void" if gate_failed else "gate-passed", "claims": {}, "determination": None})
    else:
        base = claim[repro_name]
        readings, clearing = {}, []
        for name in rungs:
            rung = claim[name]
            checks = {"pooled": rung["pooled_f1"], "base_pooled": base["pooled_f1"],
                      "pooled_min": base["pooled_f1"]+MARGIN,
                      "pooled_clears": bool(rung["pooled_f1"] >= base["pooled_f1"]+MARGIN),
                      "client_holds": {}, "client_holds_clear": True, "fourwide_gain": None,
                      "fourwide_clears": None}
            for client, value in base["client_median"].items():
                direction = client == "realmatch_fourwide"
                floor = value+FOURWIDE_MARGIN if direction else value-HOLD
                holds = bool(rung["client_median"][client] >= floor)
                checks["client_holds"][client] = {"value": rung["client_median"][client], "base": value,
                                                  "floor": floor, "direction": direction, "clears": holds}
                if direction:
                    checks["fourwide_gain"] = rung["client_median"][client]-value
                    checks["fourwide_clears"] = holds
                else:
                    checks["client_holds_clear"] = bool(checks["client_holds_clear"] and holds)
            checks["met"] = bool(checks["pooled_clears"] and checks["client_holds_clear"]
                                 and checks["fourwide_clears"])
            separability, deltas = {}, [row["f1"][name]-row["f1"][repro_name] for row in rows]
            for client in base["client_median"]:
                client_deltas = [row["f1"][name]-row["f1"][repro_name] for row in rows if row["client"] == client]
                client_measure = measure(client_deltas)
                separability[client] = {"mean": client_measure["mean"], "sd": client_measure.get("sd"),
                                        "mde": client_measure["mde"], "cases": len(client_deltas),
                                        "separable": bool(abs(client_measure["mean"]) > client_measure["mde"])}
            separated = [client for client, entry in separability.items() if entry["separable"]]
            opposed_pair = bool(len(separated) >= 2
                            and min(separability[client]["mean"] for client in separated) < 0 <
                            max(separability[client]["mean"] for client in separated))
            readings[name] = {"weight": rung["weight"], "checks": checks, "met": checks["met"],
                              "pooled_f1": rung["pooled_f1"], "board_median": rung["board_median"],
                              "client_median": rung["client_median"], "iterations": rung["iterations"],
                              "train_f1": rung["train_f1"],
                              "resolution": {"observed": measure(deltas), "per_client": separability,
                                             "separated": sorted(separated), "opposed": opposed_pair}}
            if checks["met"]:
                clearing.append(name)
        selected = clearing[0] if clearing else None
        cap = [name for name in names if claim[name]["iterations"] >= 25]
        opposed_everywhere = bool(all(readings[name]["resolution"]["opposed"] for name in rungs))
        if cap:
            determination = {"kind": "fit-budget-artifact", "detail": cap}
        elif selected:
            determination = {"kind": "global-weight-holds",
                             "detail": {"selected": selected, "clearing": clearing,
                                        "resolution": readings[selected]["resolution"]}}
        elif opposed_everywhere:
            determination = {"kind": "trade-wall",
                             "detail": {name: readings[name]["resolution"] for name in rungs}}
        else:
            determination = {"kind": "weight-window-closed",
                             "detail": {name: readings[name]["resolution"] for name in rungs}}
        report.update({
            "verdict": "void" if gate_failed else "weight-ladder-scored",
            "void": bool(gate_failed),
            "ladder": {"rungs": rungs, "control": control["name"] if control else None,
                       "weights": {name: heads[name]["weight_value"] for name in rungs},
                       "selection_rule": BAR["selection_rule"], "selected": selected},
            "rungs": readings,
            "base": {"pooled_f1": base["pooled_f1"], "board_median": base["board_median"],
                     "client_median": base["client_median"]},
            "control": {"pooled_f1": claim[control["name"]]["pooled_f1"],
                        "gate_pooled_f1": gate[control["name"]]["pooled_f1"]},
            "exp161": {"reproduced": bool(gates["exp161_w8_reproduced"]),
                       "w8": {"pooled_f1": claim["w8"]["pooled_f1"], "board_median": claim["w8"]["board_median"],
                              "client_median": claim["w8"]["client_median"]},
                       "declared": EXP161},
            "prefix": {"boards_per_client": PREFIX_BOARDS,
                       "pooled": {name: pooled[name]["prefix"] for name in names},
                       "reproduced": bool(gates["exp160_prefix_reproduced"])},
            "corpus_coverage": {"cases": sum(coverage.values()), "configurations": len(coverage),
                                "cases_per_configuration": coverage},
            "cells": cell_counts,
            "claims": {
                "a_global_weight_holds_all_three": {
                    "claim": ("at least one declared rung clears the pooled `+0.030` bar and holds `fourtris` and"
                              " `blueprint` within `0.020` while `fourwide` clears its `+0.020` direction check"),
                    "verdict": "void" if gate_failed else ("met" if clearing else "refused"),
                    "selected": selected, "clearing": clearing},
                "the_trade_is_opposed_at_every_rung": {
                    "claim": ("at every declared rung at least two clients' paired means are separable and their"
                              " signs opposed"),
                    "verdict": "void" if gate_failed else ("met" if opposed_everywhere else "refused"),
                    "rungs": {name: readings[name]["resolution"]["separated"] for name in rungs}},
            },
            "determination": determination,
            "deployable": bool(selected is not None and not gate_failed)})
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        try:
            written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        except json.JSONDecodeError:
            written = None
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8", newline="\n")
    summary = {"gates": gates, "verdict": report["verdict"],
               "claims": {name: entry["verdict"] for name, entry in report.get("claims", {}).items()},
               "selected": report.get("ladder", {}).get("selected"),
               "determination": (report.get("determination") or {}).get("kind"),
               "seconds": report["seconds"]}
    for name in report.get("rungs", {}):
        summary[name] = {"pooled": report["rungs"][name]["pooled_f1"], "met": report["rungs"][name]["met"],
                         "reason": [c for c, v in report["rungs"][name]["checks"].items() if v is False]}
    print(json.dumps(summary, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
