"""EXP-161: does the client unit resolve at 480 boards per client?

EXP-160 doubled the deciding population to `720` boards, which resolved the pooled arm (`0.014822`) and cleared its
re-priced `+0.030` bar at every rung - but no rung met all four components, and `fourwide`'s own spread resolved only
`0.056953` at `240` boards, so its component could only be a direction check. The compound was refused for a reason
about the population, not about the lever.

This card widens each client's read to `480` boards (`1,440` total), where the same spreads resolve `0.012946`,
`0.013044` and `0.040271`, and reads the two same-kind clients against a non-inferiority bar that sits above their
resolutions. The weight is named, not chosen: `w = 8`, EXP-160's best pooled rung and the only one whose `fourwide`
direction cleared. `w = 1` is the bit-identical control and is a gate.

Nothing else moves. The same `1,490,400` cells, the same declared weight on the same-kind cells, the same fit and the
same decision pass are imported from EXP-159 and EXP-156, so the control rung and the reproduced record read are the
objects those cards banked, and the first `240` boards per client are exactly EXP-160's `720` boards - which this
card's fourth gate re-reads and reproduces.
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
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4  # noqa: E402
from tetris_vision.holdout_v4 import split_groups  # noqa: E402
from tetris_vision.play import simulate  # noqa: E402
from tetris_vision.render_v4 import render_case_v4  # noqa: E402
from tetris_vision.runtime import ImageParser  # noqa: E402
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, truth_grid  # noqa: E402
from exp139_surface_distillation import Features  # noqa: E402
from exp156_fit_scale import (BOARDS, DECISION_SEED, DECISION_STRIDE, REPRO_BOARDS,  # noqa: E402
                              REPRO_SEED, REPRO_STRIDE, fit_head, median, pooled_f1,
                              predict, read_fit_block)
from exp157_corpus_kind import CORPUS_SEED, GROUPS, VIEWS, read_corpus_block  # noqa: E402
from exp159_weighted_union import (CONTROL, EXP158_UNION_POOLED, git_state,  # noqa: E402
                                   head_from, totals_for, union_design)

DECISION_BOARDS = 12*BOARDS     # the card's deciding population, per held-out client (480 -> 1,440 boards)
PREFIX_BOARDS = 6*BOARDS        # EXP-160's population, a prefix of this one and this card's fourth gate
WEIGHT = 8                      # the weight the card names; there is no ladder and no selection to make
HOLD = 0.020                    # the two same-kind clients' non-inferiority margin
MARGIN = 0.030                  # the pooled bar, carried from EXP-160 unchanged
FOURWIDE_MARGIN = 0.020         # `fourwide`'s direction check, below its own resolution
EXP160 = {"pooled": 0.581148938130557, "refit": 0.5363716514072566, "control": 0.5781936764497377}
BAR = {
    "frame": "own",
    "replaces": ("EXP-160's `720`-board compound and its `fourwide` direction component; this card decides the"
                 " client unit at `480` boards per client and carries the pooled bar unchanged"),
    "record_fit_boards": 540,
    "record_pooled_f1": 0.5400303927057506,
    "record_board_median": 0.616516,
    "record_client_median": {"realmatch_fourtris": 0.708277,
                             "realmatch_fourwide": 0.401248,
                             "realmatch_blueprint": 0.687293},
    "baseline_pooled_f1": 0.4556379977009091,
    "margin": MARGIN,
    "hold": HOLD,
    "fourwide_margin": FOURWIDE_MARGIN,
    "deciding_boards": DECISION_BOARDS,
    "prefix_boards": PREFIX_BOARDS,
    "gate_boards": BOARDS,
    "weight": WEIGHT,
    "control_weight": CONTROL,
    "control_pooled_f1": EXP158_UNION_POOLED,
    "exp160_prefix": EXP160,
    "selection_rule": ("one weight is named before the run (`w = 8`); there is no ladder and no selection to make,"
                       " and the claim is refused rather than re-priced"),
    "corpus_cases": GROUPS*len(VIEWS),
    "resolvable": {
        "unit": "board",
        "gate_cases": BOARDS*3, "gate_mde": 0.039942,
        "cases": DECISION_BOARDS*3,
        "prior_boards": PREFIX_BOARDS,
        "pooled_sd": 0.200493, "pooled_mde": 0.014822,
        "per_client": {"realmatch_blueprint": {"sd": 0.101105, "mde_at_240": 0.018309, "mde": 0.012946},
                       "realmatch_fourtris": {"sd": 0.101868, "mde_at_240": 0.018446, "mde": 0.013044},
                       "realmatch_fourwide": {"sd": 0.314531, "mde_at_240": 0.056953, "mde": 0.040271}},
        "note": ("EXP-160 measured the `w = 8` per-client paired spreads on `240` boards (`sd = mde x 5.52258` at"
                 " `n = 240`, `mde = 2.80539 x sd / sqrt(n)`); at `480` boards per client the same-kind clients"
                 " resolve `0.012946` and `0.013044` and `fourwide` resolves `0.040271`, so the two holds are priced"
                 " at `0.020` above their own resolution and `fourwide`'s `+0.020` stays a direction check"),
        "fourwide_decision_boards": 1950},
    "note": ("every bar is read on the card's `1,440`-board population against this run's own reproduced same-kind"
             " refit on the same boards; the gate proves that object is the record's read and that the first `240`"
             " boards per client are EXP-160's `720`"),
}


def score_boards(heads, boards, read, capture, prefix):
    """EXP-156's decision pass, plus the pooling of a declared prefix of the same read.

    The seed, the rendering, the visibility mask and the `logit > 0` rule are the line's own; the only addition is that
    each board's cell pairs are kept until every head has read them, so the first `prefix` boards of every client can be
    pooled on their own without a second read.
    """
    entries, rows = [], []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(boards):
            seed = DECISION_SEED+client_index*DECISION_STRIDE+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            cells, features = capture.read(read, drawn.image, None)
            visible = cells["visible"].numpy()
            base = (cells["logits"].numpy() > 0) & visible
            record = {"client": client.name, "seed": seed, "index": index, "prefix": bool(index < prefix),
                      "f1_base": float(f1(truth, base)), "f1": {}}
            item = {"truth": truth[visible], "base": base[visible], "rungs": {},
                    "prefix": bool(index < prefix)}
            for name, head in heads.items():
                predicted = predict(head, features, visible)
                item["rungs"][name] = predicted[visible]
                record["f1"][name] = float(f1(truth, predicted))
            entries.append(item)
            rows.append(record)
        print(f"  read {client.name} {boards}/{boards}", flush=True)

    ahead = [item for item in entries if item["prefix"]]
    base_pooled = {"all": pooled_entries(entries, "base"), "prefix": pooled_entries(ahead, "base")}
    pooled = {name: {"all": pooled_entries(entries, name), "prefix": pooled_entries(ahead, name)}
              for name in heads}
    return rows, base_pooled, pooled


def pooled_entries(entries, name):
    """Pool one rung's cell pairs over `entries`; `name="base"` pools the shipped read."""
    if name == "base":
        return pooled_f1([(item["truth"], item["base"]) for item in entries])
    return pooled_f1([(item["truth"], item["rungs"][name]) for item in entries])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--groups", type=int, default=GROUPS)
    parser.add_argument("--seed", type=int, default=CORPUS_SEED)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp161-client-unit.json")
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
    ladder, control, coverage, cell_counts = [], {}, {}, {}
    if not arguments.gate_only:
        groups = list(split_groups("training"))[:arguments.groups]
        corpus, case_names = read_corpus_block(capture, read, groups, arguments.seed)
        for name in case_names:
            coverage[name] = coverage.get(name, 0)+1
        design, target, mask, mean, deviation = union_design(same, corpus)
        del corpus
        cell_counts = {"total": int(design.shape[0]), "same_kind": int(mask.sum()),
                       "corpus": int((~mask).sum())}
        print(f"  design cells {cell_counts['total']} same-kind {cell_counts['same_kind']} "
              f"corpus {cell_counts['corpus']}", flush=True)
        for weight in [CONTROL, WEIGHT]:
            name = "control_w1" if weight == CONTROL else f"w{weight}"
            heads[name] = head_from(design, target, mask, weight, mean, deviation)
            heads[name]["weight_value"] = weight
            print(f"  fit {name}: weight {weight} cells {heads[name]['cells']} "
                  f"iterations {heads[name]['iterations']} train_f1 {heads[name]['train_f1']:.6f} "
                  f"penalty_scale {heads[name]['weight_scale']:.6f}", flush=True)
            if weight == CONTROL:
                control = {"name": name}
            else:
                ladder.append(name)
        del design, target, mask
    for name, head in heads.items():
        if head.get("weight_value") is None:
            print(f"  fit {name}: boards {head['fit_boards']} cells {head['cells']} "
                  f"iterations {head['iterations']} train_f1 {head['train_f1']:.6f}", flush=True)

    names = [repro_name]+([control["name"]] if control else [])+ladder
    rows_gate, base_gate, pooled_gate = score_boards(heads, BOARDS, read, capture, prefix=BOARDS)
    ladder_name = f"w{WEIGHT}"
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
        "exp160_prefix_reproduced": bool(
            abs(pooled[ladder_name]["prefix"]-EXP160["pooled"]) <= 1e-9
            and abs(pooled[repro_name]["prefix"]-EXP160["refit"]) <= 1e-9
            and abs(pooled[control["name"]]["prefix"]-EXP160["control"]) <= 1e-9),
    }
    if control:
        gates["weighted_path_reproduces_exp159_control"] = bool(
            abs(gate[control["name"]]["pooled_f1"]-BAR["control_pooled_f1"]) <= 1e-6)
    gate_failed = not all(gates.values())
    report = {"experiment": "EXP-161", "git": git_state(),
              "question": ("does the union at `w = 8` hold `fourtris` and `blueprint` within `0.020` at a bar the"
                           " client population can decide, when each client is read on `480` boards?"),
              "bar": BAR, "gates": gates, "gate_only": bool(arguments.gate_only),
              "gate_population": {"boards_per_client": BOARDS, "boards": len(rows_gate), "totals": gate},
              "population": {"boards_per_client": DECISION_BOARDS, "boards": len(rows),
                             "prefix_boards_per_client": PREFIX_BOARDS, "totals": claim},
              "boards": rows, "seconds": round(time.perf_counter()-started, 3)}

    if arguments.gate_only:
        report.update({"verdict": "void" if gate_failed else "gate-passed",
                       "claims": {}, "determination": None})
    else:
        base = claim[repro_name]
        rung = claim[ladder_name]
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
        checks["met"] = bool(checks["pooled_clears"] and checks["client_holds_clear"])
        chosen = ladder_name
        deltas = [row["f1"][chosen]-row["f1"][repro_name] for row in rows]
        observed = measure(deltas)
        cap = [name for name in names if claim[name]["iterations"] >= 25]
        separability = {}
        for client in base["client_median"]:
            client_deltas = [row["f1"][chosen]-row["f1"][repro_name] for row in rows
                             if row["client"] == client]
            client_measure = measure(client_deltas)
            separability[client] = {"mean": client_measure["mean"], "sd": client_measure.get("sd"),
                                    "mde": client_measure["mde"], "cases": len(client_deltas),
                                    "separable": bool(abs(client_measure["mean"]) > client_measure["mde"])}
        separated = [client for client, entry in separability.items() if entry["separable"]]
        pooled_separates = bool(abs(observed["mean"]) > observed["mde"])
        if cap:
            determination = {"kind": "fit-budget-artifact", "detail": cap}
        elif len(separated) >= 2:
            determination = {"kind": "client-unit-effect", "detail": {"separated": sorted(separated),
                                                                     "pooled": observed}}
        elif pooled_separates:
            determination = {"kind": "pooled-only-effect", "detail": {"separated": sorted(separated),
                                                                     "pooled": observed}}
        else:
            determination = {"kind": "statistical-artifact", "detail": {"separated": sorted(separated),
                                                                       "pooled": observed}}
        report.update({
            "verdict": "void" if gate_failed else "client-unit-scored",
            "void": bool(gate_failed),
            "weight": {"declared": WEIGHT, "control": CONTROL, "rung": ladder_name,
                       "control_name": control["name"] if control else None,
                       "selection_rule": BAR["selection_rule"]},
            "rung": {"weight": rung["weight"], "checks": checks, "met": checks["met"],
                     "pooled_f1": rung["pooled_f1"], "board_median": rung["board_median"],
                     "client_median": rung["client_median"], "iterations": rung["iterations"],
                     "train_f1": rung["train_f1"]},
            "base": {"pooled_f1": base["pooled_f1"], "board_median": base["board_median"],
                     "client_median": base["client_median"]},
            "control": {"pooled_f1": claim[control["name"]]["pooled_f1"],
                        "exp159_pooled_on_gate": EXP158_UNION_POOLED,
                        "gate_pooled_f1": gate[control["name"]]["pooled_f1"]},
            "prefix": {"boards_per_client": PREFIX_BOARDS,
                       "pooled": {name: pooled[name]["prefix"] for name in names},
                       "exp160": EXP160,
                       "reproduced": bool(gates["exp160_prefix_reproduced"])},
            "corpus_coverage": {"cases": sum(coverage.values()), "configurations": len(coverage),
                                "cases_per_configuration": coverage},
            "cells": cell_counts,
            "claims": {
                "client_unit_resolves": {
                    "claim": ("at `w = 8` on `480` boards per client the pooled read clears the same-kind refit by"
                              " `0.030`, and `fourtris` and `blueprint` hold within `0.020`"),
                    "verdict": "void" if gate_failed else ("met" if checks["met"] else "refused"),
                    "checks": checks},
                "client_unit_moves_are_separable": {
                    "claim": ("each client's paired mean move at `480` boards exceeds its own MDE"),
                    "verdict": "void" if gate_failed else ("met" if len(separated) == len(separability)
                                                           else "refused"),
                    "separated": sorted(separated), "clients": len(separability)}},
            "resolution": {"observed": observed, "cases": len(deltas), "chosen": chosen,
                           "chosen_weight": WEIGHT,
                           "pre_registered_mde": BAR["resolvable"]["pooled_mde"],
                           "per_client": separability,
                           "fourwide_decision_boards": BAR["resolvable"]["fourwide_decision_boards"]},
            "determination": determination,
            "deployable": False})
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
               "weight": report.get("weight", {}).get("declared"),
               "determination": report.get("determination", {}).get("kind") if report.get("determination")
               else None, "seconds": report["seconds"]}
    if "rung" in report:
        summary["pooled"] = report["rung"]["pooled_f1"]
        summary["base_pooled"] = report["base"]["pooled_f1"]
    print(json.dumps(summary, indent=1))
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
