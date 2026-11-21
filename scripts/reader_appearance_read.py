"""EXP-028: the paired non-ink appearance read on the frozen EXP-026 checkpoint.

EXP-027 moved only a board's eight piece/garbage inks and left the held-out read flat
(`0.656766` -> `0.655602`), so ink is not the inference-time lever.  The remaining appearance
question is whether the rest of a screenshot's look carries usable information: this read lends
each of the same `15` held-out boards a training client's entire *non-ink* appearance while the
board keeps its own inks, continuous capture draw, layout, capture side and cell geometry -

- **own**: the drawing client's own appearance (the EXP-026 render);
- **training_appearance**: the palette name, piece style, ghost style, grid style, frame style,
  panel style, background style, font and capture effects of `access_hc_v4`, a training client;
- **unseen_appearance**: the same nine fields of `stream_dark_v4`, an audit-only client never
  trained or read, which prices the "any appearance change moves the read" contrast reading.

The deciding quantity is `training_appearance.f1_at_zero - own.f1_at_zero`: a jump at or above the
declared `0.02` F1 floor means non-ink appearance carries usable information at this checkpoint,
and a smaller move refutes it.  The own arm must reproduce the committed EXP-026 held-out F1
exactly, which is the instrument's identity check.

The profile mode renders and scores one triple, reporting the triple's geometry/appearance/ink
facts and a per-board cost, and nothing here trains or tunes anything.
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

TRIAL = "EXP-028"
DECLARED = read.TRIALS[TRIAL]["appearance"]
CONDITIONS = tuple(DECLARED["conditions"])
APPEARANCE_KEYS = ("palette", "piece", "ghost", "grid", "frame", "panel", "background", "font",
                   "effects")
REPORT_KEYS = (
    "trial", "space", "seed", "checkpoint", "identity", "catalogue", "source_read", "appearance",
    "populations", "budgets", "own", "training_appearance", "unseen_appearance", "delta",
    "diagnostic_delta", "gates", "decision", "status", "limitations",
)
POPULATION_KEYS = read.POPULATION_KEYS


# --- declared appearances and paired renders ------------------------------------------------

def appearance(name):
    """One client's declared non-ink appearance, digested; never selected on a score."""
    from tetris_vision.clients_v4 import CLIENTS_BY_NAME_V4B
    client = CLIENTS_BY_NAME_V4B[name]
    block = {"source": client.name, "palette": client.palette, "piece": client.piece,
             "ghost": client.ghost, "grid": client.grid, "frame": client.frame,
             "panel": client.panel, "background": client.background, "font": client.font,
             "effects": list(client.effects)}
    payload = {key: block[key] for key in APPEARANCE_KEYS}
    block["sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return block


def appearances():
    return {"training_appearance": appearance(DECLARED["training_appearance_client"]),
            "unseen_appearance": appearance(DECLARED["diagnostic_appearance_client"])}


def _override(block):
    """The sampler's payload: the nine fields and the client they came from, no digest."""
    return {"source": block["source"], **{key: block[key] for key in APPEARANCE_KEYS}}


def case_for(row, seed, block=None):
    from m2_stream_v4 import sample_case_v4
    override = None if block is None else _override(block)
    return sample_case_v4(row["group_index"], row["view"], row["split"], seed,
                          space=read.SPACE, appearance_override=override)


def build_entries(rows, seed, declared=None):
    declared = declared or appearances()
    entries = []
    for row in rows:
        entries.append({"row": row,
                        "cases": {"own": case_for(row, seed),
                                  "training_appearance": case_for(
                                      row, seed, declared["training_appearance"]),
                                  "unseen_appearance": case_for(
                                      row, seed, declared["unseen_appearance"])}})
    return entries


# --- scoring --------------------------------------------------------------------------------

def score_entries(model, entries):
    """Score every condition of every triple; a board with no known cell is an exclusion."""
    from tetris_vision.losses import targets_for, visible_window
    from tetris_vision.model import otsu_board
    from tetris_vision.preprocess import prepare_image

    boards = {condition: [] for condition in CONDITIONS}
    excluded = {condition: [] for condition in CONDITIONS}
    for entry in entries:
        entry["boards"] = {}
        for condition in CONDITIONS:
            try:
                board = read._board_from_case(model, entry["row"], entry["cases"][condition],
                                              prepare_image, targets_for, visible_window,
                                              otsu_board)
            except ValueError as error:
                excluded[condition].append({"case": entry["row"]["name"],
                                            "client": entry["row"].get("client"),
                                            "reason": str(error)})
                continue
            entry["boards"][condition] = board
            boards[condition].append(board)
    return boards, excluded


def _meta_without_appearance(record):
    """Everything the render reports except the nine substituted fields."""
    meta = dict(record["appearance"])
    for key in APPEARANCE_KEYS:
        meta.pop(key, None)
    return meta


def _appearance_fields(record):
    return {key: list(record["appearance"][key]) if key == "effects"
            else record["appearance"][key] for key in APPEARANCE_KEYS}


def triple_facts(entry, declared):
    """The triple's own facts: one geometry and ink, one substituted appearance, three renders."""
    records = {condition: entry["cases"][condition].record for condition in CONDITIONS}
    geometry = (len({record["state_sha256"] for record in records.values()}) == 1
                and len({json.dumps(record["world"], sort_keys=True)
                         for record in records.values()}) == 1
                and len({json.dumps(record["layout"], sort_keys=True)
                         for record in records.values()}) == 1
                and len({record["capture_side"] for record in records.values()}) == 1
                and len({tuple(record["image_size"]) for record in records.values()}) == 1)
    draws = {json.dumps(record["appearance_draw"], sort_keys=True) for record in records.values()}
    ink_identical = len(draws) == 1
    own_fields = _appearance_fields(records["own"])
    substituted = records["own"]["appearance_override"] is None
    differs = True
    for condition in ("training_appearance", "unseen_appearance"):
        block = declared[condition]
        override = records[condition]["appearance_override"] or {}
        substituted = substituted and override == _override(block)
        substituted = substituted and _appearance_fields(records[condition]) == {
            key: list(block[key]) if key == "effects" else block[key] for key in APPEARANCE_KEYS}
        differs = differs and _appearance_fields(records[condition]) != own_fields
    only_appearance = len({json.dumps(_meta_without_appearance(record), sort_keys=True)
                           for record in records.values()}) == 1
    pixels = [records[condition]["image_pixels_sha256"] for condition in CONDITIONS]
    labels = None
    if "boards" in entry and len(entry["boards"]) == len(CONDITIONS):
        labels = (len({tuple(entry["boards"][condition]["labels"]) for condition in CONDITIONS}) == 1
                  and len({entry["boards"][condition]["known_cells"]
                           for condition in CONDITIONS}) == 1)
    return {"geometry": geometry, "ink_identical": ink_identical,
            "appearance_substituted": substituted, "appearance_differs": differs,
            "only_appearance": only_appearance,
            "pixels_differ": len(set(pixels)) == len(CONDITIONS), "labels": labels}


def source_baseline():
    """The committed EXP-026 read this instrument must reproduce, resolved from its artifact."""
    path = Path(DECLARED["source_read"])
    if not path.is_file():
        raise ValueError("the declared EXP-026 read artifact is missing")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("trial") != "EXP-026":
        raise ValueError("the source read is not EXP-026")
    return {"path": str(path), "heldout_f1": report["heldout"]["f1_at_zero"],
            "weights_sha256": report["identity"]["weights_sha256"]}


def instrument_catalogue():
    """The read instrument's own source identity, at the sources that are actually running."""
    import source_snapshot
    root = ROOT
    source = root/"src/tetris_vision"
    paths = {("tetris_vision/"+path.relative_to(source).as_posix()): path
             for path in source.rglob("*.py") if "__pycache__" not in path.parts}
    for name in source_snapshot.SCRIPTS:
        paths["scripts/"+name] = root/"scripts"/name
    for name in ("pyproject.toml", "uv.lock"):
        paths[name] = root/name
    return source_snapshot.catalogue_digest({key: source_snapshot.sha(path)
                                             for key, path in paths.items()})


def appearance_identity(entries, identity_block, source, own):
    """The paired design's own gate: one geometry and ink, one exact appearance substitution."""
    declared = appearances()
    facts = [triple_facts(entry, declared) for entry in entries]
    distinct = all(len({entry["cases"][condition].record["image_pixels_sha256"]
                        for entry in entries}) == len(entries) for condition in CONDITIONS)
    checks = {
        "triples": (len(entries) == read.HELDOUT_PER_CLIENT
                    * len(read.read_population_rule(TRIAL)["admitted"]) and bool(entries)),
        "geometry": all(fact["geometry"] for fact in facts),
        "labels": all(fact["labels"] is True for fact in facts),
        "ink_identical": all(fact["ink_identical"] for fact in facts),
        "appearance_substituted": all(fact["appearance_substituted"] for fact in facts),
        "appearance_differs": all(fact["appearance_differs"] for fact in facts),
        "only_appearance": all(fact["only_appearance"] for fact in facts),
        "pixels_differ": all(fact["pixels_differ"] for fact in facts),
        "distinct_boards": distinct,
        "checkpoint": (identity_block.get("weights_sha256")
                       == DECLARED["source_weights_sha256"]
                       and source.get("weights_sha256") == DECLARED["source_weights_sha256"]),
        "baseline": own.get("f1_at_zero") is not None
                    and own.get("f1_at_zero") == source.get("heldout_f1"),
    }
    return {"passed": all(checks.values()), "checks": checks,
            "detail": (f"{len(entries)} triples; own {own.get('f1_at_zero')} against the committed "
                       f"EXP-026 read {source.get('heldout_f1')}; "
                       f"{len({entry['cases']['training_appearance'].record['image_pixels_sha256'] for entry in entries})} "
                       f"distinct appearance renders")}


def population_gate(rows, population, trained):
    """The declared read population: the admitted held-out clients only, never a superset."""
    expected = set(population["admitted"])
    clients = {row["client"] for row in rows}
    checks = {
        "count": len(rows) == read.HELDOUT_PER_CLIENT * len(expected),
        "held_out": all(row["held_out"] for row in rows),
        "clients": clients == expected,
        "disjoint": not (clients & trained),
    }
    return {"passed": all(checks.values()), "checks": checks,
            "detail": (f"{len(rows)} boards over {sorted(clients)}; the declared admitted "
                       f"population is {sorted(expected)}")}


def decide_appearance(own, training, unseen, gates):
    """The pre-declared 0.02 rule, stated in both directions; never a fitted threshold."""
    failed = [name for name, gate in gates.items() if not gate["passed"]]
    if failed:
        return {"verdict": "refused", "reasons": failed, "delta": None,
                "diagnostic_delta": None,
                "rule": "a correctness or identity gate failed, so no metric is claimable"}
    values = (own.get("f1_at_zero"), training.get("f1_at_zero"), unseen.get("f1_at_zero"))
    if any(value is None for value in values):
        return {"verdict": "refused", "reasons": ["no_scored_cells"], "delta": None,
                "diagnostic_delta": None,
                "rule": "a condition scored no cell, so no paired delta is claimable"}
    floor = DECLARED["jump_floor"]
    delta = round(training["f1_at_zero"] - own["f1_at_zero"], 6)
    diagnostic = round(unseen["f1_at_zero"] - own["f1_at_zero"], 6)
    diagnostic_rule = (
        "the unseen appearance moves the read by the same order as the training appearance, so "
        "any move is generic appearance contrast, not learned familiarity"
        if diagnostic >= floor else
        "the unseen appearance does not move the read, so a move would be specific to the "
        "trained appearance")
    scope = "the nine non-ink appearance fields, with the board's own inks held fixed"
    if delta >= floor:
        return {"verdict": "nonink-appearance-information", "scope": scope, "reasons": [],
                "delta": delta, "diagnostic_delta": diagnostic,
                "rule": (f"own {own['f1_at_zero']} -> training appearance "
                         f"{training['f1_at_zero']} is {delta:+}, at or above the {floor} F1 "
                         f"floor: non-ink appearance carries usable information at this "
                         f"checkpoint"),
                "diagnostic_rule": diagnostic_rule}
    return {"verdict": "nonink-appearance-refuted", "scope": scope,
            "reasons": ["jump_below_floor"], "delta": delta,
            "diagnostic_delta": diagnostic,
            "rule": (f"own {own['f1_at_zero']} -> training appearance "
                     f"{training['f1_at_zero']} is {delta:+}, below the {floor} F1 floor: the "
                     f"non-ink appearance-information reading is refuted at this checkpoint"),
            "diagnostic_rule": diagnostic_rule}


# --- contract and report --------------------------------------------------------------------

def plan(seed=20261026):
    """The resolved contract, without a render, a model or torch."""
    rows = read.heldout_population(trial=TRIAL)
    declared = appearances()
    return {
        "trial": TRIAL, "space": read.SPACE, "seed": seed, "cell_bar": read.CELL_BAR,
        "verdict_rule": read.TRIALS[TRIAL]["verdict_rule"], "jump_floor": DECLARED["jump_floor"],
        "conditions": list(CONDITIONS), "triples": len(rows),
        "heldout_clients": sorted({row["client"] for row in rows}),
        "populations": {"heldout": len(rows), "heldout_cases": [dict(row) for row in rows],
                        "read_population_rule": read.read_population_rule(TRIAL)},
        "appearances": declared,
        "source": {"run": DECLARED["source_run"],
                   "weights_sha256": DECLARED["source_weights_sha256"],
                   "read": DECLARED["source_read"]},
        "budgets": read.TRIALS[TRIAL]["budgets"],
        "report_keys": list(REPORT_KEYS), "population_keys": list(POPULATION_KEYS),
        "corpus_summary": str(read.CORPUS_SUMMARY.relative_to(ROOT)),
    }


def profile(run, seed=None):
    """Render and score one triple, report its identity facts and the measured per-board cost."""
    from tetris_vision.checkpoint import load_checkpoint

    identity_block = read.identity(run)
    if identity_block["weights_sha256"] != DECLARED["source_weights_sha256"]:
        raise ValueError("the appearance read must score the declared EXP-026 checkpoint")
    summary = read._summary(run)
    seed = summary.get("arguments", {}).get("seed") if seed is None else seed
    if not isinstance(seed, int):
        raise ValueError("the source run's seed is required")
    declared = appearances()
    rows = list(read.heldout_population(trial=TRIAL))[:1]
    started = time.monotonic()
    entries = build_entries(rows, seed, declared)
    rendered = time.monotonic()
    model, _ = load_checkpoint(Path(run)/"checkpoint")
    model.eval()
    score_entries(model, entries)
    scored = time.monotonic()
    facts = triple_facts(entries[0], declared)
    return {
        "trial": TRIAL, "status": "profiled", "run": str(run), "seed": seed,
        "identity": identity_block, "catalogue": {"sha256": instrument_catalogue()},
        "triple": {"row": dict(entries[0]["row"]), "facts": facts},
        "appearances": {name: {"source": block["source"], "sha256": block["sha256"]}
                        for name, block in declared.items()},
        "boards": {condition: {"known_cells": entries[0]["boards"][condition]["known_cells"],
                               "pixels_sha256": entries[0]["boards"][condition]["pixels_sha256"]}
                   for condition in CONDITIONS},
        "timing": {"render_seconds": round(rendered-started, 3),
                   "score_seconds": round(scored-rendered, 3),
                   "per_board_seconds": round((scored-rendered)/len(CONDITIONS), 4),
                   "projected_read_seconds": round((scored-rendered)/len(CONDITIONS)
                                                   * read.TRIALS[TRIAL]["budgets"]["read"]["work_items"],
                                                   3)},
        "budgets": read.TRIALS[TRIAL]["budgets"],
    }


def score_appearance(run, seed=None):
    """Score the three declared appearance conditions on the frozen checkpoint and decide."""
    from tetris_vision.checkpoint import load_checkpoint
    from tetris_vision.clients_v4 import TRAIN_CLIENTS_V4B

    identity_block = read.identity(run)
    if identity_block["weights_sha256"] != DECLARED["source_weights_sha256"]:
        raise ValueError("the appearance read must score the declared EXP-026 checkpoint")
    summary = read._summary(run)
    seed = summary.get("arguments", {}).get("seed") if seed is None else seed
    if not isinstance(seed, int):
        raise ValueError("the source run's seed is required")
    declared = appearances()
    source = source_baseline()
    rows = list(read.heldout_population(trial=TRIAL))
    entries = build_entries(rows, seed, declared)
    model, _ = load_checkpoint(Path(run)/"checkpoint")
    model.eval()
    boards, excluded = score_entries(model, entries)

    own = read.population_report("own_appearance", boards["own"], excluded["own"])
    training = read.population_report("training_appearance", boards["training_appearance"],
                                      excluded["training_appearance"])
    unseen = read.population_report("unseen_appearance", boards["unseen_appearance"],
                                    excluded["unseen_appearance"])
    for report, block in ((own, boards["own"]), (training, boards["training_appearance"]),
                          (unseen, boards["unseen_appearance"])):
        report["coverage_curve"] = read.coverage_curve(block)

    corpus = json.loads(read.CORPUS_SUMMARY.read_text(encoding="utf-8")) \
        if read.CORPUS_SUMMARY.is_file() else {}
    trained = {client.name for client in TRAIN_CLIENTS_V4B}
    population = read.read_population_rule(TRIAL)
    gates = {
        "corpus_valid": {"passed": corpus.get("verdict") == "corpus-valid"
                         and bool(corpus.get("population", {}).get("admitted")),
                         "detail": f"{read.CORPUS_SUMMARY.name}: {corpus.get('verdict')}"},
        "run_complete": {"passed": summary.get("status") == "complete"
                         and summary.get("steps") == read.TRIALS[TRIAL]["steps"]
                         and identity_block.get("weights_sha256")
                         == DECLARED["source_weights_sha256"],
                         "detail": (f"source status {summary.get('status')} at "
                                    f"{summary.get('steps')} steps; checkpoint "
                                    f"{str(identity_block.get('weights_sha256'))[:8]}")},
        "label_integrity": {"passed": (not any(excluded.values())
                                       and all(board["known_cells"] for condition in CONDITIONS
                                               for board in boards[condition])),
                            "detail": (f"{sum(len(value) for value in excluded.values())} boards "
                                       f"excluded across three conditions")},
        "population_identity": population_gate(rows, population, trained),
        "exclusion_budget": {"passed": all(len(excluded[condition]) <= 0.1*len(rows)
                                           for condition in CONDITIONS),
                             "detail": "at most 10% of the triples may be excluded"},
        "appearance_identity": appearance_identity(entries, identity_block, source, own),
    }
    decision = decide_appearance(own, training, unseen, gates)
    return {
        "trial": TRIAL, "space": read.SPACE, "seed": seed,
        "checkpoint": str(Path(run)/"checkpoint"), "identity": identity_block,
        "catalogue": {"sha256": instrument_catalogue()},
        "source_read": source,
        "appearance": {"training_appearance": declared["training_appearance"],
                       "unseen_appearance": declared["unseen_appearance"],
                       "conditions": list(CONDITIONS), "jump_floor": DECLARED["jump_floor"]},
        "populations": {"heldout": len(rows), "triples": len(rows),
                        "heldout_cases": [dict(row) for row in rows],
                        "read_population_rule": population, "scored": True},
        "budgets": read.TRIALS[TRIAL]["budgets"],
        "own": own, "training_appearance": training, "unseen_appearance": unseen,
        "delta": decision["delta"], "diagnostic_delta": decision["diagnostic_delta"],
        "gates": gates, "decision": decision, "status": "scored",
        "limitations": [
            "Synthetic generators only: a paired delta is label integrity and appearance response "
            "between generated clients, not real-screenshot accuracy.",
            "The intervention substitutes nine declared non-ink appearance fields; the board keeps "
            "its own eight inks, continuous draw, layout, capture side and cell geometry, so a "
            "delta is the effect of structural appearance alone.",
            "One fixed training appearance and one fixed unseen appearance, so this is a "
            "client-level effect, not an average over the training pool.",
            f"The declaring population is the same {len(rows)} held-out boards as EXP-026 and "
            "the repository's claim floor is 0.020 F1.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="the frozen source run directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--plan", action="store_true",
                        help="resolve the declared contract without a model, a render or torch")
    parser.add_argument("--profile", action="store_true",
                        help="render and score one triple, then report the measured cost")
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(plan(args.seed or 20261026), indent=2, sort_keys=True))
        return 0
    if args.run is None or args.output is None:
        parser.error("an appearance read needs --run and --output")
    from probe_model import require_bounded_job
    require_bounded_job()
    report = profile(args.run, args.seed) if args.profile else score_appearance(args.run, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    if args.profile:
        print(json.dumps({"trial": TRIAL, "status": report["status"],
                          "facts": report["triple"]["facts"],
                          "per_board_seconds": report["timing"]["per_board_seconds"]}))
        return 0
    print(json.dumps({"trial": TRIAL, "verdict": report["decision"]["verdict"],
                      "own_f1": report["own"]["f1_at_zero"],
                      "training_appearance_f1": report["training_appearance"]["f1_at_zero"],
                      "delta": report["delta"]}, allow_nan=False))
    return 0 if report["decision"]["verdict"] in (
        "nonink-appearance-information", "nonink-appearance-refuted") else 2


if __name__ == "__main__":
    raise SystemExit(main())
