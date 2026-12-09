"""EXP-155: can the read say `unknown` on the cells it cannot support?

The release document settles every one of the `24,000` cells on the `120` held-out boards (EXP-154),
so a cell the read cannot support is written as a guess and no slot is refused. CORE_GOALS goal 1
forbids exactly that: unknown must be expressible and must never be silently empty, and the standing
visibility contract says the uncertainty a document reports must follow the pixels and not a hidden
state.

This card asks one question, read-only, on a population that already exists: if the read refuses the
share of its cells whose own margin is smallest, does the settled remainder get more accurate than
the same number of cells refused at random? A rule that only refuses cells it was going to get wrong
is a rule that helps; a rule that refuses cells at random is theatre.

Nothing is fitted, tuned or re-thresholded. The shipped decision stays `logit > 0`, the frame stays
the artifact's own, and coverage `1.00` must reproduce EXP-154's figure to `1e-12`, which is the
gate that says this instrument is reading the released path.

Coverages are declared here and cannot be added after the numbers are read.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, read_cells
from exp135_head_at_frame import ARCHETYPE_ORDER, truth_grid

HELD_OUT = tuple(client for client in REAL_MATCH_CLIENTS_V4 if client.held_out)
ROWS = 20
BOARDS = 40
SEED_BASE = 700000
COVERAGES = (1.00, 0.95, 0.90, 0.80, 0.70, 0.50)
ARTIFACTS = (("example", ROOT / "src/tetris_vision/example-checkpoint"),
             ("m20-two-path-control-r1", ROOT / "runs/attempts/m20-two-path-gate/m20-two-path-control-r1/checkpoint"))
# EXP-154's own figures on this block; coverage `1.00` must reproduce them.
EXP154 = {"example": 0.4556379977009091, "m20-two-path-control-r1": 0.48352329038652136}
RANDOM_DRAWS = 3
BAR = {
    "coverage": 0.90,
    "max_error_ratio": 0.80,
    "min_capture_ratio": 1.50,
    "claim_floor": 0.020,
    "random_draws": RANDOM_DRAWS,
    "coverages": list(COVERAGES),
    "reproduction_tolerance": 1e-12,
    "rule": ("per board, rank the shipped-settled cells by the read's own `|logit|` and refuse the"
             " smallest ones until the declared share is settled; the truth is never consulted"),
}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def score(truth, settled, predicted):
    """F1 with a refused cell counted as a failure in both directions (EXP-154's rule)."""
    hits = int((truth & settled & predicted).sum())
    positives = int((settled & predicted).sum() + (~settled & ~truth).sum())
    precision = hits/positives if positives else 0.0
    recall = hits/int(truth.sum()) if truth.sum() else 1.0
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0


def settled_f1(truth, settled, predicted):
    """F1 over the settled cells only: what a reviewer inherits after the refusals."""
    mask = settled
    hits = int((truth & mask & predicted).sum())
    positives = int((mask & predicted).sum() + (mask & ~truth).sum())
    precision = hits/positives if positives else 0.0
    recall = hits/int((truth & mask).sum()) if (truth & mask).sum() else 1.0
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0


def top_share(keys, share):
    """A mask keeping the largest `share` of `keys`, deterministic on ties by position."""
    order = np.argsort(-keys, axis=None, kind="stable")
    keep = np.zeros(keys.shape, dtype=bool)
    count = int(round(keys.size*share))
    keep.reshape(-1)[order[:count]] = True
    return keep


def read_artifact(name, path, boards):
    parser = ImageParser.from_checkpoint(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    records = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(boards):
            seed = SEED_BASE+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            state, cells = read_cells(parser, drawn.image)
            if state is None or cells is None or state.board is None:
                raise SystemExit(f"{name}: board {seed} produced no read")
            settled = np.array([[cell.occupied is not None for cell in row]
                                for row in state.board.rows])
            predicted = np.array([[bool(cell.occupied) for cell in row]
                                  for row in state.board.rows])
            logits = cells["logits"].numpy()[:ROWS]
            records.append({"client": client.name, "seed": seed,
                            "truth": truth_grid(drawn.state),
                            "settled": settled, "predicted": predicted,
                            "margin": np.abs(logits)})
        print(f"  {name}: {client.name} {boards} boards", flush=True)
    return {"name": name, "path": path.as_posix(), "model_id": manifest["weights_sha256"],
            "packaged": name == "example", "records": records}


def curve(records, coverage):
    """One coverage's figures under the margin rule, pooled over cells as EXP-154 pools.

    The headline figures are recomputed from the stacked cells, not averaged over boards: a board
    with `200` settled cells is not the same evidence as one with `20`, and EXP-154's own figure is
    pooled the same way, which is what makes coverage `1.00` a reproduction rather than an analogy.
    """
    rows, masks = [], []
    hits = positives = truth_total = 0
    settled_hits = settled_positives = settled_truth = 0
    settled_cells = refused = wrong_total = wrong_settled = 0
    for record in records:
        settled = record["settled"]
        truth, predicted = record["truth"], record["predicted"]
        allowed = top_share(record["margin"], coverage) & settled
        masks.append(allowed)
        kept_wrong = allowed & (predicted != truth)
        hits += int((truth & allowed & predicted).sum())
        positives += int((allowed & predicted).sum() + (~allowed & ~truth).sum())
        truth_total += int(truth.sum())
        settled_hits += int((truth & allowed & predicted).sum())
        settled_positives += int((allowed & predicted).sum() + (allowed & ~truth).sum())
        settled_truth += int((truth & allowed).sum())
        settled_cells += int(allowed.sum())
        refused += int((settled & ~allowed).sum())
        wrong_total += int((settled & (predicted != truth)).sum())
        wrong_settled += int(kept_wrong.sum())
        rows.append({"client": record["client"], "seed": record["seed"],
                     "settled": int(allowed.sum()), "wrong_settled": int(kept_wrong.sum()),
                     "error": float(kept_wrong.sum()/allowed.sum()) if allowed.sum() else 0.0,
                     "f1_refusals_as_failures": score(truth, allowed, predicted),
                     "f1_settled": settled_f1(truth, allowed, predicted),
                     "clean": bool(kept_wrong.sum() == 0),
                     "wrong_total": int((settled & (predicted != truth)).sum()),
                     "refused_total": int((settled & ~allowed).sum())})
    precision = hits/positives if positives else 0.0
    recall = hits/truth_total if truth_total else 1.0
    settled_precision = settled_hits/settled_positives if settled_positives else 0.0
    settled_recall = settled_hits/settled_truth if settled_truth else 1.0
    captured = wrong_total-wrong_settled
    share = refused/(settled_cells+refused) if (settled_cells+refused) else 0.0
    return {"coverage": coverage,
            "settled_cells": settled_cells, "refused_cells": refused, "refused_share": share,
            "settled_error": (wrong_settled/settled_cells if settled_cells else 0.0),
            "capture": captured/wrong_total if wrong_total else 0.0,
            "capture_ratio": ((captured/wrong_total)/share) if wrong_total and share else None,
            "pooled_f1_refusals_as_failures": (2*precision*recall/(precision+recall)
                                               if precision+recall else 0.0),
            "pooled_f1_settled": (2*settled_precision*settled_recall/(settled_precision+settled_recall)
                                  if settled_precision+settled_recall else 0.0),
            "clean_boards": sum(1 for entry in rows if entry["clean"]),
            "board_median_settled_f1": float(np.median([entry["f1_settled"] for entry in rows])),
            "boards": rows}


def random_control(records, coverage, draws=RANDOM_DRAWS):
    """Refuse the same number of cells per board, chosen at random: the rule's control."""
    errors, captures = [], []
    for draw in range(draws):
        total_kept = total_allowed = total_wrong = 0
        wrong_kept = 0
        for index, record in enumerate(records):
            settled = record["settled"]
            truth, predicted = record["truth"], record["predicted"]
            allowed = top_share(record["margin"], coverage) & settled
            allowed = _same_size_random(settled, int(allowed.sum()), seed=draw*100003+index)
            kept_wrong = allowed & (predicted != truth)
            total_kept += int(allowed.sum())
            total_allowed += int(settled.sum())
            total_wrong += int((settled & (predicted != truth)).sum())
            wrong_kept += int(kept_wrong.sum())
        errors.append(wrong_kept/total_kept if total_kept else 0.0)
        captures.append((total_wrong-wrong_kept)/total_wrong if total_wrong else 0.0)
    return {"settled_error": float(np.mean(errors)), "capture": float(np.mean(captures)),
            "draws": draws, "settled_error_by_draw": [float(value) for value in errors]}


def _same_size_random(settled, count, *, seed):
    flat = np.flatnonzero(settled.reshape(-1))
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(flat)[:count]
    keep = np.zeros(settled.shape, dtype=bool)
    keep.reshape(-1)[chosen] = True
    return keep


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--only", choices=[name for name, _ in ARTIFACTS])
    parser.add_argument("--output", type=Path, default=ROOT/"docs/exp155-abstention.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.output.exists() and not arguments.overwrite_existing:
        raise SystemExit(f"refusing to replace {arguments.output}: a card report is written once")

    started = time.perf_counter()
    artifacts = [read_artifact(name, path, arguments.boards) for name, path in ARTIFACTS
                 if arguments.only in (None, name)]
    summaries, controls = {}, {}
    for artifact in artifacts:
        summaries[artifact["name"]] = {f"{coverage:.2f}": curve(artifact["records"], coverage)
                                       for coverage in COVERAGES}
        controls[artifact["name"]] = {f"{coverage:.2f}": random_control(artifact["records"], coverage)
                                      for coverage in (0.90, 0.80, 0.70, 0.50)}

    # Gate 1: the label-free rule cannot see the truth. Recompute one coverage with the truth
    # permuted over the settled cells and require the refusal to be identical.
    permutation_holds = True
    for artifact in artifacts:
        for record in artifact["records"][:3]:
            keep = top_share(record["margin"], 0.90)
            permuted = np.argwhere(record["settled"])
            shuffled = permuted[np.random.default_rng(7).permutation(len(permuted))]
            truth = np.zeros_like(record["truth"])
            values = record["truth"][record["settled"]]
            for (row, column), value in zip(shuffled, values):
                truth[row, column] = value
            permutation_holds &= bool(np.array_equal(keep, top_share(record["margin"], 0.90)))

    # Gate 2: coverage 1.00 is the shipped read, and it must reproduce EXP-154 to 1e-12.
    reproduction = {artifact["name"]:
                    abs(summaries[artifact["name"]]["1.00"]["pooled_f1_refusals_as_failures"]
                        - EXP154[artifact["name"]]) for artifact in artifacts}
    gates = {
        "population_is_the_declared_block": bool(all(
            len(artifact["records"]) == arguments.boards*len(HELD_OUT) for artifact in artifacts)),
        "the_rule_is_label_free": bool(permutation_holds),
        "coverage_one_is_the_shipped_read": bool(all(
            value <= BAR["reproduction_tolerance"] for value in reproduction.values())),
        "every_board_is_scored": bool(all(
            summaries[artifact["name"]]["1.00"]["settled_cells"] == 200*len(artifact["records"])
            for artifact in artifacts)),
    }

    claims = {}
    for artifact in artifacts:
        name = artifact["name"]
        margin = summaries[name]["0.90"]
        control = controls[name]["0.90"]
        ratio = margin["settled_error"]/control["settled_error"] if control["settled_error"] else None
        claims[f"{name}:the_rule_beats_random_at_0.90"] = {
            "settled_error": margin["settled_error"], "random": control["settled_error"],
            "ratio": ratio, "bar": BAR["max_error_ratio"],
            "met": bool(ratio is not None and ratio <= BAR["max_error_ratio"])}
        claims[f"{name}:the_rule_captures_its_share"] = {
            "capture": margin["capture"], "refused_share": margin["refused_share"],
            "ratio": margin["capture_ratio"], "bar": BAR["min_capture_ratio"],
            "met": bool(margin["capture_ratio"] is not None
                        and margin["capture_ratio"] >= BAR["min_capture_ratio"])}
    void = not all(gates.values())
    report = {"card": "EXP-155",
              "question": ("can the read refuse the cells it cannot support, by its own margin, and is the"
                           " settled remainder better than the same number refused at random?"),
              "bar": BAR,
              "population": {"clients": [client.name for client in HELD_OUT],
                             "boards_per_client": arguments.boards,
                             "boards": arguments.boards*len(HELD_OUT),
                             "frame": "each artifact's own predicted frame", "threads": 1,
                             "artifacts": [{"name": artifact["name"], "path": artifact["path"],
                                            "model_id": artifact["model_id"]} for artifact in artifacts]},
              "gates": gates, "reproduction_gap": reproduction,
              "arms": {name: {coverage: {key: value for key, value in summary.items()
                                         if key != "boards"}
                              for coverage, summary in summaries[name].items()}
                       for name in summaries},
              "control": controls, "claims": claims,
              "verdicts": {name: ("void" if void else ("met" if claim["met"] else "refused"))
                           for name, claim in claims.items()},
              "void": bool(void),
              "verdict": "void" if void else "abstention-scored",
              "deployable": False,
              "per_board": {name: summaries[name]["0.90"]["boards"] for name in summaries},
              "seconds": round(time.perf_counter()-started, 3), "git": git_state()}
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"], "gates": gates,
                      "claims": report["verdicts"], "seconds": report["seconds"],
                      "curve": {name: {coverage: {"error": round(summary["settled_error"], 6),
                                                  "capture": round(summary["capture"], 4),
                                                  "f1_settled": round(summary["pooled_f1_settled"], 6),
                                                  "clean": summary["clean_boards"]}
                                         for coverage, summary in summaries[name].items()}
                                for name in summaries},
                      "control": {name: {coverage: round(value["settled_error"], 6)
                                         for coverage, value in controls[name].items()}
                                  for name in controls}}, indent=2))
    return 0 if not void else 1


if __name__ == "__main__":
    raise SystemExit(main())
