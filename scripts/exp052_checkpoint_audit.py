#!/usr/bin/env python
"""EXP-052 (plan step 0b, re-issue): audit every committed checkpoint against the measured requirement.

Replaces EXP-050 (V-285) - the read was sound and the consistency gate was not: it summed the true
positives into the error count, so it could never pass. One expression changes; the population, the
decoders, the pricing, the decision rule and every other gate are EXP-050's, unedited. Because the read
is deterministic, reproducing EXP-050's measurements is the check this re-issue is for.

EXP-049 priced the release gate in the reader's own currency: `95%` exact boards needs
`0.000244949` per-cell error with no structure and `0.000870657` with the corpus's own support
invariant. Nothing in the programme had ever been scored in that currency - the standing reads are
F1 at `0.0` and exact boards against the head bars, and F1 is blind to the fact that the release gate
lives where one wrong cell kills a board. This instrument closes that gap: every committed reader
identity is read once, blind, at its own learned lattice and at the deterministic stage's, and priced
against `0.000870657`.

Two questions, one read:

1. **Where does the standing reader stand in the gate's currency?** Per-cell error, exact boards, and
   the ratio of the first to the requirement - for every checkpoint, so the incumbent is named on
   evidence rather than on the last experiment that happened to touch it.
2. **What is that reader's error *structure*, and can the support constraint reach it?** The curve
   EXP-049 draws assumes errors are independent. A real reader's are not, so this instrument applies
   the *priced* decoder - `EXP-047`'s `decode_support`, the same code the crossing was measured with -
   to each checkpoint's real logits and reports how many of its errors the constraint repairs, how
   many survive, how many it invents, and how the errors cluster spatially. That is the input the
   learned-validity-prior card needs: a prior can only beat the floor rule where the floor rule is
   blind, and the size of that blind spot is a measurement, not a claim.

Read-only: no training, no weights written, no label of one board used to set another board's
threshold, no fit, no checkpoint produced. The support decoder is imported from EXP-047 so the
audit's decoder is literally the one the crossing was measured with.

    .venv/Scripts/python.exe scripts/exp050_checkpoint_audit.py --plan
    .venv/Scripts/python.exe scripts/exp050_checkpoint_audit.py --output runs/exp052-audit.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import numpy as np  # noqa: E402

import exp047_exactness_price as price  # noqa: E402
import reader_structured_decode as sdec  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-052"
# The admitted read population is the preceding card trial's rule: three clients of five boards each.
POPULATION_TRIAL = "EXP-046"
ROWS, COLUMNS = 20, 10
CELLS = ROWS*COLUMNS

# The requirement EXP-049 measured: support-constrained, width 1.0. Every price here divides by it.
REQUIREMENT = 0.000870657
REQUIREMENT_INTERVAL = [0.000721040, 0.001087281]

DECLARED = {
    "trial": TRIAL,
    "replaces": "EXP-050",
    "space": read.SPACE,
    "seed": 20261026,
    "boards": 15,
    "requirement": REQUIREMENT,
    "requirement_interval": REQUIREMENT_INTERVAL,
    "requirement_source": ("EXP-049 support-constrained crossing, width 1.0 "
                           "(runs/exp049-price.json, docs/EXP049_EXACTNESS_PRICE.md)"),
    # Every committed reader identity, one per distinct checkpoint sha. The role is descriptive only;
    # the incumbent is named by the standing read in CONTINUATION_STATE and priced the same way.
    "checkpoints": [
        {"name": "incumbent-m2-192-1024", "run": "runs/exp026-fit", "sha_prefix": "a9fcba2c124b",
         "role": "the standing reader: M2, trunk 192, occupancy 1,024 steps, the best granted-lattice read"},
        {"name": "pilot-m3-192-256", "run": "runs/exp042-fit", "sha_prefix": "8988686a9282",
         "role": "the M3 pilot, 256 steps, the capacity-turn observation"},
        {"name": "d240-256", "run": "runs/exp043-d240-fit", "sha_prefix": "e445118388b0",
         "role": "trunk 240 at 256 steps, the capacity lever at a matched budget"},
        {"name": "base-192-1024", "run": "runs/exp044-base-fit", "sha_prefix": "58c47043a373",
         "role": "trunk 192 at 1,024 steps, the width control"},
        {"name": "d240-1024", "run": "runs/exp044-d240-fit", "sha_prefix": "f2c7bbd16546",
         "role": "trunk 240 at 1,024 steps, the measured stage-lattice baseline"},
        {"name": "d240-h64-1024", "run": "runs/exp046-fit-r4", "sha_prefix": "30f42c071ca3",
         "role": "trunk 240 with the 64-unit occupancy head, the refused head"},
    ],
    "incumbent": "incumbent-m2-192-1024",
    # EXP-045's committed read of the 240/1,024 checkpoint at both lattices. A read that cannot
    # reproduce them is not comparable to the programme's own numbers, so it does not decide.
    "reproduction": {"name": "d240-1024", "own_f1": 0.675567, "stage_f1": 0.756720,
                     "tolerance": 0.01,
                     "source": "EXP-045 committed read, cited in CONTINUATION_STATE"},
    "thresholds": {"probability": 0.5, "calibration_floor": 0.005},
    "verdict_bands": {"meets": "per_cell_error <= requirement and support_exact_rate >= 0.95",
                      "constraint_reaches": "support_exact_rate >= 0.95",
                      "short": "otherwise"},
    "grid": {"lattices": ["own", "stage"], "declared_board_reads": 90,
             "expected_reads": 6*15},
}


def plan():
    """Everything the run will claim, before it reads a board."""
    return {"trial": TRIAL, "seed": DECLARED["seed"], "space": DECLARED["space"],
            "boards": DECLARED["boards"], "checkpoints": [c["name"] for c in DECLARED["checkpoints"]],
            "lattices": DECLARED["grid"]["lattices"],
            "requirement": REQUIREMENT, "requirement_interval": REQUIREMENT_INTERVAL,
            "decoder": "EXP-047 decode_support on the checkpoint's real logits",
            "declared_board_reads": DECLARED["grid"]["declared_board_reads"],
            "incumbent": DECLARED["incumbent"],
            "verdict_rule": DECLARED["verdict_bands"],
            "no_checkpoint_produced": True, "no_fit": True}


def flip_kness(probabilities, known):
    """The per-cell error rate a `>= 0.5` threshold produces on known cells (gated consistency)."""
    board = np.asarray(probabilities) >= 0.5
    return board, int(board[known].sum())


def error_structure(board, labels, known):
    """The error's shape: how many, how clustered, and how much of it is one cell wide.

    A prior over reachable boards can only help where errors are *structural*; errors that sit alone
    inside an otherwise correct board are where a decoder earns its keep, and errors in a run of
    cells are where it can get them wrong twice. This block is the audit's answer to "what does the
    incumbent's error look like", so it must always be populated - the gate refuses an empty one.
    """
    flat_board = [bool(value) for value in np.asarray(board, bool).reshape(-1)]
    flat_labels = [bool(value) for value in np.asarray(labels, bool).reshape(-1)]
    flat_known = [bool(value) for value in np.asarray(known, bool).reshape(-1)]
    wrong = [cell for cell in range(CELLS)
             if flat_known[cell] and flat_board[cell] != flat_labels[cell]]
    mask = [cell in set(wrong) for cell in range(CELLS)]
    clusters = price.components(mask)
    # The floor rule cannot see a wrong cell that does not float: the errors it could remove are the
    # occupied cells inside a component that never reaches the floor (row 0 is the floor, bottom-first).
    floating = {cell for comp in price.unsupported_components(flat_board) for cell in comp}
    neighbours = 0
    for cell in wrong:
        row, column = divmod(cell, COLUMNS)
        for d_row, d_column in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            r, c = row+d_row, column+d_column
            if 0 <= r < ROWS and 0 <= c < COLUMNS and mask[r*COLUMNS+c]:
                neighbours += 1
                break
    occupied_errors = [cell for cell in wrong if flat_board[cell]]
    floating_errors = [cell for cell in occupied_errors if cell in floating]
    return {
        "errors": len(wrong),
        "isolated_errors": sum(1 for cluster in clusters if len(cluster) == 1),
        "clusters": len(clusters),
        "largest_cluster": max((len(cluster) for cluster in clusters), default=0),
        "adjacent_errors": neighbours,
        "adjacent_fraction": round(neighbours/max(len(wrong), 1), 6) if wrong else 0.0,
        "errors_on_occupied_cells": len(occupied_errors),
        "wrong_cells": wrong[:16],
        "floating_cell_errors": len(floating_errors),
    }


def support_arm(logits, labels, known):
    """Apply the *priced* decoder to the reader's real logits, and account for every cell it moves."""
    margin = [float(value) for value in np.asarray(logits, np.float64).reshape(-1)]
    free = [bool(value) for value in np.asarray(known, bool).reshape(-1)]
    decoded = price.decode_support(margin, free)
    board = np.asarray(decoded, bool).reshape(ROWS, COLUMNS)
    before = np.asarray(logits) >= 0.0
    errors_before = int(((before != labels) & known).sum())
    errors_after = int(((board != labels) & known).sum())
    repaired = int((((before != labels) & (board == labels)) & known).sum())
    introduced = int((((before == labels) & (board != labels)) & known).sum())
    return {"board": board, "feasible": bool(price.supported(list(decoded))),
            "errors_before": errors_before, "errors_after": errors_after,
            "repaired": repaired, "introduced": introduced,
            "exact": bool(((board == labels) | ~known).all())}


def read_checkpoint(entry, heldout, seed):
    """One read pass over the population for one checkpoint: two lattices, blind, at declared scale."""
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image
    from m2_stream_v4 import sample_case_v4

    identity, model = sdec.base.identity(entry["run"])
    model.eval()
    records, excluded = [], []
    for row in heldout:
        case = sample_case_v4(row["group_index"], row["view"], row["split"], seed, space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        target = targets_for(case.frame.state, prepared)
        try:
            windows, _ = sdec.read_arms(model, case, prepared, target)
        except (ValueError, RuntimeError) as error:
            excluded.append({"case": row["name"], "client": case.record["client"],
                             "reason": str(error)[:200]})
            continue
        labels = target["occupied"].reshape(ROWS, COLUMNS).numpy().astype(bool)
        known = target["known"].reshape(ROWS, COLUMNS).numpy().astype(bool)
        if not known.any():
            excluded.append({"case": row["name"], "client": case.record["client"],
                             "reason": "no known cell at the reader's input scale"})
            continue
        for lattice in DECLARED["grid"]["lattices"]:
            window = np.asarray(windows[lattice], np.float64)
            board = window >= 0.0
            structure = error_structure(board, labels, known)
            arm = support_arm(window, labels, known)
            tp = int((board & labels & known).sum())
            fp = int((board & ~labels & known).sum())
            fn = int((~board & labels & known).sum())
            records.append({
                "case": row["name"], "client": case.record["client"], "lattice": lattice,
                "true_positive": tp, "false_positive": fp, "false_negative": fn,
                "cells_wrong": int(((board != labels) & known).sum()),
                "known_cells": int(known.sum()),
                "exact_board": bool(((board == labels) | ~known).all()),
                "structure": structure,
                "support": {key: arm[key] for key in
                            ("feasible", "errors_before", "errors_after", "repaired",
                             "introduced", "exact")},
            })
    return identity, records, excluded


def summarise(rows):
    cells_wrong = sum(row["cells_wrong"] for row in rows)
    known_cells = sum(row["known_cells"] for row in rows)
    tp = sum(row["true_positive"] for row in rows)
    fp = sum(row["false_positive"] for row in rows)
    fn = sum(row["false_negative"] for row in rows)
    denominator = 2*tp+fp+fn
    support_exact = sum(1 for row in rows if row["support"]["exact"])
    errors_before = sum(row["support"]["errors_before"] for row in rows)
    repaired = sum(row["support"]["repaired"] for row in rows)
    introduced = sum(row["support"]["introduced"] for row in rows)
    errors_after = sum(row["support"]["errors_after"] for row in rows)
    per_cell = round(cells_wrong/known_cells, 9) if known_cells else None
    return {
        "cases": len(rows), "known_cells": known_cells, "cells_wrong": cells_wrong,
        "per_cell_error": per_cell,
        "exact_boards": sum(1 for row in rows if row["exact_board"]),
        "f1_at_zero": 0.0 if not denominator else round(2*tp/denominator, 6),
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
        "support": {"exact_boards": support_exact,
                    "exact_rate": round(support_exact/len(rows), 6),
                    "per_cell_error": round(errors_after/known_cells, 9) if known_cells else None,
                    "errors_before": errors_before, "errors_after": errors_after,
                    "repaired": repaired, "introduced": introduced,
                    "repaired_fraction": round(repaired/max(errors_before, 1), 6)},
        "structure": {
            "errors": sum(row["structure"]["errors"] for row in rows),
            "isolated_errors": sum(row["structure"]["isolated_errors"] for row in rows),
            "clusters": sum(row["structure"]["clusters"] for row in rows),
            "largest_cluster": max((row["structure"]["largest_cluster"] for row in rows), default=0),
            "adjacent_errors": sum(row["structure"]["adjacent_errors"] for row in rows),
            "errors_on_occupied_cells": sum(row["structure"]["errors_on_occupied_cells"]
                                            for row in rows),
            "boards_with_errors": sum(1 for row in rows if row["structure"]["errors"]),
        },
        "by_client": {client: {"cases": sum(1 for row in rows if row["client"] == client),
                               "cells_wrong": sum(row["cells_wrong"] for row in rows
                                                  if row["client"] == client),
                               "exact_boards": sum(1 for row in rows if row["client"] == client
                                                   and row["exact_board"])}
                      for client in sorted({row["client"] for row in rows})},
    }


def price_block(summary, requirement=REQUIREMENT):
    """The incumbent's per-cell error stated as a multiple of the measured requirement."""
    per_cell = summary["per_cell_error"]
    return {
        "per_cell_error": per_cell,
        "requirement": requirement,
        "requirement_interval": REQUIREMENT_INTERVAL,
        "ratio": None if per_cell is None else round(per_cell/requirement, 6),
        "f1_at_zero": summary["f1_at_zero"],
        "exact_boards": summary["exact_boards"],
        "support_exact_rate": summary["support"]["exact_rate"],
        "support_per_cell_error": summary["support"]["per_cell_error"],
        "note": ("F1 at 0.0 and exact boards are reported because every standing read uses them; "
                 "the decision column is `ratio`, which is the only one comparable to the gate"),
    }


def decide(price, summary):
    """The pre-registered rule: the gate's currency decides, the constraint's reach names why not."""
    rate = float(summary["support"]["exact_rate"])
    per_cell = price["per_cell_error"]
    meets = per_cell is not None and per_cell <= REQUIREMENT and rate >= 0.95
    if meets:
        verdict = "incumbent-meets-requirement"
    elif rate >= 0.95:
        verdict = "incumbent-constraint-reaches"
    else:
        verdict = "incumbent-short"
    return {"verdict": verdict, "per_cell_error": per_cell, "ratio": price["ratio"],
            "support_exact_rate": rate, "support_exact_boards": summary["support"]["exact_boards"],
            "surviving_errors": summary["support"]["errors_after"],
            "rule": ("`incumbent-meets-requirement` iff the per-cell error is at or below "
                     f"{REQUIREMENT} and the support decoder reaches a `0.95` exact rate; "
                     "`incumbent-constraint-reaches` iff the decoder alone reaches it; "
                     "`incumbent-short` otherwise")}


def gates(checkpoints, excluded, work):
    """Every gate is a check on this run's own arithmetic, not a promise about the reader."""
    blocks = {}
    blocks["population"] = {
        "passed": bool(work["board_reads"] == DECLARED["grid"]["expected_reads"]
                       and not excluded
                       and all(c["own"]["cases"] == DECLARED["boards"] for c in checkpoints)),
        "detail": (f"{work['board_reads']} board reads (declared "
                   f"{DECLARED['grid']['declared_board_reads']}), {len(excluded)} exclusions, "
                   f"cases {[c['own']['cases'] for c in checkpoints]}")}
    identity_ok = all(c["identity"]["sha_prefix_ok"] for c in checkpoints)
    blocks["identity"] = {
        "passed": bool(identity_ok),
        "detail": "; ".join(f"{c['name']} {c['identity']['weights_sha256'][:12]}"
                            f"{'' if c['identity']['sha_prefix_ok'] else ' MISMATCH'}"
                            for c in checkpoints)}
    reproduction = DECLARED["reproduction"]
    control = next(c for c in checkpoints if c["name"] == reproduction["name"])
    own_gap = abs(control["own"]["f1_at_zero"]-reproduction["own_f1"])
    stage_gap = abs(control["stage"]["f1_at_zero"]-reproduction["stage_f1"])
    blocks["reproduction"] = {
        "passed": bool(own_gap <= reproduction["tolerance"]
                       and stage_gap <= reproduction["tolerance"]),
        "detail": (f"{reproduction['name']} own {control['own']['f1_at_zero']} vs "
                   f"{reproduction['own_f1']} (gap {round(own_gap, 6)}), stage "
                   f"{control['stage']['f1_at_zero']} vs {reproduction['stage_f1']} "
                   f"(gap {round(stage_gap, 6)}), tolerance {reproduction['tolerance']}")}
    consistency = []
    for checkpoint in checkpoints:
        for lattice in DECLARED["grid"]["lattices"]:
            rows = checkpoint["records"][lattice]
            for row in rows:
                ok = (row["false_positive"]+row["false_negative"] == row["cells_wrong"])
                ok = ok and (not row["exact_board"] or row["cells_wrong"] == 0)
                ok = ok and (row["support"]["errors_before"] == row["cells_wrong"])
                if not ok:
                    consistency.append(f"{checkpoint['name']}/{lattice}/{row['case']}")
    blocks["threshold_consistency"] = {
        "passed": not consistency,
        "detail": f"{len(consistency)} inconsistent records" + (f": {consistency[:3]}" if consistency else "")}
    infeasible = []
    for checkpoint in checkpoints:
        for lattice in DECLARED["grid"]["lattices"]:
            infeasible += [f"{checkpoint['name']}/{lattice}/{row['case']}"
                           for row in checkpoint["records"][lattice]
                           if not row["support"]["feasible"]]
    blocks["support_feasible"] = {
        "passed": not infeasible,
        "detail": f"{len(infeasible)} decoded boards violate the support invariant"
                  + (f": {infeasible[:3]}" if infeasible else "")}
    broken = []
    for checkpoint in checkpoints:
        for lattice in DECLARED["grid"]["lattices"]:
            for row in checkpoint["records"][lattice]:
                before, after = row["support"]["errors_before"], row["support"]["errors_after"]
                repaired, introduced = row["support"]["repaired"], row["support"]["introduced"]
                if after != before-repaired+introduced:
                    broken.append(f"{checkpoint['name']}/{lattice}/{row['case']}")
                if row["structure"]["errors"] and not row["structure"]["clusters"]:
                    broken.append(f"{checkpoint['name']}/{lattice}/{row['case']}/empty-structure")
    blocks["structure_reported"] = {
        "passed": not broken,
        "detail": (f"{len(broken)} boards whose error accounting or structure block does not close"
                   + (f": {broken[:3]}" if broken else ""))}
    priced = [c for c in checkpoints if c.get("price")]
    arithmetic = all(c["price"]["ratio"] == round(c["price"]["per_cell_error"]/REQUIREMENT, 6)
                     for c in priced)
    blocks["incumbent_priced"] = {
        "passed": bool(len(priced) == len(checkpoints) and arithmetic
                       and all(c["price"]["requirement"] == REQUIREMENT for c in priced)),
        "detail": (f"{len(priced)} checkpoints priced against {REQUIREMENT}, "
                   f"ratio arithmetic {'consistent' if arithmetic else 'inconsistent'}")}
    return blocks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--output", default="runs/exp052-audit.json")
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    started = time.time()
    heldout = read.heldout_population(trial=POPULATION_TRIAL)
    if len(heldout) != DECLARED["boards"]:
        raise SystemExit(f"held-out population is {len(heldout)}, declared {DECLARED['boards']}")

    checkpoints, excluded, reads = [], [], 0
    for entry in DECLARED["checkpoints"]:
        identity, records, skipped = read_checkpoint(entry, heldout, DECLARED["seed"])
        excluded += skipped
        checkpoints.append({
            "name": entry["name"], "run": entry["run"], "role": entry["role"],
            "identity": {"weights_sha256": identity["weights_sha256"],
                         "architecture": identity["architecture"],
                         "steps": identity["steps"], "status": identity["status"],
                         "sha_prefix_ok": identity["weights_sha256"].startswith(entry["sha_prefix"])},
            "records": {lattice: [row for row in records if row["lattice"] == lattice]
                        for lattice in DECLARED["grid"]["lattices"]},
        })
        reads += len(records)//len(DECLARED["grid"]["lattices"])

    for checkpoint in checkpoints:
        for lattice in DECLARED["grid"]["lattices"]:
            checkpoint[lattice] = summarise(checkpoint["records"][lattice])
        checkpoint["price"] = price_block(checkpoint["own"])
        checkpoint["decision"] = decide(checkpoint["price"], checkpoint["own"])

    blocks = gates(checkpoints, excluded, {"board_reads": reads})
    green = all(block["passed"] for block in blocks.values())
    incumbent = next(c for c in checkpoints if c["name"] == DECLARED["incumbent"])
    answer = (
        f"the incumbent reads {incumbent['own']['per_cell_error']} per-cell error at its own lattice "
        f"({incumbent['price']['ratio']}x the {REQUIREMENT} requirement), {incumbent['own']['exact_boards']}"
        f"/{incumbent['own']['cases']} exact boards, and the priced support decoder on its real logits "
        f"repairs {incumbent['own']['support']['repaired']} of {incumbent['own']['support']['errors_before']}"
        f" errors for {incumbent['own']['support']['exact_boards']} exact boards "
        f"({incumbent['own']['support']['exact_rate']} rate) - verdict {incumbent['decision']['verdict']}")
    body = {
        "trial": TRIAL,
        "step": "0b checkpoint audit",
        "question": ("Where does every committed reader stand in the release gate's currency, what is "
                     "its error structure, and how much of that error can the priced support "
                     "constraint reach?"),
        "answer": answer,
        "requirement": REQUIREMENT,
        "requirement_interval": REQUIREMENT_INTERVAL,
        "verdict": incumbent["decision"]["verdict"],
        "verdict_rule": incumbent["decision"]["rule"],
        "incumbent": {"name": incumbent["name"], "run": incumbent["run"],
                      "price": incumbent["price"], "decision": incumbent["decision"],
                      "structure": incumbent["own"]["structure"],
                      "support": incumbent["own"]["support"]},
        "checkpoints": checkpoints,
        "excluded": excluded,
        "work": {"board_reads": reads, "declared_board_reads": DECLARED["grid"]["declared_board_reads"],
                 "lattices": DECLARED["grid"]["lattices"], "checkpoints": len(checkpoints)},
        "gates": blocks,
        "gate_green": green,
        "elapsed_seconds": round(time.time()-started, 3),
        "plan": plan(),
        "limits": [
            "one read per checkpoint: no seed spread, no checkpoint variants beyond the six committed ones",
            "the support decoder is EXP-047's deterministic descent, not an exhaustive MAP solve, so its "
            "repair count is a lower bound on what the invariant can reach",
            "the held-out population is 15 boards, so an exact rate is quantised in steps of 1/15",
            "no checkpoint is produced and no fit is run; this instrument reads and prices only",
        ],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": args.output, "answer": answer, "gate_green": green,
                      "gates": {name: block["passed"] for name, block in blocks.items()},
                      "elapsed_seconds": body["elapsed_seconds"]}, indent=2))
    return 0 if green else 1


if __name__ == "__main__":
    raise SystemExit(main())
