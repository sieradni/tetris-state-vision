"""EXP-082: exact constraint-decoded board arm on the committed held-out margins.

Scores the board component three ways on the same prepared pixels, the same checkpoint and the same
labels: the `0.0` crossing (identity, the committed control), the committed EXP-049 `support` descent,
and an exact maximum-weight decode under the corpus support invariant of `docs/FULLPARSE_RULE.md`
scope note 9 - every 4-connected component of occupied cells contains a row-0 cell; holes allowed, no
column prefix, no cell type.

The exact decoder is a broken-profile dynamic program over the `10x20` board: the state is the
canonical partition of the frontier into components with a sign carrying "contains a row-0 cell",
a component may not close before it is grounded, and states are pruned only by an admissible bound
(`score + sum of remaining positive weights >=` the feasible descent score). It is exact, not a
descent: the reported score is the maximum of `sum(margin)` over supported boards.

Validity is proven before any rate is believed: every ground-truth board is supported; margins fixed
at +12/-12 around the truth decode back to the truth on every board; every truth board corrupted by one
flipped cell decodes to a valid board that differs from the corruption.

Queue and hold are the instrument's existing component heads (argmax tokens, whole visible queue, hold
index), unchanged and unscored where the scene carries no observation. No threshold is searched, no
weight is fitted, no checkpoint or label is modified.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
import exp047_exactness_price as price  # noqa: E402
import percell95_read as instrument  # noqa: E402
import reader_lattice_read as base  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = instrument.TRIAL
SEED = instrument.SEED
W, H, CELLS = price.COLUMNS, price.ROWS, price.CELLS
RULE_SCOPE_COMMIT = "0648b3d"
NEG = -1e18


def canonical(labels):
    mapping, out = {}, []
    for value in labels:
        if value == 0:
            out.append(0)
            continue
        key = abs(value)
        if key not in mapping:
            mapping[key] = len(mapping) + 1
        out.append((1 if value > 0 else -1) * mapping[key])
    return tuple(out)


def solve(margin, floor=-1e18):
    """Exact maximum of `sum(margin)` over supported boards, by broken-profile DP.

    `floor` is a feasible solution's score used only to prune with the admissible remaining-positive
    bound; it never removes a state that could beat the returned optimum.
    """
    weights = list(margin)
    suffix = [0.0] * (CELLS + 1)
    for index in range(CELLS - 1, -1, -1):
        suffix[index] = suffix[index + 1] + max(0.0, weights[index])
    states = {tuple([0] * W): 0.0}
    parents = []
    for row in range(H):
        for column in range(W):
            nxt, trace = {}, {}
            cell = row * W + column
            weight = weights[cell]
            for profile, score in states.items():
                left = profile[column - 1] if column > 0 else 0
                up = profile[column]
                empty = list(profile)
                empty[column] = 0
                if up and not any(abs(value) == abs(up) for value in empty) and not up > 0:
                    empty = None
                if empty is not None:
                    key = canonical(empty)
                    if nxt.get(key, NEG) < score:
                        nxt[key] = score
                        trace[key] = (profile, 0)
                filled = list(profile)
                if left and up:
                    a, b = abs(left), abs(up)
                    grounded = (left > 0) or (up > 0)
                    if a != b:
                        for index, value in enumerate(filled):
                            if abs(value) == b:
                                filled[index] = a if grounded else -a
                    for index, value in enumerate(filled):
                        if abs(value) == a:
                            filled[index] = a if grounded else -a
                    filled[column] = a if grounded else -a
                elif left or up:
                    source = left or up
                    a = abs(source)
                    grounded = (source > 0) or (row == 0)
                    for index, value in enumerate(filled):
                        if abs(value) == a:
                            filled[index] = a if grounded else -a
                    filled[column] = a if grounded else -a
                else:
                    grounded = row == 0
                    filled[column] = (100 + column) if grounded else -(100 + column)
                key = canonical(filled)
                if nxt.get(key, NEG) < score + weight:
                    nxt[key] = score + weight
                    trace[key] = (profile, 1)
            if floor > -1e17 and len(nxt) > 64:
                bound = floor - 1e-9
                nxt = {key: value for key, value in nxt.items() if value + suffix[cell + 1] >= bound}
            states = nxt
            parents.append(trace)
    best_key, best = None, NEG
    for profile, score in states.items():
        if all(value == 0 or value > 0 for value in profile) and score > best:
            best_key, best = profile, score
    if best_key is None:
        raise SystemExit("no supported board survived the DP")
    board = [0] * CELLS
    key = best_key
    for step in range(CELLS - 1, -1, -1):
        previous, value = parents[step][key]
        board[step] = value
        key = previous
    return best, board


def decode_exact(margin):
    descent = price.decode_support(margin, [True] * CELLS)
    floor = sum(value for value, on in zip(margin, descent) if on)
    score, board = solve(margin, floor)
    return score, board, descent, floor


def board_counts(prediction, truth, known=None):
    prediction = np.asarray(prediction, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    known = np.ones(CELLS, dtype=bool) if known is None else np.asarray(known, dtype=bool)
    return {"true_positive": int(np.sum(prediction & truth & known)),
            "false_positive": int(np.sum(prediction & ~truth & known)),
            "false_negative": int(np.sum(~prediction & truth & known)),
            "true_negative": int(np.sum(~prediction & ~truth & known)),
            "known_cells": int(known.sum())}


def corrupt_once(truth):
    truth = list(bool(value) for value in truth)
    for cell in range(CELLS):
        if not truth[cell]:
            continue
        broken = list(truth)
        broken[cell] = False
        if not price.supported(broken):
            return cell, broken
    return None, None


def parse_components(output, component_target, checks, capacity):
    tokens = output["final"]["components"]["queue_tokens"]
    target_tokens = component_target["queue_tokens"]
    token_known = component_target["queue_token_known"][0].numpy().astype(bool)
    checks["token_rank"] &= tokens.ndim == 3
    checks["token_width"] &= tokens.shape[1] == target_tokens.shape[1] == capacity + 1
    checks["token_classes"] &= tokens.shape[2] == 8
    predicted_tokens = tokens[0].argmax(-1).numpy()
    committed_tokens = target_tokens[0].numpy()
    hold_out = output["final"]["components"]["hold_piece"]
    hold_known = bool(component_target["hold_piece_known"][0])
    checks["hold_shape"] &= hold_out.shape == (1, 7)
    checks["hold_target"] &= component_target["hold_piece"].shape == (1,)
    predicted_hold = int(hold_out[0].argmax())
    committed_hold = int(component_target["hold_piece"][0])
    queue_scored = int(token_known.sum()) > 0
    queue_exact = bool(queue_scored and np.array_equal(predicted_tokens[token_known],
                                                       committed_tokens[token_known]))
    return {"queue_scored": queue_scored, "queue_known_tokens": int(token_known.sum()),
            "queue_exact": queue_exact, "queue_predicted": predicted_tokens.tolist(),
            "queue_committed": committed_tokens.tolist(), "queue_known": token_known.tolist(),
            "hold_scored": hold_known,
            "hold_exact": bool(hold_known and predicted_hold == committed_hold),
            "hold_predicted": predicted_hold, "hold_committed": committed_hold}


def component_report(boards, prefix):
    rows = []
    for board in boards:
        row = {"board_exact": board[f"{prefix}_exact"], "board_scored": True}
        for key in ("queue_scored", "queue_known_tokens", "queue_exact", "queue_predicted",
                    "queue_committed", "queue_known", "hold_scored", "hold_exact",
                    "hold_predicted", "hold_committed"):
            row[key] = board["queue"][key]
        row["all_three_scored"] = bool(row["queue_scored"] and row["hold_scored"])
        row["all_three_exact"] = bool(row["board_exact"] and row["queue_exact"] and row["hold_exact"])
        rows.append(row)

    def rate(key, scorable):
        scored = [row for row in rows if row[scorable]]
        hits = sum(1 for row in rows if row[scorable] and row[key])
        return {"exact_boards": hits, "scored_boards": len(scored),
                "not_scored": len(rows) - len(scored),
                "rate": round(hits / len(scored), 6) if scored else None,
                "gap_to_0.95_boards": max(0, round(0.95 * len(scored)) - hits) if scored else None}

    return {"board": rate("board_exact", "board_scored"),
            "queue": rate("queue_exact", "queue_scored"),
            "hold": rate("hold_exact", "hold_scored"),
            "all_three": rate("all_three_exact", "all_three_scored")}


def accuracy(boards, prefix):
    correct = sum(board[prefix]["true_positive"] + board[prefix]["true_negative"] for board in boards)
    known = sum(board[prefix]["known_cells"] for board in boards)
    return round(correct / known, 6), known


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--population", choices=("held_out", "certified"), default="held_out")
    parser.add_argument("--run", default=str(ROOT / "runs" / "exp044-d240-fit"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require_bounded_job()

    import torch
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.components import component_tensors
    from tetris_vision.losses import targets_for, visible_window
    from tetris_vision.preprocess import prepare_image
    import tetris_vision.model as model_module

    _, model = base.identity(args.run)
    model.eval()
    capacity = int(model.config.component_capacity)
    if args.population == "held_out":
        rows = read.heldout_population(trial=TRIAL)
        cases = [sample_case_v4(row["group_index"], row["view"], row["split"], SEED, space=read.SPACE)
                 for row in rows]
        population = {"label": "held-out development population (EXP-045 trial)",
                      "boards": len(rows), "clients": sorted({row["client"] for row in rows}),
                      "reproduction_sha256_prefix": "ae42ef2087cdd01f"}
    else:
        import fullparse_certified as certified
        from m2_curriculum import replay_case, sample_for

        summary, recipes = certified.recipes_for(certified.SOURCE_RUN)
        source_capacity = summary["config"].get("component_capacity", 0)
        curriculum = summary.get("curriculum", "stream-v1")
        max_side = summary.get("max_side", 512)
        stored = len(certified.ledger_recipes(certified.SOURCE_RUN))
        rows, cases = [], []
        for index, recipe in enumerate(recipes):
            if index < stored:
                case = replay_case(recipe, split="training", curriculum=curriculum,
                                   component_capacity=source_capacity, max_side=max_side)
                if json.loads(json.dumps(case.record)) != recipe:
                    raise SystemExit("replayed recipe does not close on the stored recipe")
            else:
                case = sample_for(recipe["group_index"], recipe["view"], "training", recipe["base_seed"],
                                  curriculum=curriculum, component_capacity=source_capacity,
                                  max_side=max_side)
                recipe = json.loads(json.dumps(case.record))
            if recipe["sample_id"] not in certified.NONEMPTY:
                continue
            rows.append({"name": recipe["sample_id"], "client": case.record.get("client", "")})
            cases.append(case)
        population = {"label": "EXP-068/069 fixed anchored population (replayed scenes)",
                      "boards": len(rows), "clients": sorted({row["client"] for row in rows}),
                      "replay": {"source_run": "runs/m3-occscale-lever-r1",
                                 "ledger": "runs/m3-occscale-lever-r1/training-probe.jsonl",
                                 "widening": "probe_population.training_extension_specs(base_seed, 3, 12)",
                                 "reconstruction": "m2_curriculum.replay_case / sample_for",
                                 "registration_pin": "runs/m3-occscale-registration-r2/result.json"}}

    boards, margins, truths = [], [], []
    checks = {"token_rank": True, "token_width": True, "token_classes": True,
              "hold_shape": True, "hold_target": True}
    for row, case in zip(rows, cases):
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        target = targets_for(case.frame.state, prepared)
        component_target = component_tensors([case.frame.state], capacity=capacity)
        pixels = instrument.raster(case.frame.image)
        snapped, _ = instrument.stage_lattice(pixels)
        width, height = prepared.padded_size
        axes = []
        for key in ("origin", "u", "v"):
            x, y = (float(value) for value in snapped[key][:2])
            axes.append([x * prepared.scale_x / width, y * prepared.scale_y / height])
        original = model_module.decode_lattice
        model_module.decode_lattice = base.force(axes)
        try:
            with torch.no_grad():
                output = model(prepared.pixels[None], prepared.valid[None])
        finally:
            model_module.decode_lattice = original
        raw = visible_window(output["final"]["occupancy"], target, "occupancy")
        margin = [float(value) for value in raw.reshape(-1).numpy()]
        truth = [bool(value) for value in target["occupied"].reshape(-1).numpy()]
        if len(margin) != CELLS:
            raise SystemExit(f"board {row['name']} carries {len(margin)} cells, expected {CELLS}")
        margins.append(margin)
        truths.append(truth)
        boards.append({"case": row["name"],
                       "client": case.record.get("client") or row.get("client", ""),
                       "queue": parse_components(output, component_target, checks, capacity)})

    truth_supported = sum(1 for truth in truths if price.supported(truth))
    unsupported = []
    for row, truth in zip(rows, truths):
        if price.supported(truth):
            continue
        floating = [comp for comp in price.components(truth)
                    if not any(cell // W == 0 for cell in comp)]
        unsupported.append({"case": row["name"],
                            "components": len(price.components(truth)),
                            "unsupported_components": len(floating),
                            "floating_cells": sum(len(comp) for comp in floating)})
    zero_exact = 0
    corrupt = {"tested": 0, "valid": 0, "differs": 0, "restored": 0, "cases": []}
    for truth in truths:
        fixed = [12.0 if value else -12.0 for value in truth]
        _, board, _, _ = decode_exact(fixed)
        zero_exact += int([bool(value) for value in board] == truth)
        cell, broken = corrupt_once(truth)
        if cell is None:
            continue
        broken_margin = list(fixed)
        broken_margin[cell] = -12.0
        _, board, _, _ = decode_exact(broken_margin)
        decoded = [bool(value) for value in board]
        corrupt["tested"] += 1
        corrupt["valid"] += int(price.supported(decoded))
        corrupt["differs"] += int(decoded != broken)
        corrupt["restored"] += int(decoded == truth)
        corrupt["cases"].append({"cell": int(cell), "valid": bool(price.supported(decoded)),
                                 "differs_from_corruption": bool(decoded != broken),
                                 "restored_truth": bool(decoded == truth)})

    for entry, margin, truth in zip(boards, margins, truths):
        identity = [value >= 0.0 for value in margin]
        score, exact_board, descent, descent_score = decode_exact(margin)
        exact_board = [bool(value) for value in exact_board]
        truth_array = np.array(truth)
        entry.update({
            "identity": board_counts(identity, truth_array),
            "descent": board_counts(descent, truth_array),
            "exact": board_counts(exact_board, truth_array),
            "identity_exact": bool(not np.any(np.array(identity) != truth_array)),
            "descent_exact": bool(not np.any(np.array(descent, dtype=bool) != truth_array)),
            "exact_exact": bool(not np.any(np.array(exact_board) != truth_array)),
            "exact_valid": bool(price.supported(exact_board)),
            "optimum_score": round(float(score), 6),
            "descent_score": round(float(descent_score), 6),
            "optimum_above_descent": round(float(score - descent_score), 6),
            "cells_changed_from_identity": int(np.sum(np.array(exact_board) != np.array(identity))),
            "exact_differences_from_truth": int(np.sum(np.array(exact_board) != truth_array)),
        })

    identity_accuracy, known_cells = accuracy(boards, "identity")
    descent_accuracy, _ = accuracy(boards, "descent")
    exact_accuracy, _ = accuracy(boards, "exact")
    identity_block = component_report(boards, "identity")
    descent_block = component_report(boards, "descent")
    exact_block = component_report(boards, "exact")
    failed = []
    if truth_supported != len(boards):
        failed.append("truth_supported")
    if zero_exact != len(boards):
        failed.append("zero_noise_truth_reproduced")
    if not (corrupt["tested"] > 0 and corrupt["valid"] == corrupt["tested"]):
        failed.append("corruption_repaired")
    if not (corrupt["tested"] > 0 and corrupt["differs"] == corrupt["tested"]):
        failed.append("corruption_changed")
    valid = (truth_supported == len(boards) and zero_exact == len(boards)
             and corrupt["tested"] > 0 and corrupt["valid"] == corrupt["tested"]
             and corrupt["differs"] == corrupt["tested"]
             and all(entry["exact_valid"] for entry in boards) and all(checks.values()))
    report = {
        "instrument": "exact-decode",
        "mode": "constraint-decode",
        "rule": "docs/FULLPARSE_RULE.md",
        "rule_section": 9,
        "scope_commit": RULE_SCOPE_COMMIT,
        "trial": TRIAL,
        "checkpoint": args.run,
        "population": {**population, "boards": len(boards), "cells": known_cells,
                       "clients": sorted({entry["client"] for entry in boards})},
        "provenance": {"board": "exact DP over the checkpoint's occupancy logits under the support "
                                "invariant (FULLPARSE_RULE scope note 9)",
                       "queue": "component-head read: queue_tokens argmax over capacity+1 classes, "
                                "whole observed visible queue (scope note 2/1)",
                       "hold": "component-head read: hold_piece argmax over 7 classes",
                       "all_three": "conjunction of the board decode and the two component-head reads"},
        "decoder": {"name": "exact maximum of sum(margin) over supported boards",
                    "method": "broken-profile DP over the 10x20 board, admissible-bound pruning",
                    "support_rule": "every 4-connected occupied component contains a row-0 cell",
                    "comparison": "EXP-049 support descent, same margins"},
        "validation": {"truth_boards": len(boards), "truth_supported": truth_supported,
                       "zero_noise_truth_reproduced": zero_exact, "corruption": corrupt,
                       "unsupported_truth_boards": unsupported, "queue_plumbing": checks,
                       "failed_gates": failed, "passed": bool(valid)},
        "per_cell": {"identity": identity_accuracy, "descent": descent_accuracy, "exact": exact_accuracy},
        "components": {"identity": identity_block, "descent": descent_block, "exact": exact_block},
        "optimum": {"above_descent_total": round(sum(entry["optimum_above_descent"] for entry in boards), 6),
                    "cells_changed_from_identity": int(sum(entry["cells_changed_from_identity"]
                                                           for entry in boards))},
        "verdict": ("instrument-failure" if not valid else
                    "go" if exact_block["board"]["exact_boards"] > 0 else "no-go"),
        "boards": boards,
        "status": "scored" if valid else "void",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "boards"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
