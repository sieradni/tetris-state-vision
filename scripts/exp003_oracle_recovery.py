"""EXP-003: procedural-renderer oracle-start recovery (render-and-compare feasibility).

The committed EXP-003 card asks one question before any learned renderer is commissioned: with
the *existing* corpus-v3 renderer, does re-rendering a hypothesised board and comparing it with
the capture identify the discrete state under client variation?  No training, no learned
renderer, no human labels: the truth is the generator's own state, the perturbation is one
removed cell plus one retyped cell, and the score is how many of those sites come back.

The instrument is ``tetris_vision.render_compare``: the capture and every hypothesis are warped
onto the board's own canonical cell frame and compared there.  The population, the scale and the
coverage rule are EXP-001's, imported from its own builder, so the 2 cropped
``heldout_custom_same`` cases remain coverage failures and no re-selection is possible.

Declared, not tuned (card pre-run amendment, 2026-11-17): the stride draw over the 301 visible
non-empty cases, the removal/retype site rule, the independent re-render seed (smallest offset
whose ``randint(*client.cells)`` equals the capture's cell size, so only stochastic detail is
redrawn), the residual (mean absolute RGB difference over the board interior of the canonical
raster), the loop (``4`` proposed cells per scan, all ``8`` cell values, at most ``2`` scans =
at most 57 renders per capture) and the reading rule.

Usage (inside run_bounded.py):
    python scripts/exp003_oracle_recovery.py --receipt runs/exp003-r1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from probe_model import require_bounded_job  # noqa: E402
from exp001_corner_probe import CAPTURE_SIDE, P1_GROUPS, P1_SEED, _p1_metadata  # noqa: E402
from m2_stream_v3 import sample_case_v3  # noqa: E402

MECHANISM = "procedural renderer oracle-start recovery (render-and-compare)"
FORMAT = "exp003-oracle-recovery-receipt/1"
DRAW_CASES = 32
RECOVERY_BAR = 0.90
RECOVERY_PASS = 0.95
RANKING_AUC_BAR = 0.90
LATENCY_BAR_SECONDS = 2.0
SCANS = 2
PROPOSE = 4
RERENDER_XOR = 0xE0030000
SEED_ATTEMPTS = 256
PERTURB_XOR = 0xC0FFEE
CELLS = 200
GENERATORS = ("play.py", "clients.py", "render_v3.py", "m2_stream_v3.py",
              "render_compare.py", "refine.py")


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sources():
    found = {}
    for name in GENERATORS:
        path = ROOT / ("scripts" if name == "m2_stream_v3.py" else "src/tetris_vision") / name
        found[name] = _file_sha256(path)
    found["exp003_oracle_recovery.py"] = _file_sha256(Path(__file__).resolve())
    return found


def draw_indices(population, cases=DRAW_CASES):
    """The declared stride draw: a function of the population size alone."""
    if cases < 2 or cases > population:
        raise ValueError("draw size outside the population")
    picks = sorted({round(index * (population - 1) / (cases - 1)) for index in range(cases)})
    if len(picks) != cases:
        raise RuntimeError(f"stride draw collapsed to {len(picks)} distinct cases")
    return picks


def reading(recovery, auc, latency):
    """The pre-registered reading of one run."""
    if recovery >= RECOVERY_PASS and auc >= RANKING_AUC_BAR and latency <= LATENCY_BAR_SECONDS:
        return "recover-passes"
    if recovery >= RECOVERY_BAR and auc >= RANKING_AUC_BAR and latency <= LATENCY_BAR_SECONDS:
        return "recover-one-more-mechanism"
    return "recover-fails"


def verdict(summary):
    label = reading(summary["site_recovery_pooled"], summary["ranking_auc"],
                    summary["latency_seconds"]["mean"])
    return {
        "mechanism": MECHANISM,
        "reading": label,
        "recovery_bar": RECOVERY_BAR,
        "recovery_pass": RECOVERY_PASS,
        "ranking_auc_bar": RANKING_AUC_BAR,
        "latency_bar_seconds": LATENCY_BAR_SECONDS,
        "site_recovery_pooled": summary["site_recovery_pooled"],
        "ranking_auc": summary["ranking_auc"],
        "mean_latency_seconds": summary["latency_seconds"]["mean"],
        "render_and_compare_admitted": label == "recover-passes",
        "coverage_product_fallback": label == "recover-fails",
        "one_more_mechanism_required": label == "recover-one-more-mechanism",
        "reason": {
            "recover-passes": "site recovery >= 0.95, ranking AUC >= 0.90 and mean latency <= 2.0 s",
            "recover-one-more-mechanism": (
                "site recovery in [0.90, 0.95) with ranking AUC >= 0.90 and latency met"),
            "recover-fails": "site recovery < 0.90, ranking AUC < 0.90 or mean latency > 2.0 s",
        }[label],
    }


def _pixels_sha256(image):
    import struct
    return hashlib.sha256(struct.pack("<II", *image.size) + image.mode.encode() +
                          image.tobytes()).hexdigest()


def _percentile(values, q):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q / 100.0
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _render_seed(seed, client, cell):
    """The declared independent re-render seed: same cell size, different stochastic draw."""
    base = seed ^ RERENDER_XOR
    for offset in range(SEED_ATTEMPTS):
        candidate = base + offset
        if random.Random(candidate).randint(*client.cells) == cell:
            return candidate, offset
    return None, None


def _case_client(record):
    """The client the sampler actually drew this case with.

    ``m2_stream_v3`` treats the queue flow and side as a generator axis for the non-development
    splits, so a plain ``sample_client`` lookup reproduces the wrong layout there (measured: an
    8 px board-bottom shift, which the geometry check refuses). The recorded ``layout_variant``
    is the sampler's own field, and every rendered hypothesis must reproduce the recorded layout
    exactly.
    """
    from tetris_vision.clients import sample_client

    client = sample_client(record["group_index"], record["view"], record["split"])
    if record["split"] != "development":
        variant = record["layout_variant"]
        client = replace(client,
                         queue_flow=("vertical", "horizontal", "wrapped")[variant % 3],
                         queue_side=("left", "right", "top", "bottom")[variant // 3])
    return client


def _population(seed, capture_side):
    rows, scored, failures, skipped = _p1_metadata(P1_GROUPS, capture_side)
    built, empty = [], 0
    for row in scored:
        case = sample_case_v3(row["group_index"], row["view"], row["split"], seed,
                              max_side=capture_side)
        if case.record["sample_id"] != row["sample_id"]:
            raise RuntimeError("population replay identity differs from EXP-001")
        occupied = sum(1 for line in case.record["world"]["locked"] for value in line if value)
        if occupied == 0:
            empty += 1
            continue
        built.append({"row": row, "case": case, "occupied": occupied,
                      "client": _case_client(case.record)})
    return built, empty, failures, skipped


def _run_case(item, args):
    from tetris_vision.clients import ink_aliases
    from tetris_vision.play import simulate
    from tetris_vision.render_compare import (board_corners, canonical_board, cell_matches,
                                              distinguishable, gradient_search, label_rows,
                                              perturbation, residual, site_matches)
    from tetris_vision.render_v3 import render_case

    row, case, client = item["row"], item["case"], item["client"]
    record = case.record
    lattice = case.frame.state.board.lattice
    labels = label_rows(case.frame.state.board)
    world = simulate(record["seed"] * 3 + record["view"] + len(record["archetype"]),
                     record["archetype"], queue_length=record["queue_length"])
    if [list(line) for line in world.locked] != [list(line) for line in record["world"]["locked"]]:
        raise RuntimeError("world replay differs from the record")
    if _pixels_sha256(case.frame.image) != record["image_pixels_sha256"]:
        raise RuntimeError("capture bytes differ from the record")
    corners = board_corners(lattice)
    width, height = case.frame.image.size
    for point in corners:
        if not (0.0 <= point[0] < width and 0.0 <= point[1] < height):
            raise RuntimeError("case is not corner-visible")

    seed, offset = _render_seed(record["seed"] ^ 0x5EED, client, record["appearance"]["cell"])
    if seed is None:
        raise RuntimeError("no re-render seed reproduces the capture cell size")

    def render(rows):
        painted = replace(world, locked=tuple(tuple(line) for line in rows))
        rendered = render_case(painted, client, seed, queue_length=record["queue_length"])
        if rendered.state.board is None:
            raise RuntimeError("candidate render lost the board")
        if rendered.state.board.lattice != lattice or rendered.image.size != case.frame.image.size:
            raise RuntimeError(
                "candidate render geometry drifted from the capture: "
                f"lattice {rendered.state.board.lattice} vs {lattice}, "
                f"size {rendered.image.size} vs {case.frame.image.size}, "
                f"cell {rendered.meta['cell']} vs {record['appearance']['cell']}, "
                f"layout {rendered.meta['layout']} vs {record['layout']}")
        return canonical_board(rendered.image, lattice)

    aliases = ink_aliases(client)
    named = distinguishable(aliases)
    rng = random.Random(record["seed"] ^ PERTURB_XOR)
    start_rows, sites = perturbation(world.locked, labels, rng, set(named))

    started = time.perf_counter()
    capture = canonical_board(case.frame.image, lattice)
    start_warp = render(start_rows)
    start_residual = residual(capture, start_warp)
    search = gradient_search(render, capture, start_rows, steps=args.scans, propose=args.propose)
    latency = time.perf_counter() - started

    truth = render([list(line) for line in world.locked])
    true_residual = residual(capture, truth)

    start_sites = site_matches(start_rows, labels, sites)
    final_sites = site_matches(search["rows"], labels, sites)
    ranking = 1.0 if true_residual < start_residual else (0.5 if true_residual == start_residual else 0.0)
    proposed = {(entry["column"], entry["row"]) for entry in search["scans"][0]} if search["scans"] else set()
    return {
        "sample_id": record["sample_id"],
        "client": row["client"],
        "split": row["split"],
        "group_index": row["group_index"],
        "view": row["view"],
        "archetype": record["archetype"],
        "queue_length": record["queue_length"],
        "cell_px": record["appearance"]["cell"],
        "image_size": list(case.frame.image.size),
        "occupied_cells": item["occupied"],
        "named_types": list(named),
        "rerender_seed_offset": offset,
        "sites": [dict(site, expected=labels[site["row"]][site["column"]][1],
                       in_first_proposal=(site["column"], site["row"]) in proposed)
                  for site in sites],
        "start_residual": round(start_residual, 10),
        "true_residual": round(true_residual, 10),
        "ranking": ranking,
        "start_site_matches": [bool(value) for value in start_sites],
        "final_site_matches": [bool(value) for value in final_sites],
        "start_cell_matches": cell_matches(start_rows, labels),
        "final_cell_matches": cell_matches(search["rows"], labels),
        "trace": search["trace"],
        "scans": search["scans"],
        "renders": search["renders"] + 2,
        "latency_seconds": round(latency, 6),
    }


def _summarize(cases):
    sites = sum(len(case["sites"]) for case in cases)
    recovered = sum(sum(case["final_site_matches"]) for case in cases)
    start_recovered = sum(sum(case["start_site_matches"]) for case in cases)
    cells = CELLS * len(cases)
    final_cells = sum(case["final_cell_matches"] for case in cases)
    start_cells = sum(case["start_cell_matches"] for case in cases)
    latencies = [case["latency_seconds"] for case in cases]
    per_client = {}
    for case in cases:
        entry = per_client.setdefault(case["client"], {"cases": 0, "sites": 0, "recovered": 0,
                                                       "latency": []})
        entry["cases"] += 1
        entry["sites"] += len(case["sites"])
        entry["recovered"] += sum(case["final_site_matches"])
        entry["latency"].append(case["latency_seconds"])
    for entry in per_client.values():
        entry["site_recovery"] = entry["recovered"] / entry["sites"]
        entry["mean_latency_seconds"] = round(statistics.fmean(entry["latency"]), 6)
        entry["latency"] = [round(value, 6) for value in entry["latency"]]
    return {
        "cases": len(cases),
        "sites": sites,
        "sites_recovered": recovered,
        "site_recovery_pooled": recovered / sites,
        "site_recovery_start": start_recovered / sites,
        "cell_exactness_pooled": final_cells / cells,
        "cell_exactness_start": start_cells / cells,
        "cases_fully_recovered": sum(1 for case in cases if all(case["final_site_matches"])),
        "cases_untouched": sum(1 for case in cases if not case["trace"]),
        "ranking_auc": statistics.fmean(case["ranking"] for case in cases),
        "latency_seconds": {
            "mean": round(statistics.fmean(latencies), 6),
            "median": round(statistics.median(latencies), 6),
            "p95": round(_percentile(latencies, 95), 6),
            "max": round(max(latencies), 6),
        },
        "renders": {
            "mean": round(statistics.fmean(case["renders"] for case in cases), 3),
            "max": max(case["renders"] for case in cases),
        },
        "per_client": per_client,
    }


def _run(args):
    ceiling = require_bounded_job()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    from tetris_vision import render_compare

    started_wall = time.time()
    started = time.monotonic()
    frozen = sources()
    population, empty, failures, skipped = _population(args.seed, args.capture_side)
    picks = draw_indices(len(population), args.cases)
    drawn = [population[index] for index in picks]
    print(f"population: {len(population)} visible non-empty of {len(population) + empty} "
          f"visible ({empty} empty), {len(failures)} coverage failures; draw {len(drawn)}",
          flush=True)

    cases, latencies = [], []
    for order, item in enumerate(drawn):
        case = _run_case(item, args)
        cases.append(case)
        latencies.append(case["latency_seconds"])
        print(f"[{order + 1:02d}/{len(drawn)}] {case['sample_id']:<48} "
              f"sites={len(case['sites'])} recovered={sum(case['final_site_matches'])}/"
              f"{len(case['sites'])} d_true={case['true_residual']:.5f} "
              f"d_start={case['start_residual']:.5f} lat={case['latency_seconds']:.2f}s "
              f"renders={case['renders']}", flush=True)

    summary = _summarize(cases)
    result = {
        "format": FORMAT,
        "status": "complete",
        "experiment": "EXP-003",
        "date": "2026-11-17",
        "mechanism": MECHANISM,
        "population": {
            "name": "P1 audited corner-visible, non-empty",
            "definition": ("EXP-001's enumerated P1 (development plus audit held-out cases), the "
                           "326 with all four board corners inside the capture, then the 301 whose "
                           "locked board is non-empty"),
            "p1_total_cases": len(population) + empty + len(failures),
            "visible_cases": len(population) + empty,
            "empty_cases": empty,
            "visible_nonempty_cases": len(population),
            "drawn_cases": len(drawn),
            "draw_rule": "index(i) = round(i * (n - 1) / 31) over the canonical order, i = 0..31",
            "draw_indices": picks,
            "clients": sorted({case["client"] for case in cases}),
            "split_counts": {split: sum(1 for case in cases if case["split"] == split)
                             for split in ("development", "audit")},
            "archetype_counts": {name: sum(1 for case in cases if case["archetype"] == name)
                                 for name in sorted({case["archetype"] for case in cases})},
            "coverage_failures": [failure["sample_id"] for failure in failures],
            "skipped_audit_cases": skipped,
        },
        "declaration": {
            "renderer": "tetris_vision.render_v3.render_case, unchanged, at the case's own client",
            "rerender_seed": ("capture seed ^ 0xE0030000 plus the smallest offset whose "
                              "randint(*client.cells) equals the capture cell size"),
            "residual": ("mean absolute RGB difference over the board interior of the canonical "
                         "cell frame (margin 6.0 cells, 8 px per cell, 176x256)"),
            "search": {"scans": args.scans, "proposed_cells": args.propose,
                       "values": list(render_compare.CELL_VALUES),
                       "improvement_eps": render_compare.IMPROVEMENT_EPS,
                       "max_renders": 1 + args.scans * args.propose * 7},
            "perturbation": ("one observable locked cell removed, plus one retyped cell whose "
                             "label names a single piece; G cells are never sites"),
            "recovery": ("fraction of perturbation sites restored to their image-supported "
                         "label, pooled over cases"),
            "reading_rule": ("recover-passes at >= 0.95 sites, AUC >= 0.90 and mean latency "
                             "<= 2.0 s; one more mechanism in [0.90, 0.95); fail otherwise"),
        },
        "bounded_job": {"memory_ceiling_bytes": ceiling, "supervisor": "scripts/run_bounded.py"},
        "sources": frozen,
        "cases": cases,
        "summary": summary,
    }
    result["verdict"] = verdict(summary)
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started_wall))
    if sources() != frozen:
        raise RuntimeError("runtime source changed during the run")

    receipt = Path(args.receipt)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with open(receipt, "x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=False)
        stream.write("\n")
    print(f"verdict: {result['verdict']['reading']} "
          f"recovery={summary['site_recovery_pooled']:.4f} "
          f"auc={summary['ranking_auc']:.4f} "
          f"latency={summary['latency_seconds']['mean']:.3f}s", flush=True)
    print(f"receipt: {receipt}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--seed", type=int, default=P1_SEED)
    parser.add_argument("--capture-side", type=int, default=CAPTURE_SIDE)
    parser.add_argument("--cases", type=int, default=DRAW_CASES)
    parser.add_argument("--scans", type=int, default=SCANS)
    parser.add_argument("--propose", type=int, default=PROPOSE)
    raise SystemExit(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
