"""Recompute every published price of the stage-control ruling from the lattice and the measured per-board rates.

    groups -> board cap (3 x groups) -> cells (board cap x 200) -> seconds (features + fit + census)
           -> declared ceiling (next 300 s multiple) -> cache (cells x 158 features x 8 or 4 bytes)

Reads `docs/exp103-adjudication.json` (the committed measured rates and options) and the ruling request, prints the
chain, and exits non-zero if any published figure disagrees with the recomputation. `tests/test_ruling_arithmetic.py`
enforces the same relations inside the suite; this script is the one-stop audit for a reader.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADJUDICATION = ROOT / "docs" / "exp103-adjudication.json"
RULING = ROOT / "docs" / "RULING_REQUEST_STAGE_CONTROL.md"
CELLS = 200
FEATURES = 158


def chain(groups, feature_rate, fit_rate, census):
    boards = groups * 3
    cells = boards * CELLS
    features = round(boards * feature_rate, 2)
    fit = round(boards * fit_rate, 2)
    total = round(features + fit + census, 2)
    ceiling = -(-int(total * 100) // 30000) * 300
    return {
        "groups": groups,
        "board_cap": boards,
        "cells": cells,
        "feature_seconds": features,
        "fit_seconds": fit,
        "census_seconds": census,
        "total_seconds": total,
        "declared_ceiling": ceiling,
        "cache_mib_f64": round(cells * FEATURES * 8 / 2 ** 20, 1),
        "cache_mib_f32": round(cells * FEATURES * 4 / 2 ** 20, 1),
    }


def main():
    data = json.loads(ADJUDICATION.read_text(encoding="utf-8"))
    measured = data["measured"]
    ruling = RULING.read_text(encoding="utf-8")
    failures = []

    print(f"{'groups':>7} {'board cap':>10} {'cells':>10} {'features':>9} {'fit':>9} {'census':>8} "
          f"{'total':>9} {'ceiling':>8} {'MiB f64':>8} {'MiB f32':>8}")

    for name, option in data["options"].items():
        expect = chain(option["groups"], measured["feature_rate_seconds_per_board"],
                       measured["fit_rate_seconds_per_board"], measured["census_seconds"])
        print(f"{expect['groups']:>7,} {expect['board_cap']:>10,} {expect['cells']:>10,} "
              f"{expect['feature_seconds']:>9} {expect['fit_seconds']:>9} {expect['census_seconds']:>8} "
              f"{expect['total_seconds']:>9} {expect['declared_ceiling']:>8} "
              f"{expect['cache_mib_f64']:>8} {expect['cache_mib_f32']:>8}")

        for key, label in (("boards_cap", "board cap"), ("cells_cap", "cells"),
                           ("feature_seconds", "feature seconds"), ("fit_seconds", "fit seconds"),
                           ("total_seconds", "total seconds"), ("declared_ceiling", "declared ceiling"),
                           ("cache_mib_cap_f64", "float64 cache"), ("cache_mib_cap_f32", "float32 cache")):
            published = option[key]
            if abs(published - expect[{ "boards_cap": "board_cap", "cells_cap": "cells",
                                        "feature_seconds": "feature_seconds", "fit_seconds": "fit_seconds",
                                        "total_seconds": "total_seconds",
                                        "declared_ceiling": "declared_ceiling",
                                        "cache_mib_cap_f64": "cache_mib_f64",
                                        "cache_mib_cap_f32": "cache_mib_f32"}[key]]) > 1e-6:
                failures.append(f"{name}: {label} {published} disagrees with {expect}")
        for token in (f"`{expect['board_cap']:,}`",
                      f"`{expect['cells']:,}`",
                      f"`{expect['total_seconds']}`",
                      f"`{expect['declared_ceiling']}` s",
                      f"`{expect['cache_mib_f64']}` MiB",
                      f"`{expect['cache_mib_f32']}` MiB"):
            if token not in ruling:
                failures.append(f"{name}: the ruling request does not quote {token}")

    if failures:
        for failure in failures:
            print("DRIFT:", failure, file=sys.stderr)
        return 1
    print("every published price closes its chain")
    return 0


if __name__ == "__main__":
    sys.exit(main())
