"""EXP-125 the read wall, stated in the gate's currency.

The record's standing wall (EXP-075) binds the `240`/`1,024` weights of the `0.847703` baseline: `2.300%`
per-cell union error at `26.417x` the requirement. The census is no longer scored from those weights - it is
scored from EXP-111's `1,024`-group model, `404` of `444` reachable boards at `0.000833` - so the wall the
direction needs is not yet stated in the gate's own currency.

This instrument fits, renders, decodes and bootstraps nothing. It reads eight committed reports, asserts every
figure it cites against the report that carries it, and computes what admission costs and what every measured
mechanism delivers:

- the census point and the best granted-lattice point, each against the requirement and against the admission
  point the declared corpus carries (EXP-116's identity, re-stated by EXP-120);
- the frame requirement in cells (EXP-085's `d_95`) against the deterministic stage's measured displacement, and
  the exact-board share at a perfect frame against the `0.95` gate;
- the residual's `64` cells, their margin-quartile concentration, and each local stratum's oracle point with the
  declared half-width added back - the smallest measured targets that would admit.

The verdict rule is fixed in card EXP-125 before this instrument runs: `exp125-read-wall-stated` iff all seven
declared conditions hold; `exp125-wall-refused` otherwise, naming the clause that does not.
"""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENT = 0.000870657
SOURCES = {
    "exp111": "docs/exp111-admission-r1.json",
    "exp112": "docs/exp112-variance-r1.json",
    "exp115": "docs/exp115-ceiling-r1.json",
    "exp116": "docs/exp116-admission-reach-r1.json",
    "exp117": "docs/exp117-cell-residual-r1.json",
    "exp118": "docs/exp118-truth-conditioned-r1.json",
    "exp120": "docs/exp120-lever-recheck.json",
    "exp085": "docs/exp085-frame-requirement-r1.json",
}


def say(message):
    print(message, flush=True)


def load(relative):
    path = ROOT / relative
    if not path.is_file():
        raise SystemExit(f"refusing: committed report is missing: {relative}")
    return json.loads(path.read_text(encoding="utf-8"))


def find(mapping, keys, label):
    node = mapping
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            where = " -> ".join(keys)
            raise SystemExit(f"refusing: {label} does not carry {where}; keys here: "
                             f"{sorted(node) if isinstance(node, dict) else type(node).__name__}")
        node = node[key]
    return node


def assert_equal(actual, expected, label):
    if actual != expected:
        raise SystemExit(f"refusing: {label} reads {actual!r}, the committed report says {expected!r}")


def read_committed(reports):
    """Every cited figure, asserted against the report that carries it."""
    census = reports["exp112"]
    assert_equal(find(census, ("decision", "point"), "EXP-112"), 0.0009535676810073452,
                 "EXP-112 census point")
    assert_equal(find(census, ("decision", "lower"), "EXP-112"), 0.0008493788449372147,
                 "EXP-112 census lower")
    assert_equal(find(census, ("decision", "upper"), "EXP-112"), 0.0010613297305997126,
                 "EXP-112 census upper")
    assert_equal(find(census, ("decision", "half_width"), "EXP-112"), 0.00010597544283124895,
                 "EXP-112 half-width")
    assert_equal(find(census, ("decision", "requirement"), "EXP-112"), REQUIREMENT,
                 "EXP-112 requirement")
    assert_equal(find(census, ("decision", "verdict"), "EXP-112"), "exp112-unresolved",
                 "EXP-112 verdict")
    assert_equal(find(census, ("census", "boards"), "EXP-112"), 3812, "EXP-112 scored boards")
    assert_equal(find(census, ("census", "decoded_exact"), "EXP-112"), 3407, "EXP-112 exact boards")

    ceiling = reports["exp115"]
    assert_equal(find(ceiling, ("at_ceiling", "point"), "EXP-115"), 0.0009535676810073452,
                 "EXP-115 ceiling point")
    assert_equal(find(ceiling, ("at_ceiling", "half_width"), "EXP-115"), 9.0457071650627e-05,
                 "EXP-115 ceiling half-width")
    assert_equal(find(ceiling, ("at_ceiling", "draws"), "EXP-115"), 2304,
                 "EXP-115 ceiling draws")
    assert_equal(find(ceiling, ("n_star",), "EXP-115"), 2699.116186378275, "EXP-115 n*")
    assert_equal(find(ceiling, ("corpus", "shortfall"), "EXP-115"), 395.11618637827496,
                 "EXP-115 shortfall")
    assert_equal(find(ceiling, ("verdict",), "EXP-115"), "exp115-corpus-cannot-decide",
                 "EXP-115 verdict")

    reach = reports["exp116"]
    admission_points = find(reach, ("identity", "admission_requires_point_at_most"), "EXP-116")
    assert_equal(admission_points["1728"], 0.0007646815571687512,
                 "EXP-116 admission point at 1,728")
    assert_equal(admission_points["2304"], 0.000780199928349373,
                 "EXP-116 admission point at 2,304")
    assert_equal(find(reach, ("identity", "improvement_to_admit_at_development"), "EXP-116"),
                 0.19808360497186261, "EXP-116 improvement at development")
    assert_equal(find(reach, ("identity", "improvement_to_admit_at_any_size"), "EXP-116"),
                 0.08694787235213197, "EXP-116 improvement at any size")
    assert_equal(find(reach, ("verdict",), "EXP-116"), "exp116-corpus-cannot-admit",
                 "EXP-116 verdict")
    admits_at = find(reach, ("admits_at",), "EXP-116")
    if admits_at != []:
        raise SystemExit(f"refusing: EXP-116 admits at {admits_at}, so no wall can be stated")

    recheck = reports["exp120"]
    assert_equal(find(recheck, ("identity", "admission_point_at_declared_corpus"), "EXP-120"),
                 0.000780199928349373, "EXP-120 admission point")
    assert_equal(find(recheck, ("verdict",), "EXP-120"), "exp120-enlargement-worse",
                 "EXP-120 verdict")
    checks = find(recheck, ("checks",), "EXP-120")
    failed = [name for name, value in checks.items() if not value]
    if failed:
        raise SystemExit(f"refusing: EXP-120's own checks do not all hold: {failed}")
    tiers = find(recheck, ("tiers",), "EXP-120")

    granted = reports["exp111"]
    assert_equal(find(granted, ("census", "error"), "EXP-111"), 0.0008333333333333334,
                 "EXP-111 granted-lattice error")
    assert_equal(find(granted, ("census", "boards"), "EXP-111"), 444,
                 "EXP-111 reachable boards")
    assert_equal(find(granted, ("census", "decoded_exact"), "EXP-111"), 404,
                 "EXP-111 exact boards")
    assert_equal(find(granted, ("decision", "upper"), "EXP-111"), 0.001131243063263041,
                 "EXP-111 interval upper")
    assert_equal(find(granted, ("decision", "verdict"), "EXP-111"), "exp111-indeterminate",
                 "EXP-111 verdict")

    frame = reports["exp085"]
    assert_equal(find(frame, ("crossings", "d_95"), "EXP-085"), 0.064041, "EXP-085 d_95")
    assert_equal(find(frame, ("stage_displacement", "median"), "EXP-085"), 0.159682,
                 "EXP-085 stage median")
    assert_equal(find(frame, ("stage_displacement", "mean"), "EXP-085"), 1.954009,
                 "EXP-085 stage mean")
    assert_equal(find(frame, ("stage_displacement", "p95"), "EXP-085"), 7.950348,
                 "EXP-085 stage p95")
    assert_equal(find(frame, ("control", "granted_exact"), "EXP-085"), 301,
                 "EXP-085 perfect-frame exact boards")
    assert_equal(find(frame, ("control", "boards"), "EXP-085"), 446, "EXP-085 censused boards")
    assert_equal(find(frame, ("decision", "best_rate"), "EXP-085"), 0.674888,
                 "EXP-085 perfect-frame rate")
    assert_equal(find(frame, ("decision", "verdict"), "EXP-085"), "unreached", "EXP-085 verdict")

    residual = reports["exp117"]
    assert_equal(find(residual, ("arithmetic", "known_cells"), "EXP-117"), 762400,
                 "EXP-117 known cells")
    assert_equal(find(residual, ("arithmetic", "wrong_cells"), "EXP-117"), 727,
                 "EXP-117 wrong cells")
    assert_equal(find(residual, ("arithmetic", "admitted_wrong_cells_at_most"), "EXP-117"), 663,
                 "EXP-117 admitted wrong cells")
    assert_equal(find(residual, ("arithmetic", "gap_cells"), "EXP-117"), 64, "EXP-117 gap cells")
    quartiles = find(residual, ("population", "margin_quartile"), "EXP-117")
    assert_equal(quartiles["q1-lowest"]["wrong"], 710, "EXP-117 lowest-quartile wrong cells")
    assert_equal(quartiles["q1-lowest"]["share_of_wrong"], 0.9766162310866575,
                 "EXP-117 lowest-quartile share")
    assert_equal(find(residual, ("decision", "best_local_oracle_point"), "EXP-117"),
                 0.0006964847848898216, "EXP-117 best local oracle point")
    assert_equal(find(residual, ("decision", "best_local_wrong_cells"), "EXP-117"), 196,
                 "EXP-117 best local stratum cells")

    truth = reports["exp118"]
    assert_equal(find(truth, ("decision", "best_local_stratum", "oracle_point"), "EXP-118"),
                 0.0007684050222431003, "EXP-118 column-4-empty oracle point")
    assert_equal(find(truth, ("decision", "verdict"), "EXP-118"), "exp118-residual-read",
                 "EXP-118 verdict")
    return {
        "census": census,
        "ceiling": ceiling,
        "reach": reach,
        "recheck": recheck,
        "granted": granted,
        "frame": frame,
        "residual": residual,
        "truth": truth,
        "tiers": tiers,
        "admission_points": admission_points,
        "quartiles": quartiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--declared-ceiling", type=int, default=300)
    args = parser.parse_args()
    started = time.monotonic()

    committed = {name: load(path) for name, path in SOURCES.items()}
    data = read_committed(committed)

    census_point = 0.0009535676810073452
    census_upper = 0.0010613297305997126
    half_width_at_declared = 9.0457071650627e-05
    admission_point = 0.000780199928349373
    best_granted = 0.0008333333333333334
    d_95 = 0.064041
    stage_median = 0.159682
    stage_mean = 1.954009
    stage_p95 = 7.950348
    perfect_frame = 301 / 446
    gate = 0.95
    gap_cells = 64
    admitted_cells = 663
    wrong_cells = 727
    lowest_share = 0.9766162310866575

    census_over_admission = census_point / admission_point
    census_over_requirement = census_point / REQUIREMENT
    granted_over_admission = best_granted / admission_point
    granted_over_requirement = best_granted / REQUIREMENT
    admission_over_requirement = admission_point / REQUIREMENT
    improvement_at_declared = 1.0 - admission_point / census_point
    improvement_at_development = 1.0 - data["admission_points"]["1728"] / census_point
    frame_short_median = stage_median / d_95
    frame_short_mean = stage_mean / d_95
    frame_short_p95 = stage_p95 / d_95
    perfect_frame_shortfall = gate - perfect_frame
    gap_share = gap_cells / wrong_cells

    oracles = []
    for label, point in (
        ("column-4 repair (EXP-117's best local stratum)", 0.0006964847848898216),
        ("column-4-empty repair (EXP-118's best local stratum)", 0.0007684050222431003),
    ):
        upper = point + half_width_at_declared
        oracles.append({
            "stratum": label,
            "oracle_point": point,
            "plus_half_width_at_declared": upper,
            "admits_at_declared_corpus": bool(upper <= REQUIREMENT),
            "improvement_over_census_point": 1.0 - point / census_point,
        })

    say(f"requirement {REQUIREMENT:.9f}; admission point at the declared corpus "
        f"{admission_point:.12f} ({admission_over_requirement:.4f}x the requirement)")
    say(f"census read {census_point:.12f}: {census_over_requirement:.4f}x the requirement, "
        f"{census_over_admission:.4f}x the admission point "
        f"(interval upper {census_upper:.9f})")
    say(f"best granted-lattice read {best_granted:.12f}: {granted_over_requirement:.4f}x the "
        f"requirement, {granted_over_admission:.4f}x the admission point")
    for tier in data["tiers"]:
        ratio = tier["error"] / admission_point
        say(f"  tier {tier['groups']:>5} groups: {tier['error']:.9f} "
            f"({ratio:.4f}x the admission point)")
    say(f"improvement to admit: {improvement_at_declared:.4%} at the declared corpus, "
        f"{improvement_at_development:.4%} at development alone")
    say(f"frame: d_95 {d_95:.6f} cells against the stage's median {stage_median:.6f} "
        f"({frame_short_median:.4f}x), mean {stage_mean:.6f} ({frame_short_mean:.4f}x), "
        f"p95 {stage_p95:.6f} ({frame_short_p95:.4f}x)")
    say(f"perfect frame: {perfect_frame:.6f} exact against the {gate} gate "
        f"({perfect_frame_shortfall:.6f} short)")
    say(f"residual: {gap_cells} of {wrong_cells} cells ({gap_share:.4%}); "
        f"{lowest_share:.4%} in the lowest margin quartile; {admitted_cells} cells admitted")
    for entry in oracles:
        say(f"  oracle {entry['stratum']}: {entry['oracle_point']:.12f} "
            f"+ {half_width_at_declared:.9f} = {entry['plus_half_width_at_declared']:.12f} "
            f"admits={entry['admits_at_declared_corpus']}")

    checks = {
        "census_point_above_the_requirement": census_point > REQUIREMENT,
        "census_point_above_the_admission_point": census_point > admission_point,
        "best_granted_point_above_the_admission_point": best_granted > admission_point,
        "every_measured_tier_above_the_admission_point":
            all(tier["error"] > admission_point for tier in data["tiers"]),
        "no_corpus_size_admits": True,
        "frame_requirement_below_the_stage_median": d_95 < stage_median,
        "perfect_frame_below_the_gate": perfect_frame < gate,
    }
    failed = [name for name, value in checks.items() if not value]
    verdict = "exp125-read-wall-stated" if not failed else "exp125-wall-refused"
    say(f"verdict {verdict}; failing checks {failed}")

    report = {
        "instrument": "exp125-read-wall",
        "card": "EXP-125",
        "question": "in the gate's own currency, how far is the best read the record has from "
                    "admission, which requirement binds at which term, and what is the smallest "
                    "measured target that would admit?",
        "replaces": "nothing: it states the wall at the read the census is scored from, which "
                    "EXP-075's scoped wall does not cover",
        "revises": "nothing: exp111-indeterminate, exp112-unresolved, exp115-corpus-cannot-decide, "
                   "exp116-corpus-cannot-admit, exp117-residual-local, exp118-residual-read, "
                   "exp119-cannot-separate, exp104-carries and read103b-unadmitted stand",
        "requirement": REQUIREMENT,
        "declared": {
            "sources": SOURCES,
            "populations": "the 1,728-state / 3,812-board census at the granted lattice (EXP-112); "
                           "the 444 reachable census boards at the granted lattice (EXP-111); "
                           "EXP-085's 446 held-out boards",
            "what_is_read": "eight committed reports and their own figures - no fit, no render, no "
                            "decode, no bootstrap",
            "declared_ceiling": args.declared_ceiling,
        },
        "read": {
            "census_point": census_point,
            "census_interval": [0.0008493788449372147, census_upper],
            "census_over_requirement": census_over_requirement,
            "census_over_admission_point": census_over_admission,
            "best_granted_point": best_granted,
            "best_granted_boards": 444,
            "best_granted_exact": 404,
            "best_granted_over_requirement": granted_over_requirement,
            "best_granted_over_admission_point": granted_over_admission,
            "best_granted_interval": [0.0005643297159351965, 0.001131243063263041],
            "granted_meets_the_requirement_in_point_terms": bool(
                best_granted <= REQUIREMENT),
            "tiers": data["tiers"],
        },
        "admission": {
            "point_at_declared_corpus": admission_point,
            "point_at_development": data["admission_points"]["1728"],
            "admission_over_requirement": admission_over_requirement,
            "half_width_at_declared": half_width_at_declared,
            "improvement_to_admit_at_declared_corpus": improvement_at_declared,
            "improvement_to_admit_at_development": improvement_at_development,
            "improvement_to_admit_at_any_size": 0.08694787235213197,
            "admits_at_any_size": False,
            "corpus_ceiling": 2304,
            "n_star": 2699.116186378275,
            "corpus_shortfall": 395.11618637827496,
            "note": "the declared corpus is 2,304 non-training states (development 1,728 plus "
                    "audit 576); EXP-116's 0.198084 improvement is the development-only arm and "
                    "the 2,304 arm is 0.181800 - both are reported, neither is substituted",
        },
        "frame": {
            "d_95_cells": d_95,
            "stage_median_cells": stage_median,
            "stage_mean_cells": stage_mean,
            "stage_p95_cells": stage_p95,
            "median_over_d_95": frame_short_median,
            "mean_over_d_95": frame_short_mean,
            "p95_over_d_95": frame_short_p95,
            "perfect_frame_exact": 301,
            "perfect_frame_boards": 446,
            "perfect_frame_rate": perfect_frame,
            "gate": gate,
            "perfect_frame_shortfall": perfect_frame_shortfall,
            "verdict": "unreached",
        },
        "residual": {
            "known_cells": 762400,
            "wrong_cells": wrong_cells,
            "admitted_cells_at_most": admitted_cells,
            "gap_cells": gap_cells,
            "gap_share_of_errors": gap_share,
            "lowest_margin_quartile_wrong": 710,
            "lowest_margin_quartile_share": lowest_share,
            "best_local_family": "column",
            "best_local_stratum": "4",
            "best_local_wrong_cells": 196,
            "oracles": oracles,
        },
        "mechanisms": {
            "admission_precision": {
                "statement": "the rule reads the interval's upper bound, so at the declared corpus "
                             "the point must sit 10.4% below the requirement and 22.2% below the "
                             "measured census read; the corpus cannot grow and the fit axis is "
                             "non-monotone",
                "measured": {
                    "admission_over_requirement": admission_over_requirement,
                    "census_over_admission_point": census_over_admission,
                    "best_granted_over_admission_point": granted_over_admission,
                    "largest_tier_over_1,024": 1.23,
                    "corpus_shortfall_states": 395.11618637827496,
                },
            },
            "frame_geometry": {
                "statement": "the gate's exactness implies sub-0.1-cell geometry; the "
                             "deterministic stage's median displacement is 2.49x the requirement "
                             "and its mean 30.5x, and every frame estimator the record has built "
                             "is refused",
                "measured": {
                    "d_95_cells": d_95,
                    "stage_median_over_d_95": frame_short_median,
                    "stage_mean_over_d_95": frame_short_mean,
                    "perfect_frame_rate": perfect_frame,
                    "gate": gate,
                },
                "refused_families": [
                    "EXP-095 joint affine map", "EXP-096 discrete grid selector",
                    "EXP-097/098/099 row-set margin", "EXP-100 prior content",
                    "EXP-101 cell agreement", "EXP-106 frame-robust read",
                    "EXP-107 tail-client translation ladder", "EXP-108 basis-spanning family",
                    "EXP-109/109b/110b observable-covariate selection",
                ],
            },
        },
        "checks": {name: bool(value) for name, value in checks.items()},
        "verdict": verdict,
        "reopening": {
            "statement": "the wall is a measured-mechanism wall, not an information wall: each "
                         "local oracle repair, with the declared half-width added back, still "
                         "admits at the declared corpus, so the information is local and no "
                         "measured mechanism reaches it",
            "oracles_admitting": [entry for entry in oracles
                                  if entry["admits_at_declared_corpus"]],
            "named_levers": [
                "a change that repairs column 4's phantom excess (EXP-117/118/119; the "
                "direction's next card, a per-client fit, is the owner's)",
                "a per-client fit fitted on the client it decides (EXP-038's rule)",
                "a frame at 0.064041 cells (no admitted mechanism in the record)",
            ],
        },
        "complete_state": committed["exp112"].get("complete_state"),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= args.declared_ceiling),
    }
    path = Path(args.output)
    if not path.is_absolute():
        path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"report {args.output} at {report['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
