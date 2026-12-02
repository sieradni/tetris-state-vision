"""EXP-120 recheck: the fit-size axis is measured, and the largest tier is worse.

The EXP-116 record's lever line called the `2,048`-group fit "the one priced lever left". That tier
has already been scored at the same granted lattice, by EXP-104 (commit `4e73e6c`,
`runs/exp104-score-r3-job.json`, `passed`): `396` of `444` reachable boards at `0.001025` per-cell
error - worse than the `1,024`-group tier's `404` of `444` at `0.000833` (EXP-111) and worse than the
`512`-group tier's `398` of `444` at `0.000968` (EXP-103b), and `1.1768x` the `0.000870657`
requirement.

This instrument reads the three committed reports, asserts each read to its printed precision, and
states what the record must say: the tier's *census* read (the requirement's population) is
unmeasured, its granted-lattice read is measured and worse, and the measured curve is not monotone
toward admission. Nothing is refitted, rendered or decoded; every number is a committed report's own.

The verdict rule is fixed before the read is taken: `exp120-enlargement-worse` iff the largest
tier's granted-lattice error is above the `1,024` tier's and above the requirement while the
record's own admission point (EXP-116's `2,304`-state curve) sits below the `1,024` tier's census
read; `exp120-recheck-refused` otherwise, with the failing comparison named.
"""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENT = 0.000870657
SOURCES = {
    "512": "docs/exp103b-enlarged-fit-r1.json",
    "1,024": "docs/exp111-admission-r1.json",
    "2,048": "docs/exp104-enlarged-fit.json",
    "census": "docs/exp112-variance-r1.json",
    "admission": "docs/exp116-admission-reach-r1.json",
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
            where = " -> ".join(keys) if isinstance(keys, tuple) else str(keys)
            raise SystemExit(f"refusing: {label} does not carry {where}; keys here: "
                             f"{sorted(node) if isinstance(node, dict) else type(node).__name__}")
        node = node[key]
    return node


def assert_equal(actual, expected, label):
    if actual != expected:
        raise SystemExit(f"refusing: {label} reads {actual!r}, the committed report says {expected!r}")


def read_tiers(reports):
    """The three committed granted-lattice reads, each asserted against its own report."""
    small = reports["512"]
    assert_equal(find(small, ("declared", "fit_groups"), "EXP-103b"), 512, "EXP-103b fit groups")
    assert_equal(find(small, ("declared", "reachable_boards"), "EXP-103b"), 444,
                 "EXP-103b reachable boards")
    assert_equal(find(small, ("decision", "total"), "EXP-103b"), 398, "EXP-103b exact boards")
    assert_equal(find(small, ("decision", "error"), "EXP-103b"), 0.000968, "EXP-103b per-cell error")

    middle = reports["1,024"]
    assert_equal(find(middle, ("declared", "fit_groups"), "EXP-111"), 1024, "EXP-111 fit groups")
    assert_equal(find(middle, ("census", "boards"), "EXP-111"), 444, "EXP-111 census boards")
    assert_equal(find(middle, ("census", "decoded_exact"), "EXP-111"), 404, "EXP-111 exact boards")
    assert_equal(find(middle, ("census", "error"), "EXP-111"),
                 0.0008333333333333334, "EXP-111 per-cell error")

    large = reports["2,048"]
    assert_equal(find(large, ("declared", "fit_groups"), "EXP-104"), 2048, "EXP-104 fit groups")
    assert_equal(find(large, ("census", "decode", "boards"), "EXP-104"), 444,
                 "EXP-104 census boards")
    assert_equal(find(large, ("census", "decode", "exact_boards"), "EXP-104"), 396,
                 "EXP-104 exact boards")
    assert_equal(find(large, ("census", "decode", "error"), "EXP-104"), 0.001025,
                 "EXP-104 per-cell error")
    return [
        {"groups": 512, "exact": 398, "boards": 444, "error": 0.000968,
         "source": SOURCES["512"], "card": "EXP-103b"},
        {"groups": 1024, "exact": 404, "boards": 444, "error": 0.0008333333333333334,
         "source": SOURCES["1,024"], "card": "EXP-111"},
        {"groups": 2048, "exact": 396, "boards": 444, "error": 0.001025,
         "source": SOURCES["2,048"], "card": "EXP-104"},
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--declared-ceiling", type=int, default=300)
    args = parser.parse_args()
    started = time.monotonic()

    reports = {name: load(path) for name, path in SOURCES.items()}
    tiers = read_tiers(reports)
    small, middle, large = tiers

    census_point = find(reports["census"], ("decision", "point"), "EXP-112")
    assert_equal(census_point, 0.0009535676810073452, "EXP-112 census point")
    assert_equal(find(reports["census"], ("decision", "requirement"), "EXP-112"), REQUIREMENT,
                 "EXP-112 requirement")

    curve = find(reports["admission"], ("curve",), "EXP-116")
    declared = find(reports["admission"], ("corpus", "non_training"), "EXP-116")
    admits = find(reports["admission"], ("admits_at",), "EXP-116")
    assert_equal(declared, 2304, "EXP-116 declared non-training corpus")
    if admits != []:
        raise SystemExit(f"refusing: EXP-116's report admits at {admits}, so this recheck's premise "
                         "about the wall is not this report's")
    sized = [entry for entry in curve if entry.get("draws") == 2304]
    if len(sized) != 1:
        raise SystemExit("refusing: EXP-116's curve does not carry exactly one 2,304-state row")
    admission_point = sized[0]["admission_requires_point_at_most"]

    largest_over_middle = large["error"] / middle["error"]
    largest_over_small = large["error"] / small["error"]
    largest_over_requirement = large["error"] / REQUIREMENT
    small_over_requirement = small["error"] / REQUIREMENT
    middle_over_requirement = middle["error"] / REQUIREMENT
    census_over_granted = census_point / middle["error"]
    admission_over_census = admission_point / census_point
    reversal = largest_over_middle / admission_over_census

    say(f"tiers at the granted lattice ({middle['boards']} reachable boards):")
    for tier in tiers:
        say(f"  {tier['groups']:>5} groups: {tier['exact']} of {tier['boards']} exact, "
            f"error {tier['error']:.9f} ({tier['error'] / REQUIREMENT:.4f}x the requirement)")
    say(f"largest tier over the 1,024 tier: {largest_over_middle:.4f}x; "
        f"over the 512 tier: {largest_over_small:.4f}x")
    say(f"census read of the 1,024 tier: {census_point:.12f} "
        f"({census_over_granted:.4f}x its granted-lattice read)")
    say(f"admission point at {declared} states: {admission_point:.12f} "
        f"({admission_over_census:.4f}x the census read); reversal needed: {reversal:.4f}x")

    checks = {
        "512_is_the_committed_report": small["error"] == 0.000968 and small["exact"] == 398,
        "1,024_is_the_committed_report": middle["error"] == 0.0008333333333333334
        and middle["exact"] == 404,
        "2,048_is_the_committed_report": large["error"] == 0.001025 and large["exact"] == 396,
        "largest_is_worse_than_1,024": large["error"] > middle["error"],
        "largest_is_worse_than_512": large["error"] > small["error"],
        "largest_is_above_the_requirement": large["error"] > REQUIREMENT,
        "admission_point_is_below_the_census_read": admission_point < census_point,
        "exp116_admits_nowhere": admits == [],
    }
    verdict = ("exp120-enlargement-worse" if all(checks.values()) else "exp120-recheck-refused")
    say(f"verdict {verdict}; failing checks "
        f"{[name for name, value in checks.items() if not value]}")

    report = {
        "instrument": "exp120-lever-recheck",
        "card": None,
        "question": "did the EXP-116 record name a fit-size tier that is still a lever, or one that "
                    "has already been measured as worse?",
        "replaces": "nothing: no measurement is run by this pass",
        "revises": "nothing: exp116-corpus-cannot-admit, exp104-carries, exp111-indeterminate, "
                   "read103b-unadmitted and exp112-unresolved stand as written",
        "requirement": REQUIREMENT,
        "declared": {
            "sources": SOURCES,
            "populations": "the granted lattice, 444 reachable boards, one decoder (EXP-082's "
                           "committed exact support decode); the census read is the 1,728-state, "
                           "3,812-board population of EXP-112",
            "what_is_read": "three committed per-cell errors and their board counts - no fit, no "
                            "decode, no render, no bootstrap",
            "declared_ceiling": args.declared_ceiling,
        },
        "tiers": tiers,
        "identity": {
            "largest_over_1,024": largest_over_middle,
            "largest_over_512": largest_over_small,
            "largest_over_requirement": largest_over_requirement,
            "512_over_requirement": small_over_requirement,
            "1,024_over_requirement": middle_over_requirement,
            "census_over_granted_at_1,024": census_over_granted,
            "admission_point_at_declared_corpus": admission_point,
            "admission_point_over_census_read": admission_over_census,
            "reversal_the_largest_tier_would_need": reversal,
            "reversal_note": "labelled projection, never a measurement: it applies the 2,048 tier's "
                             "measured granted-lattice ratio to the 1,024 tier's census read, and no "
                             "census read of the 2,048 tier exists",
        },
        "checks": {name: bool(value) for name, value in checks.items()},
        "verdict": verdict,
        "correction": {
            "what_the_record_said": "the record's lever line named the 2,048-group tier as 'the one "
                                    "priced lever left' (2,048 groups, 3,066 s), listing only the "
                                    "1,024-group fit among the measured-and-closed read-side levers",
            "what_is_measured": "the same tier was scored at the same granted lattice by EXP-104: "
                                "396 of 444 at 0.001025, 1.230x the 1,024 tier's 0.000833 there and "
                                "1.1768x the requirement, and worse than the 512 tier's 0.000968",
            "what_is_unmeasured": "the tier's census read on the 1,728-state, 3,812-board population; "
                                  "the 3,066 s price buys that number, not a new size",
            "what_the_record_must_say": "the census read alone is unmeasured, the granted-lattice "
                                        "read is measured and worse, and the measured curve "
                                        "0.000968 -> 0.000833 -> 0.001025 is not monotone toward "
                                        "admission",
            "defect": "V-340",
        },
        "complete_state": reports["admission"].get("complete_state"),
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
