"""The smallest effect a deciding population can resolve.

A card can pre-register a bar that its population cannot decide. The run then
misses the bar, and the record refuses a lever that may be real: an arm that
reads `+0.018586` against a `0.020` floor and a population that can only resolve
`0.031` has not measured the lever, it has measured the population.

This instrument answers one question before a run, from numbers a committed
receipt already holds: what is the smallest paired effect this population
resolves at the declared power? It fits nothing, renders nothing, reads no label
and opens no image.

Two modes:

* measure - ``--differences FILE`` reads per-case paired differences and returns
  the population's minimum detectable effect (``MDE``) beside its spread;
* plan - ``--sd FLOAT --bar FLOAT`` prices the cases a bar would need at that
  spread, so a card can state a population it can afford before it declares a
  bar.

Input is JSON, in either shape::

    {"population": "120 held-out boards", "cases": [{"id": "b1", "delta": 0.04}, ...]}
    {"population": "3 clients", "cases": [{"id": "b1", "cluster": "c1", "delta": 0.04}, ...]}

``delta`` is one paired difference, always in the claim's own unit and sign, so
an arm minus its control is positive when the arm is better. ``cluster`` is
optional; when it is present the effect is the unweighted mean of cluster means
and the spread is taken between clusters, which is the clustered interval the
record quotes when boards share a client.

Declared arithmetic, no tuning: ``SE = sd / sqrt(n)``, ``df = n - 1`` and
``MDE = (t(1 - alpha/2, df) + t(power, df)) * SE``. A bar is *resolvable* only
when it is strictly above the MDE. Student-t quantiles are computed from the
regularized incomplete beta, not from a normal approximation, because the
deciding populations here are small and the normal form is optimistic exactly
where it matters.

Exit status: ``0`` measured or planned, ``2`` input refused, ``3`` a bar below
the population's resolution.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

FORMAT = "tetris-vision-power-check/1"
FLOOR = 0.020  # The programme's own claim floor (AGENTS.md); reported, never applied.


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (Lentz, as in Numerical Recipes)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        step = d * c
        h *= step
        if abs(step - 1.0) < 3e-14:
            return h
    raise ArithmeticError("incomplete beta did not converge")


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    """P(T <= t) for a Student-t with ``df`` degrees of freedom."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    tail = 0.5 * _betai(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_quantile(p: float, df: float) -> float:
    """The t value with ``P(T <= t) = p``, by bisection on the exact CDF."""
    if not 0.0 < p < 1.0:
        raise ValueError("a probability must sit strictly inside 0 and 1")
    if p == 0.5:
        return 0.0
    low, high = -1e4, 1e4
    for _ in range(200):
        mid = 0.5 * (low + high)
        if student_t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
        if high - low < 1e-12:
            break
    return 0.5 * (low + high)


def _cases(document) -> list:
    if not isinstance(document, dict):
        raise ValueError("input must be a JSON object")
    cases = document.get("cases")
    if not isinstance(cases, list) or len(cases) < 2:
        raise ValueError("at least two cases are required")
    out = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"case {index} is not an object")
        delta = case.get("delta")
        if isinstance(delta, bool) or not isinstance(delta, (int, float)):
            raise ValueError(f"case {index} has no numeric delta")
        if not math.isfinite(float(delta)):
            raise ValueError(f"case {index} has a non-finite delta")
        cluster = case.get("cluster")
        if cluster is not None and not isinstance(cluster, str):
            raise ValueError(f"case {index} has a non-string cluster")
        out.append((str(case.get("id", index)), cluster, float(delta)))
    return out


def _effect(values, clusters):
    """The effect, its spread and its degrees of freedom, paired or clustered."""
    if clusters is None:
        n = len(values)
        mean = statistics.fmean(values)
        sd = statistics.stdev(values) if n > 1 else 0.0
        return mean, sd, n, n - 1, n
    groups = {}
    for value, cluster in zip(values, clusters):
        groups.setdefault(cluster, []).append(value)
    means = [statistics.fmean(group) for group in groups.values()]
    m = len(means)
    mean = statistics.fmean(means)
    sd = statistics.stdev(means) if m > 1 else 0.0
    return mean, sd, m, m - 1, m


def measure(values, clusters=None, *, alpha=0.05, power=0.8, bar=None):
    """The population's minimum detectable effect, and whether a bar clears it."""
    if len(values) < 2:
        raise ValueError("at least two cases are required")
    if not 0.0 < alpha < 1.0 or not 0.0 < power < 1.0:
        raise ValueError("alpha and power must sit strictly inside 0 and 1")
    mean, sd, n, df, units = _effect(values, clusters)
    se = sd / math.sqrt(n) if n > 0 else float("inf")
    critical = t_quantile(1.0 - alpha / 2.0, df) + t_quantile(power, df)
    mde = critical * se
    report = {
        "format": FORMAT,
        "unit": "cluster" if clusters is not None else "case",
        "units": units,
        "cases": len(values),
        "mean": mean,
        "sd": sd,
        "se": se,
        "df": df,
        "alpha": alpha,
        "power": power,
        "critical": critical,
        "mde": mde,
        "claim_floor": FLOOR,
    }
    if bar is not None:
        report["bar"] = bar
        report["resolvable"] = bool(bar > mde)
        report["verdict"] = "resolvable" if bar > mde else "below-resolution"
    return report


def required_cases(sd, bar, *, alpha=0.05, power=0.8):
    """The cases a bar needs at that spread, from the same declared arithmetic."""
    if sd < 0:
        raise ValueError("a spread cannot be negative")
    if bar <= 0:
        raise ValueError("a bar must be positive")
    if sd == 0:
        return 2
    # The t critical value depends on df, so solve for the smallest n that closes.
    for n in range(2, 10_000_001):
        df = n - 1
        critical = t_quantile(1.0 - alpha / 2.0, df) + t_quantile(power, df)
        if critical * sd / math.sqrt(n) <= bar:
            return n
    raise ArithmeticError("no sample size under ten million resolves that bar")


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The smallest effect a population can resolve.")
    parser.add_argument("--differences", type=Path, help="JSON with per-case paired differences")
    parser.add_argument("--sd", type=float, help="a spread, for the plan mode")
    parser.add_argument("--bar", type=float, help="the effect a card would claim")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.8)
    parser.add_argument("--json", type=Path, help="write the report here as well")
    args = parser.parse_args(argv)

    try:
        if args.differences is not None:
            document = json.loads(args.differences.read_text(encoding="utf-8"))
            cases = _cases(document)
            report = measure([case[2] for case in cases],
                             [case[1] for case in cases] if cases[0][1] is not None else None,
                             alpha=args.alpha, power=args.power, bar=args.bar)
            report["population"] = document.get("population")
        elif args.sd is not None and args.bar is not None:
            report = {
                "format": FORMAT,
                "mode": "plan",
                "sd": args.sd,
                "bar": args.bar,
                "alpha": args.alpha,
                "power": args.power,
                "required_cases": required_cases(args.sd, args.bar,
                                                 alpha=args.alpha, power=args.power),
                "claim_floor": FLOOR,
            }
        else:
            parser.error("give --differences, or both --sd and --bar")
            return 2
    except (OSError, ValueError, ArithmeticError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2

    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json is not None:
        args.json.write_text(text + "\n", encoding="utf-8")
    if report.get("verdict") == "below-resolution":
        print(f"refused: the bar {report['bar']:.6f} is below this population's "
              f"resolvability {report['mde']:.6f}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
