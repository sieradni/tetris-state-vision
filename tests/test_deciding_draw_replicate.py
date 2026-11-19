"""Every published M-series figure must equal what the committed per-case arrays recompute.

`docs/DECISION_AUDIT.md` row 14 says the registration numbers are decided on one deterministic
32-case draw. The replicate block in `docs/evidence/deciding-draw-replicate-r1/result.json` only
answers that if the artifact, its document and the plan agree with a fresh read of the nine
committed artifacts, so this guard rebuilds the whole result and compares it field by field. The
mutation test perturbs a stored interval and requires the comparison to name it.
"""

import copy
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import deciding_draw_replicate as replicate  # noqa: E402

EVIDENCE = ROOT / "docs/evidence/deciding-draw-replicate-r1/result.json"
DOC = ROOT / "docs/DECIDING_DRAW_REPLICATE.md"
PLAN = ROOT / "docs/PLAN.md"
AUDIT = ROOT / "docs/DECISION_AUDIT.md"
IGNORED = ("tree", "elapsed_seconds")


def walk(actual, expected, path="result"):
    """Numbers within 1e-9 relative, strings exactly; the path of the first difference is named."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            missing = sorted(set(expected) - set(actual or {}))
            extra = sorted(set(actual or {}) - set(expected))
            raise AssertionError(f"{path}: keys differ (missing {missing}, extra {extra})")
        for key in expected:
            walk(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError(f"{path}: list shape differs from the recomputation")
        for index, (left, right) in enumerate(zip(actual, expected)):
            walk(left, right, f"{path}[{index}]")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise AssertionError(f"{path}: {actual!r} != {expected!r}")
    elif actual != expected:
        raise AssertionError(f"{path}: {actual!r} != {expected!r}")


def trimmed(result):
    return {key: value for key, value in result.items() if key not in IGNORED}


class DecidingDrawBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stored = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        cls.result = replicate.build()

    def test_evidence_equals_recomputation(self):
        walk(trimmed(self.stored), trimmed(self.result))

    def test_every_published_figure_reproduces_from_committed_cases(self):
        for block in self.stored["blocks"]:
            self.assertLessEqual(abs(block["reproduced"] - block["published"]),
                                 replicate.REPRODUCTION_TOLERANCE_CELLS,
                                 f"{block['experiment']} {block['figure']}")
        self.assertTrue(self.stored["verdict"]["reproduced"])

    def test_published_values_are_the_artifact_verdict_values(self):
        published = {}
        for target in replicate.TARGETS:
            data = json.loads((ROOT / target["artifact"]).read_text(encoding="utf-8"))
            for suffix in ("mean", "p95"):
                figure = f"{target['prefix']}_{suffix}_cells"
                if figure in data["verdict"]:
                    published[(target["experiment"], figure)] = data["verdict"][figure]
        data = json.loads((ROOT / replicate.ALIASED["artifact"]).read_text(encoding="utf-8"))
        published[(replicate.ALIASED["experiment"], replicate.ALIASED["figure"])] = \
            data["verdict"][replicate.ALIASED["figure"]]
        self.assertEqual(len(published), len(self.stored["blocks"]))
        for block in self.stored["blocks"]:
            self.assertEqual(block["published"], published[(block["experiment"], block["figure"])],
                             f"{block['experiment']} {block['figure']}: not the committed value")

    def test_every_artifact_shares_one_case_list_and_draw(self):
        identities = set()
        draws = set()
        for target in replicate.TARGETS:
            data = json.loads((ROOT / target["artifact"]).read_text(encoding="utf-8"))
            identities.add(tuple(case["sample_id"] for case in data["cases"]))
            draws.add(tuple(data["population"]["draw_indices"]))
        self.assertEqual(len(identities), 1, "the artifacts do not share one case list")
        self.assertEqual(len(draws), 1, "the artifacts do not share one draw")
        self.assertEqual(len(next(iter(identities))), replicate.DRAW_CASES)
        self.assertEqual(list(next(iter(draws))), self.stored["population"]["draw_indices"])

    def test_three_independent_draws_with_composition(self):
        for block in self.stored["blocks"]:
            self.assertEqual(len(block["draws"]), replicate.DRAWS)
            for index, draw in enumerate(block["draws"]):
                self.assertEqual(draw["draw"], index)
                self.assertEqual(draw["seed"], replicate.DRAW_SEED + replicate.DRAW_STRIDE * index)
                self.assertEqual(len(draw["indices"]), block["cases"])
                self.assertTrue(all(0 <= pick < block["cases"] for pick in draw["indices"]))
                self.assertEqual(draw["indices"], sorted(draw["indices"]))
                self.assertEqual(draw["unique_cases"], len(set(draw["indices"])))
                for key in ("client", "archetype", "split"):
                    self.assertEqual(sum(draw["composition"][key].values()), block["cases"])

    def test_intervals_bracket_values(self):
        for block in self.stored["blocks"]:
            estimates = [block["full_population"], *block["draws"]]
            for estimate in estimates:
                low, high = estimate["ci95"]
                self.assertLessEqual(low, estimate["value"])
                self.assertLessEqual(estimate["value"], high)

    def test_the_crossing_list_is_recomputed(self):
        crossing = [f"{block['experiment']} {block['figure']}" for block in self.stored["blocks"]
                    if block["interval_crosses_bar"]]
        self.assertEqual(crossing, self.stored["verdict"]["intervals_crossing_bar"])
        self.assertEqual(len(crossing), 3)

    def test_percentile_matches_the_generator_implementation(self):
        from exp003_oracle_recovery import _percentile

        values = [0.0, 0.5, 1.25, 3.0, 10.0]
        for quantile in (0.0, 2.5, 50.0, 95.0, 100.0):
            self.assertAlmostEqual(replicate.percentile(values, quantile / 100.0),
                                   _percentile(values, quantile), places=12)

    def test_sources_are_the_committed_bytes(self):
        for relative, recorded in self.stored["sources"].items():
            self.assertEqual(recorded, replicate.digest(relative),
                             f"{relative} moved; re-issue the evidence before editing any figure")

    def test_a_tampered_interval_is_named(self):
        tampered = copy.deepcopy(self.stored)
        tampered["blocks"][0]["full_population"]["ci95"][1] += 0.5
        with self.assertRaises(AssertionError) as caught:
            walk(trimmed(tampered), trimmed(self.result))
        self.assertIn("blocks[0].full_population.ci95[1]", str(caught.exception))

    def test_the_document_quotes_the_block(self):
        text = DOC.read_text(encoding="utf-8")
        for token in ("0.183084", "0.275426", "0.697317", "1.276009", "1.314732",
                      "0.502252", "2.363637", "3.025", "45,969,408",
                      "deciding-draw-replicate-r1-job.json",
                      "docs/evidence/deciding-draw-replicate-r1/result.json",
                      "a81c55e"):
            self.assertIn(token, text, f"the document no longer states {token}")

    def test_plan_and_audit_mark_the_block(self):
        plan = PLAN.read_text(encoding="utf-8")
        start = plan.index("**0b**")
        end = plan.find("\n- **", start)
        section = plan[start:end if end > 0 else None]
        self.assertIn("DECIDING_DRAW_REPLICATE.md", section)
        audit = AUDIT.read_text(encoding="utf-8")
        row = next(line for line in audit.splitlines() if line.startswith("| 14 |"))
        self.assertIn("DECIDING_DRAW_REPLICATE.md", row)
        self.assertIn("269", row)


if __name__ == "__main__":
    unittest.main()
