"""Every figure in the replicate block must equal what the committed bytes recompute.

`docs/PLAN.md` partial goal 0b asks that no published registration number be a single draw. The
block is only worth that claim if the artifact, its document and the plan agree with a fresh read
of the two committed per-case artifacts, so this guard rebuilds the whole result and compares it
field by field. The mutation test at the end perturbs a stored draw mean and requires the
comparison to raise naming the offending path, so the enforcement is demonstrated rather than
assumed.
"""

import copy
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import registration_replicate as replicate  # noqa: E402

EVIDENCE = ROOT / "docs/evidence/registration-replicate-r1/result.json"
DOC = ROOT / "docs/REGISTRATION_REPLICATE.md"
PLAN = ROOT / "docs/PLAN.md"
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


class ReplicateBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stored = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        cls.result = replicate.build()

    def test_evidence_equals_recomputation(self):
        walk(trimmed(self.stored), trimmed(self.result))

    def test_each_published_figure_reproduces_from_committed_cases(self):
        for block in self.stored["blocks"]:
            data = json.loads((ROOT / block["artifact"]).read_text(encoding="utf-8"))
            published = data
            for key in block["figure"].split("."):
                published = published[key]
            self.assertEqual(block["published"], published,
                             f"{block['name']}: the stored figure is not the committed one")
            self.assertLessEqual(abs(block["reproduced"] - published),
                                 replicate.REPRODUCTION_TOLERANCE_CELLS,
                                 f"{block['name']}: per-case bytes do not reproduce the figure")
            self.assertGreater(block["population"]["cases"], replicate.DRAW_CASES,
                               f"{block['name']}: population is not larger than a draw")
        self.assertTrue(self.stored["verdict"]["reproduced"])

    def test_three_independent_draws_of_thirty_two_distinct_cases(self):
        for block in self.stored["blocks"]:
            draws = block["draws"]
            self.assertEqual(len(draws), replicate.DRAWS)
            sets = []
            for index, draw in enumerate(draws):
                self.assertEqual(draw["draw"], index)
                self.assertEqual(draw["cases"], replicate.DRAW_CASES)
                self.assertEqual(len(set(draw["indices"])), replicate.DRAW_CASES,
                                 f"{block['name']} draw {index}: repeated case index")
                self.assertEqual(draw["indices"], sorted(draw["indices"]))
                self.assertTrue(all(0 <= pick < block["population"]["cases"]
                                    for pick in draw["indices"]))
                self.assertEqual(sum(draw["clients"].values()), replicate.DRAW_CASES)
                self.assertEqual(draw["largest_client_share"],
                                 max(draw["clients"].values()) / replicate.DRAW_CASES)
                sets.append(set(draw["indices"]))
            for left in range(len(sets)):
                for right in range(left + 1, len(sets)):
                    self.assertLess(len(sets[left] & sets[right]), replicate.DRAW_CASES,
                                    f"{block['name']}: two draws are the same sample")

    def test_intervals_bracket_every_estimate(self):
        for block in self.stored["blocks"]:
            estimates = [block["full_population"], block["replicate"]["pooled"], *block["draws"]]
            for estimate in estimates:
                low, high = estimate["ci95"]
                self.assertLessEqual(low, estimate["mean"])
                self.assertLessEqual(estimate["mean"], high)

    def test_no_draw_reaches_the_usability_bar(self):
        for block in self.stored["blocks"]:
            self.assertTrue(all(draw["ci95"][0] > replicate.USABILITY_BAR_CELLS
                                for draw in block["draws"]),
                            f"{block['name']}: a draw reaches the bar, the reading is stale")
            self.assertTrue(block["draw_cannot_reach_bar"])

    def test_sources_are_the_committed_bytes(self):
        for relative, recorded in self.stored["sources"].items():
            self.assertEqual(recorded, replicate.digest(relative),
                             f"{relative} moved; re-issue the evidence before editing any figure")

    def test_percentile_matches_the_ceiling(self):
        import registration_ceiling

        values = [0.0, 0.5, 1.25, 3.0, 10.0]
        for fraction in (0.0, 0.025, 0.5, 0.9, 0.975, 1.0):
            self.assertAlmostEqual(replicate.percentile(values, fraction),
                                   registration_ceiling.percentile(values, fraction), places=12)

    def test_a_tampered_figure_is_named(self):
        tampered = copy.deepcopy(self.stored)
        tampered["blocks"][0]["draws"][0]["mean"] += 0.5
        with self.assertRaises(AssertionError) as caught:
            walk(trimmed(tampered), trimmed(self.result))
        self.assertIn("blocks[0].draws[0].mean", str(caught.exception))

    def test_the_document_quotes_the_block(self):
        text = DOC.read_text(encoding="utf-8")
        for token in ("3.032107", "2.332689", "3.631908", "2.551889", "2.649108",
                      "2.774630", "2.103553", "2.120921", "2.763174", "3.296224",
                      "registration-replicate-r5-job.json",
                      "docs/evidence/registration-replicate-r1/result.json"):
            self.assertIn(token, text, f"the document no longer states {token}")

    def test_plan_marks_0b_done(self):
        text = PLAN.read_text(encoding="utf-8")
        start = text.index("**0b**")
        end = text.find("\n- **", start)
        section = text[start:end if end > 0 else None]
        self.assertIn("**done**", section)
        self.assertIn("REGISTRATION_REPLICATE.md", section)


if __name__ == "__main__":
    unittest.main()
