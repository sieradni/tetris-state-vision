"""EXP-110b's card and instrument: the full record-observable covariate set, bound to the committed records.

The control constants are recomputed from the committed EXP-106 report, the replication and continuity arms from
the committed EXP-109b report, and the separability table is pinned on synthetic groups so the defect that forced
the re-issue (V-328: a gap computed over 290 label entries instead of three clients) cannot recur silently.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import exp110_covariates as instrument  # noqa: E402
import exp109_selection as previous  # noqa: E402
import exp108_basis_span as family  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
CONTROL = ROOT / "docs" / "exp106-frame-robust-r1.json"
PREDECESSOR = ROOT / "docs" / "exp109b-selection-r1.json"
PER_PLACEMENT = 0.0817
DECLARED_WALL = 3300
DECLARED_PEAK_MIB = 3840


def section(text, start_marker):
    """One card's text: from its heading to the next card's heading, never to end of file (V-330)."""
    start = text.index(start_marker)
    rest = text[start + 1:]
    following = rest.find("\n## EXP-")
    return rest[:following] if following != -1 else rest


def card_text():
    return section(CARDS.read_text(encoding="utf-8"), "\n## EXP-110b")


def replaced_card_text():
    text = CARDS.read_text(encoding="utf-8")
    start = text.index("\n## EXP-110 -")
    return text[start:text.index("\n## EXP-110b")]


def control_rows():
    return [row for row in json.loads(CONTROL.read_text(encoding="utf-8"))["boards"]
            if row["truth_supported"]]


def predecessor():
    return json.loads(PREDECESSOR.read_text(encoding="utf-8"))


class CardTests(unittest.TestCase):
    def test_the_card_carries_every_required_field(self):
        card = card_text()
        for field in ("Question:", "Mechanism:", "Information:", "Generalization:", "Population:",
                      "Admission:", "Kill:", "Cost:", "Disk:", "Learning-path:",
                      "Rejected directions", "Expected outcome", "What it does not touch"):
            self.assertIn(field, card, field)

    def test_the_card_uses_the_record_field_syntax_with_a_numeric_kill(self):
        import re

        card = card_text()
        kill = re.search(r"- Kill:(.*)", card)
        self.assertIsNotNone(kill)
        self.assertRegex(kill.group(1), r"\d")
        for field in ("- Question:", "- Mechanism:", "- Population:", "- Admission:", "- Cost:",
                      "- Disk:"):
            self.assertIn(field, card, field)

    def test_the_card_names_the_committed_baseline_and_both_denominators(self):
        card = card_text()
        self.assertIn("`34`/`444`", card)
        self.assertIn("`300`/`444`", card)
        self.assertIn("`301`/`446`", card)
        self.assertIn("`446` rows", card)
        self.assertIn("`444` representable", card)
        # `301/444` may only appear where the erratum names it as wrong (V-324).
        self.assertIn("301/444` (V-324)", card)
        self.assertNotIn("`301`/`444`", card)

    def test_the_card_declares_the_family_the_bars_and_the_budget(self):
        card = card_text()
        self.assertIn("`36` declared placements", card)
        self.assertIn("`17,136`", card)
        self.assertIn("3,300", card)
        self.assertIn("3,840", card)
        for bar in ("`138`", "`14`", "`69`"):
            self.assertIn(bar, card, bar)

    def test_the_card_states_the_re_issue_and_its_cause(self):
        card = card_text()
        self.assertIn("Replaces EXP-110", card)
        self.assertIn("V-328", card)
        self.assertIn("separability", card)
        old = replaced_card_text()
        self.assertIn("## EXP-110 -", old)
        self.assertNotIn("EXP-110b", old)


class CovariateTests(unittest.TestCase):
    def test_the_covariate_set_is_the_mission_s_enumerated_families(self):
        self.assertEqual(instrument.COVARIATE_WIDTH, 26)
        self.assertEqual(len(instrument.GEOMETRY_NAMES), 11)
        self.assertEqual(len(instrument.SPREAD_NAMES), 6)
        self.assertEqual(len(instrument.COLOUR_NAMES), 9)
        for name in ("spread_u_cells", "spread_v_cells", "found_u_share", "found_v_share"):
            self.assertIn(name, instrument.COVARIATE_NAMES, name)
        for name in ("red", "green", "blue", "saturation", "hue_cos", "hue_sin"):
            self.assertIn(name, instrument.COVARIATE_NAMES, name)

    def test_the_covariate_arms_carry_the_candidate_parameters(self):
        rows = instrument.covariate_rows(np.zeros((3, instrument.COVARIATE_WIDTH)))
        self.assertEqual(rows.shape, (3, 36, 32))
        self.assertTrue(np.allclose(rows[0, :, instrument.COVARIATE_WIDTH],
                                    instrument.CANDIDATE_PARAMETERS[:, 0]))

    def test_the_covariate_sources_read_no_client_and_no_label(self):
        import re

        source = (ROOT / "scripts" / "exp110_covariates.py").read_text(encoding="utf-8")
        for name in ("def geometry(", "def keypoint_spread(", "def colour_statistics("):
            body = source[source.index(name):source.index("\ndef ", source.index(name) + 1)]
            code = re.sub(r'""".*?"""', "", body, flags=re.S)
            for forbidden in ("client", "record", "label", "truth"):
                self.assertNotIn(forbidden, code, f"{name}: {forbidden}")
        self.assertIn("def record_covariates(pixels, stage)", source)

    def test_the_family_is_the_same_family(self):
        self.assertEqual(instrument.CANDIDATES, previous.CANDIDATES)
        self.assertEqual(instrument.CANDIDATE_COUNT, 36)
        self.assertEqual(instrument.CANDIDATES, family.CANDIDATES)
        self.assertEqual(instrument.SELECT_GROUPS, previous.SELECT_GROUPS)
        self.assertEqual(instrument.SELECTOR_STEPS, previous.SELECTOR_STEPS)


class SeparabilityTests(unittest.TestCase):
    def matrix(self):
        rows, labels = [], []
        for client, value in (("mobile_dark_v4", 0.0), ("mobile_light_v4", 4.0),
                              ("console_tv_v4", 9.0)):
            for _ in range(20):
                rows.append([value, value * 2.0])
                labels.append(client)
        return np.asarray(rows), labels

    def test_the_gap_is_computed_over_the_distinct_clients(self):
        # V-328: the table grouped the per-board label list (60 entries) instead of the three clients, so the
        # `len(mobile) == 2` branch never ran and every gap printed `0.0`.
        matrix, labels = self.matrix()
        table = instrument.separability(matrix[:, :1], labels)
        gaps = {item["name"]: item["mobile_gap"] for item in table["gaps"]}
        self.assertEqual(len(labels), 60)
        self.assertGreater(gaps["width_k"], 1.0)
        self.assertTrue(table["by_client"]["width_k"]["mobile_dark_v4"]["mean"] <
                        table["by_client"]["width_k"]["mobile_light_v4"]["mean"])

    def test_an_identical_pair_has_no_gap(self):
        rows = [[1.0] for _ in range(10)] + [[1.0] for _ in range(10)]
        labels = ["mobile_dark_v4"] * 10 + ["mobile_light_v4"] * 10
        table = instrument.separability(np.asarray(rows), labels)
        self.assertEqual(table["gaps"][0]["mobile_gap"], 0.0)

    def test_the_admission_refuses_a_broken_table(self):
        source = (ROOT / "scripts" / "exp110_covariates.py").read_text(encoding="utf-8")
        self.assertIn('table_ok = any(item["mobile_gap"] > 0.0', source)
        self.assertIn("or not table_ok", source)


class ControlTests(unittest.TestCase):
    def test_the_control_constants_are_recomputed_from_the_committed_report(self):
        rows = json.loads(CONTROL.read_text(encoding="utf-8"))["boards"]
        reachable = control_rows()
        self.assertEqual(len(rows), instrument.CONTROL_BOARDS)
        self.assertEqual(len(reachable), instrument.CONTROL_REPRESENTABLE)
        self.assertEqual(sum(1 for row in reachable if row["c_exact"]), instrument.CONTROL_STAGE)
        self.assertEqual(sum(1 for row in reachable if row["c_granted_exact"]),
                         instrument.CONTROL_GRANTED_REPRESENTABLE)
        self.assertEqual(sum(1 for row in rows if row["c_granted_exact"]),
                         instrument.CONTROL_GRANTED)
        for client, (stage, granted) in instrument.CONTROL_BY_CLIENT.items():
            group = [row for row in reachable if row["client"] == client]
            self.assertEqual(sum(1 for row in group if row["c_exact"]), stage, client)
            self.assertEqual(sum(1 for row in group if row["c_granted_exact"]), granted, client)
        for client, count in instrument.CLIENT_ROWS.items():
            self.assertEqual(sum(1 for row in rows if row["client"] == client), count, client)
        for client, count in instrument.CLIENT_BOARDS.items():
            self.assertEqual(sum(1 for row in reachable if row["client"] == client), count, client)

    def test_the_arms_that_must_replicate_are_taken_from_the_predecessor_report(self):
        report = predecessor()
        for client, count in instrument.SELECTOR_REPLICATION.items():
            self.assertEqual(report["by_client"][client]["s_exact"], count, client)
        for client, count in instrument.GEOMETRY_STAGE.items():
            self.assertEqual(report["by_client"][client]["g_exact"], count, client)
        for client, count in instrument.ORACLE_STAGE.items():
            self.assertEqual(report["oracle"][client]["exact"], count, client)
        self.assertEqual(sum(instrument.SELECTOR_REPLICATION.values()),
                         report["sums"]["s"])
        self.assertEqual(sum(instrument.GEOMETRY_STAGE.values()), report["sums"]["g"])
        self.assertEqual(sum(instrument.ORACLE_STAGE.values()), report["sums"]["oracle"])

    def test_the_committed_stage_counts_are_the_baseline_the_card_names(self):
        rows = control_rows()
        for client, stage in instrument.COMMITTED_STAGE.items():
            self.assertEqual(sum(1 for row in rows
                                 if row["client"] == client and row["c_exact"]), stage, client)

    def test_the_sums_close(self):
        self.assertEqual(sum(instrument.CLIENT_BOARDS.values()), instrument.CONTROL_REPRESENTABLE)
        self.assertEqual(sum(instrument.CLIENT_ROWS.values()), instrument.CONTROL_BOARDS)
        self.assertEqual(sum(pair[0] for pair in instrument.CONTROL_BY_CLIENT.values()),
                         instrument.CONTROL_STAGE)
        self.assertEqual(sum(pair[1] for pair in instrument.CONTROL_BY_CLIENT.values()),
                         instrument.CONTROL_GRANTED_REPRESENTABLE)
        self.assertEqual(instrument.CONTROL_GRANTED,
                         instrument.CONTROL_GRANTED_REPRESENTABLE + 1)

    def test_the_admission_requires_both_denominators_and_every_sum(self):
        source = (ROOT / "scripts" / "exp110_covariates.py").read_text(encoding="utf-8")
        for key in ('"denominators"', '"stage_exact_all"', '"granted_exact_all"', '"sums"',
                    '"passed"'):
            self.assertIn(key, source, key)
        self.assertIn('"status": "scored" if control["passed"] else "void"', source)
        self.assertIn('verdict = "covariate-refusal"', source)


class LadderTests(unittest.TestCase):
    def test_the_bars_come_from_the_board_count(self):
        self.assertEqual(instrument.TAIL_BOARDS, 145)
        self.assertEqual(instrument.TAIL_GATE_BOARDS, 138)
        self.assertEqual(instrument.TAIL_MOVE_BOARDS, 14)
        self.assertEqual(instrument.TAIL_CARRY_BOARDS, 69)

    def test_the_verdict_ladder_is_the_declared_one(self):
        source = (ROOT / "scripts" / "exp110_covariates.py").read_text(encoding="utf-8")
        for verdict in ("covariate-refusal", "covariate-trades", "covariate-safe-inert",
                        "covariate-holds"):
            self.assertIn(f'verdict = "{verdict}"', source, verdict)

    def test_the_declared_budget_covers_the_declared_work(self):
        placements = instrument.CANDIDATE_COUNT * 444 + instrument.CANDIDATE_COUNT * 30
        self.assertEqual(placements, 36 * 474)
        self.assertLess(placements * PER_PLACEMENT + 900, DECLARED_WALL)
        self.assertLess(DECLARED_WALL, 3900)


class ReportTests(unittest.TestCase):
    def test_the_printed_figures_agree_with_the_predecessor_where_they_must(self):
        report = predecessor()
        self.assertEqual(report["control"]["sums"]["rows"], instrument.CONTROL_BOARDS)
        self.assertEqual(report["control"]["sums"]["representable"],
                         instrument.CONTROL_REPRESENTABLE)
        self.assertEqual(report["by_client"]["mobile_dark_v4"]["boards"],
                         instrument.CLIENT_BOARDS["mobile_dark_v4"])
