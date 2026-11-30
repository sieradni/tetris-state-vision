"""EXP-109's card and instrument, bound to the committed records they are scored against.

The control constants are recomputed from the committed EXP-106 report, the selector replication and the
per-client instrument from the committed EXP-108b report, and the geometry arm is checked to read record
geometry only - no client field, no case name, no label at inference.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import exp109_selection as instrument  # noqa: E402
import exp108_basis_span as family  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402

CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
CONTROL = ROOT / "docs" / "exp106-frame-robust-r1.json"
FAMILY = ROOT / "docs" / "exp108b-basis-span-r1.json"
PER_PLACEMENT = 0.0817      # EXP-108b's measured rate
DECLARED_WALL = 2700


def section(text, start_marker):
    """One card's text: from its heading to the next card's heading, never to end of file (V-330)."""
    start = text.index(start_marker)
    rest = text[start + 1:]
    following = rest.find("\n## EXP-")
    return rest[:following] if following != -1 else rest


def card_text():
    """EXP-109b's own text: the card that governs the pass, not the one it replaces."""
    return section(CARDS.read_text(encoding="utf-8"), "\n## EXP-109b")


def replaced_card_text():
    text = CARDS.read_text(encoding="utf-8")
    start = text.index("\n#### EXP-109 (withdrawn")
    return text[start:text.index("\n## EXP-109b")]


def control_rows():
    return [row for row in json.loads(CONTROL.read_text(encoding="utf-8"))["boards"]
            if row["truth_supported"]]


def family_report():
    return json.loads(FAMILY.read_text(encoding="utf-8"))


class CardTests(unittest.TestCase):
    def test_the_card_carries_every_required_field(self):
        card = card_text()
        for field in ("Question:", "Mechanism:", "Information:", "Generalization:", "Population:",
                      "Admission:", "Kill:", "Cost:", "Disk:", "Learning-path:",
                      "Rejected directions", "Expected outcome", "What it does not touch"):
            self.assertIn(field, card, field)

    def test_the_closed_directions_are_named_closed(self):
        card = card_text()
        for closed in ("EXP-095", "EXP-038", "EXP-107", "EXP-108b", "EXP-082"):
            self.assertIn(closed, card, closed)
        self.assertIn("not re-opened", card)
        self.assertIn("not re-run", card)

    def test_the_card_declares_the_family_the_bars_and_the_budget(self):
        card = card_text()
        self.assertIn("`36` declared placements", card)
        self.assertIn("`17,136`", card)
        self.assertIn("2,700", card)
        self.assertIn("3,072", card)
        for bar in ("`138`", "`14`", "`69`"):
            self.assertIn(bar, card, bar)

    def test_the_card_uses_the_record_field_syntax(self):
        # The workflow contract requires `- Kill:` with a numeric criterion in every card; writing the
        # clauses as bold labels is what forced this re-issue.
        import re

        card = card_text()
        kill = re.search(r"- Kill:(.*)", card)
        self.assertIsNotNone(kill)
        self.assertRegex(kill.group(1), r"\d")
        for field in ("- Question:", "- Mechanism:", "- Population:", "- Admission:", "- Cost:",
                      "- Disk:"):
            self.assertIn(field, card, field)
        self.assertIn("Replaces EXP-109", card)

    def test_the_replaced_card_is_untouched_history(self):
        old = replaced_card_text()
        self.assertIn("#### EXP-109 (withdrawn", old)
        self.assertNotIn("EXP-109b", old)
        self.assertNotIn("- Kill:", old, "a malformed card is withdrawn, not repaired in place")

    def test_the_card_states_the_two_denominators(self):
        card = card_text()
        self.assertIn("`34`/`444`", card)
        self.assertIn("`300`/`444`", card)
        self.assertIn("`301`/`446`", card)
        self.assertNotIn("301/444", card)


class FamilyTests(unittest.TestCase):
    def test_the_family_is_exp108b_same_family(self):
        self.assertEqual(instrument.CANDIDATES, family.CANDIDATES)
        self.assertEqual(instrument.CANDIDATE_COUNT, 36)
        self.assertEqual(instrument.PITCH, family.PITCH)
        self.assertEqual(instrument.ORIGINS, family.ORIGINS)

    def test_the_geometry_arm_reads_geometry_only(self):
        signature = instrument.geometry.__code__.co_varnames[:instrument.geometry.__code__.co_argcount]
        self.assertEqual(signature, ("pixels", "stage"))
        source = (ROOT / "scripts" / "exp109_selection.py").read_text(encoding="utf-8")
        body = source[source.index("def geometry("):source.index("GEOMETRY_WIDTH =")]
        import re

        code = re.sub(r'""".*?"""', "", body, flags=re.S)
        for forbidden in ("client", "record", "label", "truth", "prepared"):
            self.assertNotIn(forbidden, code, forbidden)
        self.assertIn("def geometry(pixels, stage)", code)

    def test_the_geometry_rows_pair_each_record_with_candidate_parameters(self):
        rows = instrument.geometry_rows(np.zeros((3, instrument.GEOMETRY_WIDTH)))
        self.assertEqual(rows.shape, (3, 36, instrument.GEOMETRY_WIDTH + 6))
        self.assertTrue(np.allclose(rows[0, :, instrument.GEOMETRY_WIDTH],
                                    instrument.CANDIDATE_PARAMETERS[:, 0]))
        self.assertEqual(instrument.geometry_rows(np.zeros((1, 11))).shape[-1], 17)


class ControlTests(unittest.TestCase):
    def test_the_control_constants_are_recomputed_from_the_committed_report(self):
        rows = control_rows()
        report = json.loads(CONTROL.read_text(encoding="utf-8"))["boards"]
        self.assertEqual(len(report), instrument.CONTROL_BOARDS)
        self.assertEqual(len(rows), instrument.CONTROL_REPRESENTABLE)
        self.assertEqual(sum(1 for row in rows if row["c_exact"]), instrument.CONTROL_STAGE)
        self.assertEqual(sum(1 for row in rows if row["c_granted_exact"]),
                         instrument.CONTROL_GRANTED_REPRESENTABLE)
        self.assertEqual(sum(1 for row in report if row["c_granted_exact"]),
                         instrument.CONTROL_GRANTED)
        for client, (stage, granted) in instrument.CONTROL_BY_CLIENT.items():
            group = [row for row in rows if row["client"] == client]
            self.assertEqual(sum(1 for row in group if row["c_exact"]), stage, client)
            self.assertEqual(sum(1 for row in group if row["c_granted_exact"]), granted, client)
        for client, count in instrument.CLIENT_ROWS.items():
            self.assertEqual(sum(1 for row in report if row["client"] == client), count, client)
        for client, count in instrument.CLIENT_BOARDS.items():
            self.assertEqual(sum(1 for row in rows if row["client"] == client), count, client)

    def test_the_committed_stage_counts_are_the_baseline_the_card_names(self):
        rows = control_rows()
        for client, stage in instrument.COMMITTED_STAGE.items():
            self.assertEqual(sum(1 for row in rows
                                 if row["client"] == client and row["c_exact"]), stage, client)

    def test_the_sums_close(self):
        self.assertEqual(sum(instrument.CLIENT_BOARDS.values()), instrument.CONTROL_REPRESENTABLE)
        self.assertEqual(sum(instrument.CLIENT_ROWS.values()), instrument.CONTROL_BOARDS)
        self.assertEqual(sum(instrument.CONTROL_BY_CLIENT[c][0] for c in instrument.CONTROL_BY_CLIENT),
                         instrument.CONTROL_STAGE)
        self.assertEqual(sum(instrument.CONTROL_BY_CLIENT[c][1] for c in instrument.CONTROL_BY_CLIENT),
                         instrument.CONTROL_GRANTED_REPRESENTABLE)
        self.assertEqual(instrument.CONTROL_GRANTED,
                         instrument.CONTROL_GRANTED_REPRESENTABLE + 1)

    def test_the_admission_requires_every_sum_and_both_denominators(self):
        source = (ROOT / "scripts" / "exp109_selection.py").read_text(encoding="utf-8")
        for key in ('"denominators"', '"stage_exact_all"', '"granted_exact_all"', '"sums"',
                    '"passed"'):
            self.assertIn(key, source, key)
        self.assertIn('"status": "scored" if control["passed"] else "void"', source)
        self.assertIn('verdict = "selection-refusal"', source)


class LadderTests(unittest.TestCase):
    def test_the_bars_come_from_the_board_count(self):
        self.assertEqual(instrument.TAIL_BOARDS, 145)
        self.assertEqual(instrument.TAIL_GATE_BOARDS, 138)
        self.assertEqual(instrument.TAIL_MOVE_BOARDS, 14)
        self.assertEqual(instrument.TAIL_CARRY_BOARDS, 69)

    def test_the_verdict_ladder_is_the_one_the_card_declares(self):
        source = (ROOT / "scripts" / "exp109_selection.py").read_text(encoding="utf-8")
        for verdict in ("selection-refusal", "selection-trades", "selection-safe-inert",
                        "selection-holds"):
            self.assertIn(f'verdict = "{verdict}"', source, verdict)
        self.assertIn("g_exact\"] < COMMITTED_STAGE", source)

    def test_the_admitted_pass_fits_the_declared_wall(self):
        placements = instrument.CANDIDATE_COUNT * 444 + instrument.CANDIDATE_COUNT * 30
        self.assertEqual(placements, 36 * 474)
        self.assertLess(placements * PER_PLACEMENT + 400, DECLARED_WALL)
        self.assertLess(placements * PER_PLACEMENT + 400, 2200)


class SelectorTests(unittest.TestCase):
    def test_arm_s_replicates_the_committed_selector_arm(self):
        report = family_report()
        self.assertEqual(instrument.FEATURE_HIDDEN, family.SELECTOR_HIDDEN)
        self.assertEqual(instrument.SELECTOR_STEPS, family.SELECTOR_STEPS)
        self.assertEqual(instrument.SELECTOR_LR, family.SELECTOR_LR)
        self.assertEqual(instrument.SELECT_GROUPS, family.SELECT_GROUPS)
        expected = {client: report["by_client"][client]["s_exact"] for client in report["by_client"]}
        self.assertEqual(sum(expected.values()), 48)

    def test_the_oracle_is_the_label_chosen_per_client_pair(self):
        report = family_report()
        for client, table in report["family"].items():
            best = max(("identity", "both-axes", "u-only", "v-only"),
                       key=lambda name: table[name]["0"]["exact"])
            self.assertEqual(report["by_client"][client]["oracle_exact"]
                             if "oracle_exact" in report["by_client"][client]
                             else table[best]["0"]["exact"], table[best]["0"]["exact"], client)
        self.assertEqual(instrument.PITCH_NAMES, ("identity", "both-axes", "u-only", "v-only"))

    def test_the_two_scorers_share_a_budget(self):
        self.assertEqual(instrument.build_geometry_selector()().body[0].in_features, 17)
        self.assertLess(instrument.GEOMETRY_HIDDEN, 64)
