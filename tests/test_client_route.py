"""The per-client route's arithmetic, recomputed from the committed EXP-110b report.

DIRECTION addendum fifty-nine closes the per-client product claim as an *implementable* route: the only arm
that holds every client (`P`, `2`/`15`/`43`) chooses its pitch pair on the same scored rows it is counted
against, and the three scored clients are the whole development pool, which shares no spec and no board
block with training. This module makes that arithmetic executable so neither half can drift:

- the scored clients are the development pool exactly, disjoint from training and audit;
- the identity column of the committed report reproduces the committed stage (`0`/`10`/`24`);
- the report's `P` really is the argmax over the per-pitch table on the scored rows;
- the margins the addendum states (over identity, best against second, and the shared boards) are its.
"""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import clients_v4 as clients  # noqa: E402
import holdout_v4 as holdout  # noqa: E402

REPORT = ROOT / "docs" / "exp110b-covariates-r1.json"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
REPORT_SHA256 = "9560a173e2ed49388e79f2462ea22c22149143a9c54ed3e6d4402632bce93dff"
CARD_COMMIT = "db27a1d"
SCORED = {"console_tv_v4", "mobile_dark_v4", "mobile_light_v4"}
STAGE = {"console_tv_v4": 0, "mobile_dark_v4": 10, "mobile_light_v4": 24}
# identity, both-axes, u-only, v-only - four pitch pairs at the stage's own origin.
PER_PITCH = {
    "console_tv_v4": {"identity": 0, "both-axes": 2, "u-only": 1, "v-only": 1},
    "mobile_dark_v4": {"identity": 10, "both-axes": 7, "u-only": 6, "v-only": 15},
    "mobile_light_v4": {"identity": 24, "both-axes": 43, "u-only": 33, "v-only": 26},
}
ORACLE = {"console_tv_v4": ("both-axes", 2), "mobile_dark_v4": ("v-only", 15),
          "mobile_light_v4": ("both-axes", 43)}
GAIN_OVER_IDENTITY = {"console_tv_v4": 2, "mobile_dark_v4": 5, "mobile_light_v4": 19}
BEST_OVER_SECOND = {"console_tv_v4": 1, "mobile_dark_v4": 5, "mobile_light_v4": 10}
SHARED_WITH_SECOND = {"console_tv_v4": 1, "mobile_dark_v4": 5, "mobile_light_v4": 15}


def report():
    return json.loads(REPORT.read_text(encoding="utf-8"))


def scored_rows():
    return [row for row in report()["boards"] if row["truth_supported"]]


def pitch_table():
    """Exact boards per client per pitch pair, at the family's first origin (the stage's own)."""
    data = report()
    names = data["declared"]["pitch_names"]
    width = len(data["declared"]["origins"])
    table = {}
    for client in sorted(SCORED):
        group = [row for row in scored_rows() if row["client"] == client]
        table[client] = {name: sum(1 for row in group if row["candidate_exact"][index * width])
                         for index, name in enumerate(names)}
    return table


class CensusTests(unittest.TestCase):
    def test_the_scored_clients_are_the_whole_development_pool(self):
        development = [client.name for client in clients.DEV_CLIENTS_V4]
        self.assertEqual(set(development), SCORED)
        self.assertEqual({row["client"] for row in scored_rows()}, SCORED)

    def test_no_scored_client_shares_a_training_or_audit_spec(self):
        training = {client.name for client in clients.TRAIN_CLIENTS_V4}
        audit = {client.name for client in clients.AUDIT_CLIENTS_V4}
        self.assertEqual(SCORED & training, set())
        self.assertEqual(SCORED & audit, set())
        self.assertEqual(training & {client.name for client in clients.DEV_CLIENTS_V4}, set())

    def test_the_development_board_block_is_disjoint_from_training(self):
        training_start, training_end = holdout.BOARD_BLOCKS["training"]
        development_start, development_end = holdout.BOARD_BLOCKS["development"]
        self.assertLessEqual(training_end, development_start)
        self.assertLessEqual(development_end, holdout.BOARD_BLOCKS["audit"][0])
        self.assertEqual(training_start, 0)


class ReportTests(unittest.TestCase):
    def test_the_report_is_the_one_the_addendum_cites(self):
        raw = REPORT.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), REPORT_SHA256)
        data = report()
        self.assertEqual(data["card"], "EXP-110b")
        self.assertEqual(data["card_commit"], CARD_COMMIT)
        self.assertEqual(len(scored_rows()), 444)

    def test_the_identity_column_reproduces_the_committed_stage(self):
        table = pitch_table()
        for client in SCORED:
            self.assertEqual(table[client]["identity"], STAGE[client], client)
            self.assertEqual(sum(1 for row in scored_rows()
                                 if row["client"] == client and row["c_stage_exact"]), STAGE[client])

    def test_the_per_pitch_table_is_the_committed_one(self):
        self.assertEqual(pitch_table(), PER_PITCH)

    def test_the_oracle_is_the_argmax_over_the_scored_rows(self):
        table = pitch_table()
        oracle = report()["oracle"]
        for client in SCORED:
            name, exact = max(table[client].items(), key=lambda item: item[1])
            self.assertEqual((oracle[client]["pitch"], oracle[client]["exact"]), (name, exact), client)
            self.assertEqual((name, exact), ORACLE[client], client)

    def test_the_margins_are_the_figures_the_addendum_states(self):
        table = pitch_table()
        for client in SCORED:
            ordered = sorted(table[client].values(), reverse=True)
            best, second = ordered[0], ordered[1]
            self.assertEqual(table[client][ORACLE[client][0]], best)
            self.assertEqual(best - STAGE[client], GAIN_OVER_IDENTITY[client], client)
            self.assertEqual(best - second, BEST_OVER_SECOND[client], client)
            group = [row for row in scored_rows() if row["client"] == client]
            width = len(report()["declared"]["origins"])
            names = report()["declared"]["pitch_names"]
            best_index = names.index(ORACLE[client][0])
            second_index = next(index for index, name in enumerate(names)
                                if index != best_index and table[client][name] == second)
            shared = sum(1 for row in group
                         if row["candidate_exact"][best_index * width]
                         and row["candidate_exact"][second_index * width])
            self.assertEqual(shared, SHARED_WITH_SECOND[client], client)

    def test_the_wrong_mobile_pair_regresses_against_the_committed_stage(self):
        table = pitch_table()
        self.assertLess(table["mobile_dark_v4"]["both-axes"], STAGE["mobile_dark_v4"])
        self.assertGreater(table["mobile_light_v4"]["both-axes"], STAGE["mobile_light_v4"])
        self.assertNotEqual(ORACLE["mobile_dark_v4"][0], ORACLE["mobile_light_v4"][0])


class AddendumTests(unittest.TestCase):
    def text(self):
        body = DIRECTION.read_text(encoding="utf-8")
        start = body.index("## Addendum fifty-nine")
        rest = body[start:]
        following = rest.find("\n## Addendum", 1)
        return rest[:following] if following != -1 else rest

    def test_the_addendum_states_the_close_and_its_arithmetic(self):
        text = self.text()
        self.assertIn(REPORT_SHA256, text)
        self.assertIn("selection-on-test", text)
        self.assertIn("no labelled training board", text)
        for client, (_, exact) in ORACLE.items():
            self.assertIn(f"| `{client}` |", text)
        self.assertIn("`2`/`15`/`43`", text)
        self.assertIn("`+2`/`+5`/`+19`", text)

    def test_the_addendum_names_the_pixel_side_signal_it_relies_on(self):
        text = self.text()
        for tag in ("EXP-039", "EXP-097", "EXP-100", "EXP-101", "EXP-110"):
            self.assertIn(tag, text)


if __name__ == "__main__":
    unittest.main()
