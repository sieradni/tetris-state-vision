"""The recorded frame-order limitation, pinned so a later summary cannot drop it (EXP-136).

EXP-135 left a contradiction (the exact frame is the best arm by median board F1 and the worst by
mean) and EXP-136 resolved it: the split is the arithmetic of a bimodal board population, and the
collapse is the flat interior a grid-less client puts under a correctly-placed cell. The result is a
refusal of cross-frame monotonicity, and these tests make that refusal executable - a quiet change to
the figures or to the recorded rule fails here instead of reaching a summary.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENT = ROOT / "docs/exp136-fourwide-mechanism.json"
BASELINE = ROOT / "docs/exp135-head-at-frame.json"
CARDS = ROOT / "docs/EXPERIMENT_CARDS.md"
ARMS = ("own", "corrected", "truth")


def load(path):
    if not path.is_file():
        raise unittest.SkipTest(f"{path.name} is not committed yet")
    return json.loads(path.read_text(encoding="utf-8"))


class AdmissionTests(unittest.TestCase):
    def test_the_mechanism_reads_the_population_it_claims(self):
        report = load(MEASUREMENT)
        self.assertEqual(report["admission"]["boards"], 120)
        self.assertTrue(report["admission"]["held_out_only"])
        self.assertTrue(report["admission"]["reproduced_exp135_baseline"])
        self.assertLessEqual(report["admission"]["max_absolute_difference"], 1e-9)
        self.assertEqual(report["admission"]["compared"], 360)


class FlatInteriorTests(unittest.TestCase):
    """The three bars the card fixed before its run, read back from the run's own medians."""

    def setUp(self):
        self.clients = load(MEASUREMENT)["clients"]

    def ratio(self, client, arm="truth"):
        entry = self.clients[client][arm]
        return entry["interior_std_occupied_mean"]/entry["interior_std_empty_mean"]

    def test_the_collapsing_client_has_no_interior_structure(self):
        self.assertLess(self.ratio("realmatch_fourwide"), 1.25)

    def test_the_readable_clients_carry_structure_at_the_same_frame(self):
        for client in ("realmatch_fourtris", "realmatch_blueprint"):
            self.assertGreaterEqual(self.ratio(client), 3.0, client)

    def test_the_head_ranking_follows_the_structure_it_is_handed(self):
        self.assertLess(self.clients["realmatch_fourwide"]["truth"]["logit_auroc_median"], 0.75)
        for client in ("realmatch_fourtris", "realmatch_blueprint"):
            self.assertGreaterEqual(self.clients[client]["truth"]["logit_auroc_median"], 0.85, client)


class SplitTests(unittest.TestCase):
    """The contradiction itself, stated exactly: best median of the three, and the worse mean of the
    two frames that move toward the truth - the own arm's mean is *lower*, which the card's premise
    overstated and the result corrects."""

    def test_the_exact_frame_is_best_by_median_and_the_worse_mean_of_the_two_repairs(self):
        boards = load(BASELINE)["boards_detail"]
        f1 = {arm: sorted(board[arm]["board_f1"] for board in boards) for arm in ARMS}
        median = {arm: (f1[arm][59]+f1[arm][60])/2 for arm in ARMS}
        mean = {arm: sum(f1[arm])/len(f1[arm]) for arm in ARMS}
        self.assertEqual(max(median, key=median.get), "truth")
        self.assertLess(mean["truth"], mean["corrected"])
        self.assertLess(mean["own"], mean["truth"])

    def test_no_board_of_the_collapsing_client_reaches_a_quarter(self):
        boards = load(BASELINE)["boards_detail"]
        collapsed = [board["truth"]["board_f1"] for board in boards
                     if board["client"] == "realmatch_fourwide"]
        self.assertEqual(len(collapsed), 40)
        self.assertLessEqual(max(collapsed), 0.25)
        self.assertLess(sum(collapsed)/len(collapsed), 0.10)


class RecordedRuleTests(unittest.TestCase):
    def test_the_card_records_the_refusal_rather_than_leaving_it_open(self):
        cards = CARDS.read_text(encoding="utf-8")
        self.assertIn("no frame ordering may be claimed across these clients", cards)
        self.assertIn("EXP-136", cards)


if __name__ == "__main__":
    unittest.main()
