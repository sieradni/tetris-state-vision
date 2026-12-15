"""EXP-210's verdict, pinned: a trained whole-board reader fails at the shipped frame, and the ground stays open.

The card's read is a `3 -> 16 -> 32 -> 64 -> 64` stride-2 convolutional reader over `160 x 320` crops resampled at
the frozen checkpoint's predicted lattice, per-crop per-channel standardised, trained from scratch by binary
cross-entropy on `TRAIN_CLIENTS_V4` (`14` clients x `60` boards = `840` boards a seed, three seeds). It reads pooled
F1 `0.429892`/`0.420970`/`0.434490` at `0.0` against the `0.560030` bar (banked `0.540030`), with client medians
`fourtris` `0.532722`/`0.537712`/`0.516402`, `fourwide` `0.160028`/`0.290000`/`0.268468`, `blueprint`
`0.523864`/`0.524027`/`0.549323`; the row-reversed-truth control reads `0.002810`/`0.004376`/`0.003309`. Claim `1` is
refused and claim `2` is met; `fourwide`'s shipped AUROC `0.704789`/`0.713418`/`0.687199` clears `0.520` but its
banked-median gap `0.241220`/`0.114830`/`0.122283` exceeds `0.020` in every seed, the numeric kill clauses hold but the stay-open clause applies (`fourwide` stays above chance). The granted-frame
diagnostic (`0.695289`/`0.629808`/`0.596014` pooled, `fourwide` `0.323980`/`0.060124`/`0.039779`) is reported and not
claimed. `src/` takes nothing.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp210-trained-reader.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUGLOG = ROOT / "docs" / "BUG_LOG.md"
SCRIPT = ROOT / "scripts" / "exp210_trained_reader.py"
RECEIPT = ROOT / "runs" / "exp210-trained-reader-job.json"
SEEDS = ("0", "1", "2")
READER = {"0": 0.42989237532211605, "1": 0.4209697732997481, "2": 0.4344901391224584}
CONTROL = {"0": 0.002809646452821353, "1": 0.00437636761487965, "2": 0.003308910423067833}
GRANTED = {"0": 0.695289206917114, "1": 0.6298083192071977, "2": 0.5960138441341449}
FOURWIDE = {"0": 0.16002844950213374, "1": 0.29, "2": 0.2684684684684685}
FOURWIDE_AUROC = {"0": 0.7047888748200993, "1": 0.7134175047613064, "2": 0.6871993593009497}
BANKED = {"realmatch_fourtris": 0.708277, "realmatch_fourwide": 0.401248, "realmatch_blueprint": 0.687293}


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-210 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_reader_has_no_hand_feature_and_the_control_reverses_truth_rows(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("class Reader", source)
        self.assertIn('if arm == "control":', source)
        self.assertIn("y = torch.flip(y, dims=(1,))", source)
        self.assertIn("def standardise_batch(crops):", source)
        self.assertIn("crop[0].half()", source)
        report = load()
        self.assertFalse(report["void"])
        self.assertTrue(all(report["gates"].values()) if "gates" in report else True)
        for seed in SEEDS:
            self.assertTrue(all(report["seeds"][seed]["gates"].values()), report["seeds"][seed]["gates"])
            self.assertTrue(report["seeds"][seed]["gates"]["reader_is_deterministic"])

    def test_the_population_and_frames_are_the_declared_ones(self):
        report = load()
        self.assertEqual(report["population"]["fit_boards"], 840)
        self.assertEqual(report["population"]["fit_boards_per_client"], 60)
        self.assertEqual(len(report["population"]["fit_clients"]), 14)
        self.assertEqual(report["population"]["decision_boards"], 120)
        self.assertEqual(len(report["population"]["decision_clients"]), 3)
        self.assertEqual(report["population"]["seeds"], [0, 1, 2])
        self.assertIn("no deployment can compute", report["shipping_frame"])
        self.assertFalse(report["bar"]["diagnostics"]["claimed"])

    def test_the_bounded_receipt_passed_clean_under_the_card_ceiling(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertFalse(receipt["git_dirty"])
        self.assertLessEqual(receipt["peak_job_commit_bytes"], 2048 * 1024 ** 2)
        self.assertEqual(receipt["memory_bytes"], 2048 * 1024 ** 2)
        self.assertLessEqual(receipt["elapsed_seconds"], 2400.0)
        failed = json.loads((ROOT / "runs" / "exp210-trained-reader-attempt1-job.json").read_text(encoding="utf-8"))
        self.assertEqual(failed["status"], "failed")
        self.assertIn("V-427", BUGLOG.read_text(encoding="utf-8"))


class MeasurementTests(unittest.TestCase):
    def test_the_three_seed_pooled_table_matches_the_report(self):
        report = load()
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertAlmostEqual(block["totals"]["base"], 0.4556379977009091, 12)
            self.assertAlmostEqual(block["totals"]["reader"], READER[seed], 12)
            self.assertAlmostEqual(block["totals"]["control"], CONTROL[seed], 12)
            self.assertAlmostEqual(block["totals"]["reader_granted"], GRANTED[seed], 12)
            self.assertAlmostEqual(block["detail"]["reader"]["client_median"]["realmatch_fourwide"],
                                   FOURWIDE[seed], 12)
            self.assertAlmostEqual(block["detail"]["reader"]["client_auroc"]["realmatch_fourwide"],
                                   FOURWIDE_AUROC[seed], 12)
            claim = block["claims"]["the_trained_reader_beats_the_banked_read"]
            self.assertFalse(claim["clears"])
            self.assertFalse(claim["pooled_beats_banked"])
            self.assertFalse(claim["no_client_harmed"])
            self.assertTrue(claim["fourwide_above_chance"])
            self.assertAlmostEqual(claim["banked"], 0.5400303927057506, 12)
            self.assertAlmostEqual(claim["bar"], 0.5600303927057506, 12)
            for client, banked in BANKED.items():
                gap = block["detail"]["reader"]["client_median"][client] - banked
                self.assertLess(gap, -0.020)
            self.assertGreater(block["detail"]["reader"]["board_median"], 0.39801980198019804)
            second = block["claims"]["the_control_does_not_lift"]
            self.assertTrue(second["clears"])
            self.assertGreaterEqual(second["reader_minus_control"], 0.02)

    def test_the_verdicts_and_kill_arithmetic_match_the_report(self):
        report = load()
        self.assertEqual(report["verdicts"], {"the_trained_reader_beats_the_banked_read": "refused",
                                              "the_control_does_not_lift": "met"})
        self.assertEqual(report["attribution"], "trained-reader-fails")
        for name, expected in (("the_trained_reader_beats_the_banked_read", False),
                               ("the_control_does_not_lift", True)):
            self.assertEqual(report["aggregation"][name]["met"], expected)
            for seed in SEEDS:
                self.assertEqual(report["aggregation"][name]["per_seed"][seed], expected)
        gaps = [BANKED["realmatch_fourwide"] - FOURWIDE[seed] for seed in SEEDS]
        self.assertTrue(all(gap > 0.020 for gap in gaps))
        self.assertTrue(all(READER[seed] < 0.560030 for seed in SEEDS))
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-210", card)
        self.assertIn("stay-open clause also applies", card.lower())
        self.assertIn("stays open with its measured cause", card.lower())

    def test_the_granted_diagnostic_is_reported_and_above_the_banked_read(self):
        report = load()
        for seed in SEEDS:
            self.assertGreater(GRANTED[seed], 0.540030)
            self.assertGreater(GRANTED[seed], READER[seed])
            granted = report["seeds"][seed]["detail"]["reader_granted"]
            self.assertAlmostEqual(granted["client_median"]["realmatch_fourwide"],
                                   {"0": 0.3239795918367347, "1": 0.060123784261715295,
                                    "2": 0.03977871443624868}[seed], 12)
        self.assertEqual(report["bar"]["diagnostics"]["what"].count("diagnostic"), 1)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in ("0.429892", "0.420970", "0.434490", "0.002810", "0.004376", "0.003309",
                           "0.160028", "0.290000", "0.268468", "0.695289", "0.629808", "0.596014",
                           "0.704789", "0.713418", "0.687199"):
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and thirty-six", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(ninety-two)", state)
        self.assertIn("EXP-210", state)
        for path in (README, GOALS, CARDS):
            self.assertIn("EXP-210", path.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("capacity ground is **closed**", state)
        self.assertIn("a per-board risk **fitted** on the fit boards", state)
        self.assertIn("the abstention ground is closed", state)
        self.assertLessEqual(len(state.splitlines()), 400)


if __name__ == "__main__":
    unittest.main()
