"""EXP-211's verdict, pinned: a learned frame lifts the trained reader over the banked read, and the harm is fourwide.

The card's read is a frame head over the prepared padded image resized to `192 x 216` (`3 -> 16` `5 x 5` stride 2,
`16 -> 32 -> 64 -> 64 -> 64` `3 x 3`, `64*12*14 -> 128 -> 6` GELU) predicting `(origin, u, v)` in padded normalized
coordinates from the synthetic v4 roster's renderer truth lattice (`840` boards a seed, `30` epochs), feeding the
EXP-210 whole-board read head fitted on crops rectified at that learned frame (`16` epochs), with the permuted-frame
control and the truth-frame diagnostic `reader_oracle`. On the `120` held-out real-match boards the learned-frame
reader reads pooled F1 `0.773867`/`0.777451`/`0.712728` against the `0.560030` bar (banked `0.540030`), client medians
`fourtris` `0.957672`/`0.974611`/`0.820856`, `fourwide` `0.207304`/`0.131466`/`0.386558`, `blueprint`
`1.000000`/`1.000000`/`0.963225`; the control reads `0.121868`/`0.068197`/`0.066864`. Median frame error falls from
`4.008605` cells to `0.249493`/`0.103525`/`0.569321` (reductions `3.759111`/`3.905080`/`3.439283`), but `fourwide`'s
learned-frame error stays `3.679502`/`4.359236`/`2.899232` cells. At the renderer's own lattice the same read head
reads `0.985325`/`0.990483`/`0.983928` pooled (`fourwide` `0.952381`/`0.972973`/`0.946657`), and the decomposition
gives a frame component of `0.211459`/`0.213032`/`0.271200` and a truth-frame read component of
`0.445295`/`0.450453`/`0.443898` over the banked read. Claim `1` is refused because `fourwide` is harmed in seeds `0`
and `1`; claims `2` and `3` are met; the kill does not close the ground. `src/` takes nothing.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp211-learned-frame.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
SCRIPT = ROOT / "scripts" / "exp211_learned_frame.py"
RECEIPT = ROOT / "runs" / "exp211-learned-frame-job.json"
SEEDS = ("0", "1", "2")
READER = {"0": 0.7738666666666668, "1": 0.7774512423189953, "2": 0.7127282638321067}
ORACLE = {"0": 0.9853254437869823, "1": 0.9904829883416607, "2": 0.9839281493736706}
CONTROL = {"0": 0.12186843381283335, "1": 0.06819739547635367, "2": 0.0668639053254438}
FRAME = {"0": 0.24949315935373306, "1": 0.10352454707026482, "2": 0.5693212747573853}
FROZEN = 4.008604526519775
FOURWIDE = {"0": 0.20730397422126745, "1": 0.13146551724137934, "2": 0.3865576102418208}
FOURWIDE_AUROC = {"0": 0.7087061676389612, "1": 0.6717623913481953, "2": 0.7613731821553112}
FOURWIDE_FRAME = {"0": 3.679502487182617, "1": 4.359236001968384, "2": 2.899232268333435}
ORACLE_FOURWIDE = {"0": 0.9523809523809523, "1": 0.972972972972973, "2": 0.9466571834992888}
EXP210_ORACLE = {"0": 0.695289206917114, "1": 0.6298083192071977, "2": 0.5960138441341449}
BANKED = 0.5400303927057506
BAR = 0.5600303927057506
BANKED_CLIENT = {"realmatch_fourtris": (0.708277, 0.702022, 0.701795),
                 "realmatch_fourwide": (0.401248, 0.40483, 0.390751),
                 "realmatch_blueprint": (0.687293, 0.692121, 0.691608)}
FRAME_COMPONENT = {"0": 0.21145877712031547, "1": 0.2130317460226654, "2": 0.2711998855415638}
READ_COMPONENT = {"0": 0.4452950510812317, "1": 0.4504525956359101, "2": 0.44389775666792}
ORACLE_MINUS_EXP210 = {"0": 0.29003623686986824, "1": 0.360674669134463, "2": 0.38791430523952564}


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-211 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_frame_is_learned_from_pixels_and_is_not_the_frozen_lattice(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("class FrameNet", source)
        self.assertIn("class Reader", source)
        self.assertIn("def frame_error_cells", source)
        self.assertIn("if arm == \"control\":", source)
        report = load()
        self.assertFalse(report["void"])
        self.assertIn("frozen checkpoint's predicted lattice is not an input to the candidate",
                      report["shipping_frame"])
        self.assertFalse(report["bar"]["diagnostics"]["claimed"])
        prior = report["bar"]["oracle_prior"]["pooled"]
        for seed in SEEDS:
            self.assertAlmostEqual(prior[seed], EXP210_ORACLE[seed], 12)
        for seed in SEEDS:
            self.assertTrue(all(report["seeds"][seed]["gates"].values()), report["seeds"][seed]["gates"])
            self.assertTrue(report["seeds"][seed]["gates"]["frame_is_deterministic"])
            self.assertTrue(report["seeds"][seed]["gates"]["reader_is_deterministic"])

    def test_the_population_is_the_declared_one(self):
        report = load()
        self.assertEqual(report["population"]["fit_boards"], 840)
        self.assertEqual(report["population"]["fit_boards_per_client"], 60)
        self.assertEqual(len(report["population"]["fit_clients"]), 14)
        self.assertEqual(report["population"]["decision_boards"], 120)
        self.assertEqual(len(report["population"]["decision_clients"]), 3)
        self.assertEqual(report["population"]["seeds"], [0, 1, 2])
        self.assertEqual(report["bar"]["resolution"]["mde_at_120"], 0.0512)

    def test_the_bounded_receipt_passed_clean_under_the_card_ceiling(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertFalse(receipt["git_dirty"])
        self.assertTrue(receipt["git_head"].startswith("8f6cd55"))
        self.assertEqual(receipt["memory_bytes"], 3072 * 1024 ** 2)
        self.assertLessEqual(receipt["peak_job_commit_bytes"], receipt["memory_bytes"])
        self.assertLessEqual(receipt["elapsed_seconds"], 3600.0)


class MeasurementTests(unittest.TestCase):
    def test_the_three_seed_table_matches_the_report(self):
        report = load()
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertAlmostEqual(block["totals"]["base"], 0.4556379977009091, 12)
            self.assertAlmostEqual(block["detail"]["base"]["board_median"], 0.39801980198019804, 9)
            self.assertAlmostEqual(block["totals"]["reader"], READER[seed], 12)
            self.assertAlmostEqual(block["totals"]["oracle"], ORACLE[seed], 12)
            self.assertAlmostEqual(block["totals"]["control"], CONTROL[seed], 12)
            self.assertAlmostEqual(block["detail"]["reader"]["client_median"]["realmatch_fourwide"],
                                   FOURWIDE[seed], 12)
            self.assertAlmostEqual(block["detail"]["reader"]["client_auroc"]["realmatch_fourwide"],
                                   FOURWIDE_AUROC[seed], 12)
            self.assertAlmostEqual(block["detail"]["oracle"]["client_median"]["realmatch_fourwide"],
                                   ORACLE_FOURWIDE[seed], 12)
            localisation = block["localisation"]
            self.assertAlmostEqual(localisation["learned_median_cells"], FRAME[seed], 12)
            self.assertAlmostEqual(localisation["frozen_median_cells"], FROZEN, 9)
            self.assertAlmostEqual(localisation["per_client_median_cells"]["realmatch_fourwide"],
                                   FOURWIDE_FRAME[seed], 12)
            self.assertAlmostEqual(localisation["reduction_cells"], FROZEN - FRAME[seed], 9)
            self.assertGreater(localisation["reduction_cells"], 0.50)
            self.assertTrue(localisation["clears"])
            for name in ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint"):
                self.assertAlmostEqual(block["detail"]["base"]["client_median"][name],
                                       {"realmatch_fourtris": 0.44047619047619047,
                                        "realmatch_fourwide": 0.3496131042106321,
                                        "realmatch_blueprint": 0.5030120481927711}[name], 9)

    def test_the_claims_and_decomposition_match_the_report(self):
        report = load()
        self.assertEqual(report["verdicts"],
                         {"the_learned_frame_reader_clears_the_banked_bar": "refused",
                          "the_learned_frame_beats_the_frozen_lattice": "met",
                          "the_control_does_not_lift": "met"})
        self.assertEqual(report["attribution"], "learned-frame-lifts-but-harms-a-client")
        for seed in SEEDS:
            block = report["seeds"][seed]
            claim = block["claims"]["the_learned_frame_reader_clears_the_banked_bar"]
            self.assertTrue(claim["pooled_beats_banked"])
            self.assertGreaterEqual(claim["pooled"], BAR)
            self.assertAlmostEqual(claim["banked"], BANKED, 12)
            self.assertAlmostEqual(claim["bar"], BAR, 12)
            self.assertTrue(claim["fourwide_above_chance"])
            self.assertEqual(claim["no_client_harmed"], seed == "2")
            self.assertEqual(claim["clears"], seed == "2")
            for name, values in BANKED_CLIENT.items():
                gap = block["detail"]["reader"]["client_median"][name] - values[int(seed)]
                self.assertAlmostEqual(claim["client_median_change_vs_banked"][name], gap, 9)
            control = block["claims"]["the_control_does_not_lift"]
            self.assertTrue(control["clears"])
            self.assertGreaterEqual(control["reader_minus_control"], 0.02)
            decomposition = block["decomposition"]
            self.assertAlmostEqual(decomposition["frame_component_pooled"], FRAME_COMPONENT[seed], 12)
            self.assertAlmostEqual(decomposition["read_component_vs_banked_pooled"], READ_COMPONENT[seed], 12)
            self.assertAlmostEqual(decomposition["oracle_minus_exp210_oracle_pooled"],
                                   ORACLE_MINUS_EXP210[seed], 12)
            self.assertAlmostEqual(ORACLE[seed] - READER[seed], FRAME_COMPONENT[seed], 12)
            self.assertAlmostEqual(ORACLE[seed] - EXP210_ORACLE[seed], ORACLE_MINUS_EXP210[seed], 12)
        for name, expected in (("the_learned_frame_reader_clears_the_banked_bar", False),
                               ("the_learned_frame_beats_the_frozen_lattice", True),
                               ("the_control_does_not_lift", True)):
            self.assertEqual(report["aggregation"][name]["met"], expected)
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-211", card)
        self.assertIn("the ground stays open", card.lower())


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in ("0.773867", "0.777451", "0.712728", "0.985325", "0.990483", "0.983928",
                           "0.121868", "0.068197", "0.066864", "0.249493", "0.103525", "0.569321",
                           "3.679502", "4.359236", "2.899232", "0.207304", "0.131466", "0.386558"):
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and thirty-seven", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(ninety-three)", state)
        self.assertIn("EXP-211", state)
        for path in (README, GOALS, CARDS):
            self.assertIn("EXP-211", path.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("capacity ground is **closed**", state)
        self.assertIn("a per-board risk **fitted** on the fit boards", state)
        self.assertIn("the abstention ground is closed", state)
        self.assertLessEqual(len(state.splitlines()), 400)


if __name__ == "__main__":
    unittest.main()
