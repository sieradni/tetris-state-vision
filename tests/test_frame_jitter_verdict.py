"""EXP-213's verdict, pinned: a frame-jittered reader removes the fourtris read-side loss.

The pre-registered card keeps EXP-212's frame head (per-image per-channel standardised, `60` epochs), loss, boards
(`840` fit boards a seed, `120` held-out real-match decision boards), control and `logit > 0` inference, and adds
one mechanism: the read heads train under geometric jitter of each rectified `160 x 320` crop (`grid_sample`,
translation uniform in `[-0.5, 0.5]` cell in x and y, pitch scale uniform in `[0.97, 1.03]` in x and y, border
padding, seed `213000 + epoch`). On three seeds the learned-frame reader reads pooled F1 `0.971853`/`0.959602`/
`0.978930` against the `0.560030` bar, with client medians `fourtris` `1.000000`/`1.000000`/`1.000000`, `fourwide`
`0.958261`/`0.958325`/`0.947368` and `blueprint` `0.983103`/`0.956439`/`1.000000`; every client median beats its
banked median. Truth-frame read is kept (`0.966345`/`0.963068`/`0.959666` pooled), control reads `0.000915`/
`0.004183`/`0.079372`, `fourwide` AUROC is `0.998038`/`0.997219`/`0.997864`, and learned-frame median error stays
`0.225122`/`0.261093`/`0.234896` cells (`fourwide` `0.219478`/`0.180815`/`0.442744`, frozen `4.008605`). All seven
gates pass in all three seeds, all three claims are met, `void` is `false`, and the attribution is
`frame-jitter-reader-adopts`; best swept F1 is `0.972497`/`0.964742`/`0.979971`, at most `0.005140` above the
shipped-threshold F1, so the `0.0` threshold stays and `src/` takes nothing.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp213-frame-jitter.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
SCRIPT = ROOT / "scripts" / "exp213_frame_jitter.py"
RECEIPT = ROOT / "runs" / "exp213-frame-jitter-job.json"
SEEDS = ("0", "1", "2")
POOLED = {"0": 0.9718529165169482, "1": 0.9596020866189494, "2": 0.9789299242424243}
ORACLE = {"0": 0.966345022358202, "1": 0.9630681818181818, "2": 0.9596662030598052}
CONTROL = {"0": 0.0009153318077803202, "1": 0.004183128050197537, "2": 0.07937200174443959}
FOURTRIS = {"0": 1.0, "1": 1.0, "2": 1.0}
FOURWIDE = {"0": 0.9582608695652175, "1": 0.9583252942311402, "2": 0.9473684210526316}
BLUEPRINT = {"0": 0.9831033511686849, "1": 0.956439393939394, "2": 1.0}
FOURWIDE_AUROC = {"0": 0.9980382233987191, "1": 0.99721947903591, "2": 0.9978642985570157}
FRAME = {"0": 0.22512240707874298, "1": 0.26109321415424347, "2": 0.23489614576101303}
FROZEN = 4.008604526519775
CONTROL_FRAME = {"0": 1.1171363592147827, "1": 0.8857611417770386, "2": 0.9974018633365631}
FOURTRIS_FRAME = {"0": 0.20579416304826736, "1": 0.2588093429803848, "2": 0.19133981317281723}
FOURWIDE_FRAME = {"0": 0.21947822719812393, "1": 0.18081527948379517, "2": 0.4427440017461777}
BANKED = 0.5400303927057506
BAR = 0.5600303927057506
BANKED_FOURWIDE = {"0": 0.401248, "1": 0.40483, "2": 0.390751}
BANKED_FOURTRIS = {"0": 0.708277, "1": 0.702022, "2": 0.701795}
FRAME_COMPONENT = {"0": -0.005507894158746196, "1": 0.003466095199232355,
                   "2": -0.019263721182619098}
READ_COMPONENT = {"0": 0.42631462965245137, "1": 0.4230377891124312, "2": 0.4196358103540546}
READER_VS_BANKED = {"0": 0.43182252381119757, "1": 0.4195716939131988, "2": 0.4388995315366737}
ORACLE_MINUS_EXP210 = {"0": 0.2710558154410879, "1": 0.33325986261098406, "2": 0.3636523589256603}
BEST_SWEPT = {"0": 0.9724967258006906, "1": 0.9647424405402175, "2": 0.9799713876967096}
BEST_THRESHOLD = {"0": -0.32639914751052856, "1": -0.6408734917640686, "2": 0.49287620186805725}
OCCUPIED_MEAN = {"0": 3.09342843436714, "1": 3.132933975129869, "2": 3.7871297224461244}
SHIFT_MEDIAN = {"0": -0.9115247378746671, "1": -1.0015353078351303, "2": -0.3664043674597868}
EXP212_FRAME_COMPONENT = {"0": 0.15322373427596914, "1": 0.32140177442065, "2": 0.18824607866067933}
CLIENT_FRAME_COMPONENT = {
    "realmatch_fourtris": {"0": -0.011402478799738991, "1": -0.005456518558259682,
                           "2": -0.03183894116894237},
}

FIGURES = ("0.971853", "0.959602", "0.978930", "0.966345", "0.963068", "0.959666",
           "0.000915", "0.004183", "0.079372", "0.958261", "0.958325", "0.947368",
           "0.983103", "0.956439", "1.000000", "0.225122", "0.261093", "0.234896",
           "0.219478", "0.180815", "0.442744", "0.972497", "0.964742", "0.979971",
           "0.431823", "0.419572", "0.438900", "0.540030", "0.560030")


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-213 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_reader_trains_under_sub_cell_frame_jitter(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("JITTER_CELLS = 0.5", source)
        self.assertIn("JITTER_SCALE = 0.03", source)
        self.assertIn("JITTER_SEED = 213000", source)
        self.assertIn("def jitter_batch(batch, generator):", source)
        self.assertIn("F.affine_grid(theta, batch.shape, align_corners=False)", source)
        self.assertIn('padding_mode="border"', source)
        self.assertIn("F.grid_sample(batch, grid", source)
        self.assertIn("JITTER_SEED+epoch", source)
        self.assertIn("def calibration_block(logits, reference_logits, decision):", source)
        self.assertIn("def best_sweep(scores, labels):", source)
        for claim in ("the_jittered_reader_clears_the_banked_bar",
                      "the_truth_frame_read_is_kept", "the_control_does_not_lift"):
            self.assertIn(claim, source)

    def test_the_report_gates_and_claims_hold(self):
        report = load()
        self.assertEqual(report["experiment"], "EXP-213")
        self.assertEqual(report["void"], False)
        self.assertEqual(report["attribution"], "frame-jitter-reader-adopts")
        self.assertEqual(report["git"]["head"], "81598476a71a77d7798a68006974433d548edda7")
        self.assertEqual(report["git"]["dirty"], False)
        for claim in ("the_jittered_reader_clears_the_banked_bar",
                      "the_truth_frame_read_is_kept", "the_control_does_not_lift"):
            self.assertEqual(report["verdicts"][claim], "met")
            self.assertEqual(report["aggregation"][claim]["met"], True)
            self.assertEqual(report["aggregation"][claim]["per_seed"],
                             {"0": True, "1": True, "2": True})
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertTrue(all(block["gates"].values()))
            self.assertEqual(len(block["gates"]), 7)
            self.assertAlmostEqual(block["totals"]["reader"], POOLED[seed], 12)
            self.assertAlmostEqual(block["totals"]["oracle"], ORACLE[seed], 12)
            self.assertAlmostEqual(block["totals"]["control"], CONTROL[seed], 12)
            reader = block["detail"]["reader"]
            self.assertAlmostEqual(reader["client_median"]["realmatch_fourtris"], FOURTRIS[seed], 12)
            self.assertAlmostEqual(reader["client_median"]["realmatch_fourwide"], FOURWIDE[seed], 12)
            self.assertAlmostEqual(reader["client_median"]["realmatch_blueprint"], BLUEPRINT[seed], 12)
            self.assertAlmostEqual(reader["client_auroc"]["realmatch_fourwide"],
                                   FOURWIDE_AUROC[seed], 12)
            claim = block["claims"]["the_jittered_reader_clears_the_banked_bar"]
            self.assertAlmostEqual(claim["pooled"], POOLED[seed], 12)
            self.assertAlmostEqual(claim["banked"], BANKED, 12)
            self.assertAlmostEqual(claim["bar"], BAR, 12)
            self.assertTrue(claim["pooled_beats_banked"])
            self.assertTrue(claim["no_client_harmed"])
            self.assertTrue(claim["fourtris_not_harmed"])
            self.assertTrue(claim["fourwide_not_harmed"])
            self.assertTrue(claim["fourwide_above_chance"])
            self.assertTrue(claim["clears"])
            self.assertAlmostEqual(claim["fourtris_change_vs_banked"],
                                   FOURTRIS[seed] - BANKED_FOURTRIS[seed], 9)
            self.assertAlmostEqual(claim["fourwide_change_vs_banked"],
                                   FOURWIDE[seed] - BANKED_FOURWIDE[seed], 9)
            truth = block["claims"]["the_truth_frame_read_is_kept"]
            self.assertTrue(truth["clears"])
            self.assertTrue(truth["pooled_clears"])
            self.assertAlmostEqual(truth["pooled"], ORACLE[seed], 12)
            self.assertTrue(all(truth["per_client_clear"].values()))
            control = block["claims"]["the_control_does_not_lift"]
            self.assertTrue(control["clears"])
            self.assertAlmostEqual(control["reader_minus_control"], POOLED[seed] - CONTROL[seed], 9)
            localisation = block["localisation"]
            self.assertAlmostEqual(localisation["learned_median_cells"], FRAME[seed], 12)
            self.assertAlmostEqual(localisation["frozen_median_cells"], FROZEN, 12)
            self.assertAlmostEqual(localisation["control_median_cells"], CONTROL_FRAME[seed], 12)
            self.assertAlmostEqual(localisation["per_client_median_cells"]["realmatch_fourtris"],
                                   FOURTRIS_FRAME[seed], 12)
            self.assertAlmostEqual(localisation["per_client_median_cells"]["realmatch_fourwide"],
                                   FOURWIDE_FRAME[seed], 12)
            decomposition = block["decomposition"]
            self.assertAlmostEqual(decomposition["frame_component_pooled"],
                                   FRAME_COMPONENT[seed], 12)
            self.assertAlmostEqual(decomposition["read_component_vs_banked_pooled"],
                                   READ_COMPONENT[seed], 12)
            self.assertAlmostEqual(decomposition["reader_vs_banked_pooled"],
                                   READER_VS_BANKED[seed], 12)
            self.assertAlmostEqual(decomposition["oracle_minus_exp210_oracle_pooled"],
                                   ORACLE_MINUS_EXP210[seed], 12)
            self.assertAlmostEqual(ORACLE[seed] - POOLED[seed], FRAME_COMPONENT[seed], 12)
            for name, values in CLIENT_FRAME_COMPONENT.items():
                self.assertAlmostEqual(decomposition["per_client_frame_component_pooled"][name],
                                       values[seed], 12)
            self.assertLess(FRAME_COMPONENT[seed], EXP212_FRAME_COMPONENT[seed])
            calibration = block["calibration"]["learned"]
            self.assertAlmostEqual(calibration["pooled_f1_best_swept"], BEST_SWEPT[seed], 12)
            self.assertAlmostEqual(calibration["best_threshold"], BEST_THRESHOLD[seed], 12)
            self.assertAlmostEqual(calibration["occupied_mean_logit"], OCCUPIED_MEAN[seed], 12)
            self.assertAlmostEqual(calibration["board_occupied_mean_logit_shift_median"],
                                   SHIFT_MEDIAN[seed], 12)
            self.assertLess(BEST_SWEPT[seed] - POOLED[seed], 0.006)
            truth_calibration = block["calibration"]["truth_frame"]
            self.assertAlmostEqual(truth_calibration["board_occupied_mean_logit_shift_median"],
                                   0.0, 6)

    def test_the_bounded_receipt_passed_under_its_ceiling(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], "81598476a71a77d7798a68006974433d548edda7")
        self.assertEqual(receipt["git_dirty"], False)
        self.assertLess(receipt["elapsed_seconds"], 3600)
        self.assertEqual(receipt["elapsed_seconds"], 1255.769)
        self.assertLess(receipt["peak_job_commit_bytes"], 3072 * 1024 * 1024)
        self.assertEqual(receipt["peak_job_commit_bytes"], 1521680384)
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-213", card)
        self.assertIn("the kill does not close the ground", card.lower())
        self.assertIn("runs/exp213-frame-jitter-job.json", card)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and thirty-nine", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(ninety-five)", state)
        self.assertIn("EXP-213", state)
        self.assertIn("runs/suite-checkpoint-r178-job.json", state)
        self.assertIn("`4,225` tests in `467.016` s at `8b5b01b` with `git_dirty: false`", state)
        for path in (README, GOALS, CARDS):
            self.assertIn("EXP-213", path.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("capacity ground is **closed**", state)
        self.assertIn("a per-board risk **fitted** on the fit boards", state)
        self.assertIn("the abstention ground is closed", state)
        self.assertEqual(state.count("**Gate receipt:**"), 1)
        self.assertLessEqual(len(state.splitlines()), 400)


if __name__ == "__main__":
    unittest.main()
