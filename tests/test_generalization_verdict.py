"""EXP-214's verdict, pinned: a tail-calibrated mixture-jitter reader holds the tails and mild frame sweep.

The pre-registered card keeps EXP-213's frame heads, `840` fit boards a seed, `120` held-out real-match decision
boards, control form and `logit > 0` inference, reproduces the EXP-213 reader exactly, and adds one mechanism: the
read head trains `24` epochs on batches that are half EXP-213 jitter (`+/-0.5` cell, `+/-3%` pitch) and half
tail-calibrated jitter (`+/-0.75` cell, `+/-5%` pitch, seed `216000 + epoch`). On three seeds the candidate reads
pooled F1 `0.956647`/`0.946244`/`0.969402` against the `0.560030` bar over banked `0.540030`, with control
`0.002597`/`0.001800`/`0.060244`. Every client p50/p95/p99 gate clears, the 13-condition truth-geometry sweep has
no condition worse than baseline minus `0.020`, and all four scorable s4 client variants clear `0.850000` within
`0.030` of baseline. The truth-frame residual is attributed: baseline `gap_total` `0.033655`/`0.036932`/`0.040334`
= `gap_threshold` `0.000220`/`0.002433`/`0.000678` + `gap_scoring` `0.033435`/`0.034499`/`0.039656`, FP loss share
`0.795180`/`0.687485`/`0.931321`. All eight gates and all five claims are met in all three seeds, `void` is
`false`, and attribution is `calibrated-mixture-reader-holds-ood`; large client rotation remains the open gap.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp214-generalization.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
SCRIPT = ROOT / "scripts" / "exp214_generalization.py"
RECEIPT = ROOT / "runs" / "exp214-generalization-job.json"
SEEDS = ("0", "1", "2")
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
POOLED = {"0": 0.9566473988439308, "1": 0.9462444771723122, "2": 0.969402277039848}
BASELINE = {"0": 0.9718529165169482, "1": 0.9596020866189494, "2": 0.9789299242424243}
CONTROL = {"0": 0.002596840510711967, "1": 0.0017997750281214847, "2": 0.06024363233665559}
BASE_ORACLE = {"0": 0.966345022358202, "1": 0.9630681818181818, "2": 0.9596662030598052}
CAND_ORACLE = {"0": 0.9580183742295615, "1": 0.9602272727272728, "2": 0.9703271028037384}
CAND_MINUS_CONTROL = {"0": 0.9540505583332188, "1": 0.9444447021441907, "2": 0.9091586447031925}
P50 = {
    "0": {"realmatch_fourtris": 0.975551580202743,
          "realmatch_fourwide": 0.9473684210526316,
          "realmatch_blueprint": 0.9547709366793113},
    "1": {"realmatch_fourtris": 0.9821371610845295,
          "realmatch_fourwide": 0.9466571834992888,
          "realmatch_blueprint": 0.9342925659472422},
    "2": {"realmatch_fourtris": 1.0,
          "realmatch_fourwide": 0.9317829457364342,
          "realmatch_blueprint": 0.9867901869960543},
}
P95 = {
    "0": {"realmatch_fourtris": 1.0, "realmatch_fourwide": 0.9739978791092258,
          "realmatch_blueprint": 1.0},
    "1": {"realmatch_fourtris": 1.0, "realmatch_fourwide": 0.982498079877112,
          "realmatch_blueprint": 1.0},
    "2": {"realmatch_fourtris": 1.0, "realmatch_fourwide": 0.9617071524966261,
          "realmatch_blueprint": 1.0},
}
P99 = {
    "0": {"realmatch_fourtris": 1.0, "realmatch_fourwide": 0.9904878048780488,
          "realmatch_blueprint": 1.0},
    "1": {"realmatch_fourtris": 1.0, "realmatch_fourwide": 0.9903109561174076,
          "realmatch_blueprint": 1.0},
    "2": {"realmatch_fourtris": 1.0, "realmatch_fourwide": 0.9670526315789474,
          "realmatch_blueprint": 1.0},
}
ACC50 = {
    "0": {"realmatch_fourtris": 0.995, "realmatch_fourwide": 0.98,
          "realmatch_blueprint": 0.99},
    "1": {"realmatch_fourtris": 0.995, "realmatch_fourwide": 0.98,
          "realmatch_blueprint": 0.985},
    "2": {"realmatch_fourtris": 1.0, "realmatch_fourwide": 0.98,
          "realmatch_blueprint": 0.995},
}
TRUTH_BASELINE = {
    "0": {"f1_at_0": 0.966345022358202, "best_swept_f1": 0.9665646338591948,
          "best_threshold": 0.02194325253367424, "auroc": 0.9985876243776884,
          "gap_total": 0.033654977641798034, "gap_threshold": 0.00021961150099281124,
          "gap_scoring": 0.03343536614080522, "fp_loss_share": 0.7951799077690961,
          "fn_loss_share": 0.19389377356442927,
          "tp": 4106, "fn": 57, "fp": 229, "tn": 19608},
    "1": {"f1_at_0": 0.9630681818181818, "best_swept_f1": 0.9655010560901197,
          "best_threshold": -0.4522705376148224, "auroc": 0.997290177739836,
          "gap_total": 0.03693181818181823, "gap_threshold": 0.002432874271937946,
          "gap_scoring": 0.034498943909880286, "fp_loss_share": 0.6874853976056757,
          "fn_loss_share": 0.2965770013537281,
          "tp": 4068, "fn": 95, "fp": 217, "tn": 19620},
    "2": {"f1_at_0": 0.9596662030598052, "best_swept_f1": 0.9603442260727991,
          "best_threshold": 0.15652777254581451, "auroc": 0.9979885671877011,
          "gap_total": 0.04033379694019479, "gap_threshold": 0.0006780230129939113,
          "gap_scoring": 0.03965577392720088, "fp_loss_share": 0.931321043079569,
          "fn_loss_share": 0.0635957442545447,
          "tp": 4140, "fn": 23, "fp": 325, "tn": 19512},
}
TRUTH_CANDIDATE = {
    "0": {"f1_at_0": 0.9580183742295615, "gap_total": 0.04198162577043851,
          "gap_threshold": 0.001728875945959163, "gap_scoring": 0.04025274982447935},
    "1": {"f1_at_0": 0.9602272727272728, "gap_total": 0.03977272727272718,
          "gap_threshold": 0.001673009492858979, "gap_scoring": 0.0380997177798682},
    "2": {"f1_at_0": 0.9703271028037384, "gap_total": 0.02967289719626165,
          "gap_threshold": 0.0029273350660841135, "gap_scoring": 0.026745562130177536},
}
MILD_STRESS_CANDIDATE = {
    "0": {"offset_x_+0.75": 0.713796, "offset_x_-0.75": 0.718118,
          "scale_0.95": 0.943074, "rotate_2": 0.956175},
    "1": {"offset_x_+0.75": 0.718382, "offset_x_-0.75": 0.718975,
          "scale_0.95": 0.937048, "rotate_2": 0.947934},
    "2": {"offset_x_+0.75": 0.712416, "offset_x_-0.75": 0.725767,
          "scale_0.95": 0.950750, "rotate_2": 0.965740},
}
SEVERE_STRESS_CANDIDATE = {
    "0": {"offset_x_+1.0": 0.704875, "offset_x_-1.0": 0.681091,
          "scale_0.90": 0.808095, "scale_1.10": 0.755120, "rotate_5": 0.811996},
    "1": {"offset_x_+1.0": 0.713144, "offset_x_-1.0": 0.681594,
          "scale_0.90": 0.801439, "scale_1.10": 0.755390, "rotate_5": 0.802623},
    "2": {"offset_x_+1.0": 0.703753, "offset_x_-1.0": 0.694554,
          "scale_0.90": 0.818778, "scale_1.10": 0.779709, "rotate_5": 0.827277},
}
GEOMETRY = {
    "0": {"aspect_0.92": 0.961098, "aspect_1.08": 0.960000,
          "client_rotate_+2": 0.942431, "client_rotate_-2": 0.933673},
    "1": {"aspect_0.92": 0.944240, "aspect_1.08": 0.938890,
          "client_rotate_+2": 0.925862, "client_rotate_-2": 0.901299},
    "2": {"aspect_0.92": 0.970456, "aspect_1.08": 0.964658,
          "client_rotate_+2": 0.951971, "client_rotate_-2": 0.953986},
}
ROT5 = {"0": 0.722689, "1": 0.727723, "2": 0.731937}
CLAIMS = ("the_calibrated_mixture_clears_banked_and_tails",
          "the_calibrated_mixture_holds_the_frame_sweep",
          "truth_frame_residual_is_attributed",
          "the_calibrated_control_does_not_lift",
          "the_client_geometry_variants_hold")
BANKED = 0.5400303927057506
BAR = 0.5600303927057506
GATES = ("base_pooled_reproduced", "base_board_median_reproduced",
         "base_client_median_reproduced", "decision_population_is_120_boards",
         "fit_population_is_840_boards", "frame_is_deterministic",
         "reader_is_deterministic", "baseline_reader_reproduces_exp213")
FIGURES = ("0.956647", "0.946244", "0.969402", "0.540030", "0.560030",
           "0.002597", "0.001800", "0.060244", "0.954051", "0.944445", "0.909159",
           "0.971853", "0.959602", "0.978930", "0.966345", "0.963068", "0.959666",
           "0.958018", "0.960227", "0.970327", "0.975552", "0.982137", "0.947368",
           "0.946657", "0.931783", "0.954771", "0.934293", "0.986790", "0.973998",
           "0.982498", "0.961707", "0.990488", "0.990311", "0.967053", "0.033655",
           "0.036932", "0.040334", "0.000220", "0.002433", "0.000678", "0.033435",
           "0.034499", "0.039656", "0.795180", "0.687485", "0.931321", "0.713796",
           "0.718382", "0.712416", "0.943074", "0.937048", "0.950750", "0.956175",
           "0.947934", "0.965740", "0.704875", "0.713144", "0.703753", "0.681091",
           "0.681594", "0.694554", "0.808095", "0.801439", "0.818778", "0.755120",
           "0.755390", "0.779709", "0.811996", "0.802623", "0.827277", "0.970456",
           "0.944240", "0.961098", "0.964658", "0.938890", "0.960000", "0.951971",
           "0.925862", "0.942431", "0.953986", "0.901299", "0.933673", "0.731937",
           "0.727723", "0.722689", "0.962679", "0.964581", "0.971375")


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-214 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_reader_trains_on_the_mixture_jitter(self):
        source = SCRIPT.read_text(encoding="utf-8")
        for phrase in ("MIX = ((0.5, 0.03), (0.75, 0.05))", "MIX_EPOCHS = 24",
                       "MIX_SEED = 216000", "P95_BAR = 0.900000", "P99_BAR = 0.800000",
                       "ACC_P50_BAR = 0.950000", "ACC_P95_BAR = 0.900000",
                       "TRUTH_BAR = 0.950000", "GEOMETRY_ABSOLUTE_BAR = 0.850000",
                       "GEOMETRY_HARM_MARGIN = 0.030",
                       "def jitter_batch_scale(batch, generator, cells, scale):",
                       "def train_reader_mix(crops, labels, arm):",
                       "choice = torch.rand(1, generator=jitter).item()",
                       "cells, scale = MIX[0] if choice < 0.5 else MIX[1]",
                       "y = torch.flip(y, dims=(1,))",
                       'def score_detail(rows, logits, threshold=0.0):',
                       "def truth_decomposition(rows, logits):",
                       "def decompose_identity(block):",
                       "def summarise(per_seed, seeds):",
                       "calibrated-mixture-reader-holds-ood"):
            self.assertIn(phrase, source, phrase)
        for claim in CLAIMS:
            self.assertIn(claim, source, claim)

    def test_the_report_gates_and_claims_hold(self):
        report = load()
        self.assertEqual(report["experiment"], "EXP-214")
        self.assertEqual(report["void"], False)
        self.assertEqual(report["attribution"], "calibrated-mixture-reader-holds-ood")
        self.assertAlmostEqual(report["bar"]["banked"], BANKED, 12)
        self.assertAlmostEqual(report["bar"]["pooled_bar"], BAR, 12)
        self.assertEqual(report["git"]["head"], "cad0ed23f8f025b41d937e8fe7066272bc94f439")
        self.assertEqual(report["git"]["dirty"], False)
        for claim in CLAIMS:
            self.assertEqual(report["verdicts"][claim], "met")
            self.assertEqual(report["aggregation"][claim]["met"], True)
            self.assertEqual(report["aggregation"][claim]["per_seed"],
                             {"0": True, "1": True, "2": True})
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertEqual(set(block["gates"]), set(GATES))
            self.assertTrue(all(block["gates"].values()))
            self.assertAlmostEqual(block["totals"]["candidate"], POOLED[seed], 12)
            self.assertAlmostEqual(block["totals"]["baseline"], BASELINE[seed], 12)
            self.assertAlmostEqual(block["totals"]["control"], CONTROL[seed], 12)
            self.assertAlmostEqual(block["totals"]["oracle"], BASE_ORACLE[seed], 12)
            self.assertAlmostEqual(block["totals"]["candidate_oracle"], CAND_ORACLE[seed], 12)
            candidate = block["detail"]["candidate"]
            claim = block["claims"]["the_calibrated_mixture_clears_banked_and_tails"]
            self.assertTrue(claim["clears"])
            self.assertAlmostEqual(claim["pooled"], POOLED[seed], 12)
            self.assertAlmostEqual(claim["banked"], BANKED, 12)
            self.assertAlmostEqual(claim["bar"], BAR, 12)
            self.assertTrue(claim["pooled_beats_banked"])
            self.assertTrue(claim["no_client_p50_below_banked"])
            for flag in ("p95_clears", "p99_clears", "accuracy_p50_clears",
                         "accuracy_p95_clears"):
                self.assertTrue(all(claim[flag].values()), flag)
            for client in CLIENTS:
                self.assertAlmostEqual(candidate["client_median"][client], P50[seed][client], 12)
                self.assertAlmostEqual(candidate["client_f1_quantiles"][client]["p95"],
                                       P95[seed][client], 12)
                self.assertAlmostEqual(candidate["client_f1_quantiles"][client]["p99"],
                                       P99[seed][client], 12)
                self.assertAlmostEqual(candidate["client_accuracy_quantiles"][client]["p50"],
                                       ACC50[seed][client], 12)
                self.assertGreaterEqual(candidate["client_f1_quantiles"][client]["p95"], 0.9)
                self.assertGreaterEqual(candidate["client_f1_quantiles"][client]["p99"], 0.8)
                self.assertGreaterEqual(candidate["client_accuracy_quantiles"][client]["p50"], 0.95)
            frame_sweep = block["claims"]["the_calibrated_mixture_holds_the_frame_sweep"]
            self.assertTrue(frame_sweep["clears"])
            self.assertTrue(frame_sweep["all_no_regression"])
            self.assertTrue(frame_sweep["mild_clears"])
            self.assertEqual(len(frame_sweep["conditions"]), 13)
            for name, value in frame_sweep["conditions"].items():
                self.assertTrue(value["no_regression"], name)
            for name, value in MILD_STRESS_CANDIDATE[seed].items():
                self.assertAlmostEqual(frame_sweep["conditions"][name]["candidate_pooled"],
                                       value, 6)
            for name, value in SEVERE_STRESS_CANDIDATE[seed].items():
                self.assertAlmostEqual(frame_sweep["conditions"][name]["candidate_pooled"],
                                       value, 6)
            truth_claim = block["claims"]["truth_frame_residual_is_attributed"]
            self.assertTrue(truth_claim["clears"])
            self.assertTrue(truth_claim["baseline_identity_ok"])
            self.assertTrue(truth_claim["candidate_identity_ok"])
            self.assertEqual(truth_claim["baseline_dominant_component"], "scoring")
            self.assertEqual(truth_claim["candidate_dominant_component"], "scoring")
            baseline_truth = block["truth_decomposition"]["baseline"]
            for key, value in TRUTH_BASELINE[seed].items():
                self.assertAlmostEqual(baseline_truth[key], value, 12, key)
            self.assertAlmostEqual(baseline_truth["gap_threshold"] + baseline_truth["gap_scoring"],
                                   baseline_truth["gap_total"], 12)
            candidate_truth = block["truth_decomposition"]["candidate"]
            for key, value in TRUTH_CANDIDATE[seed].items():
                self.assertAlmostEqual(candidate_truth[key], value, 12, key)
            self.assertAlmostEqual(candidate_truth["gap_threshold"] + candidate_truth["gap_scoring"],
                                   candidate_truth["gap_total"], 12)
            control_claim = block["claims"]["the_calibrated_control_does_not_lift"]
            self.assertTrue(control_claim["clears"])
            self.assertAlmostEqual(control_claim["candidate_minus_control"],
                                   CAND_MINUS_CONTROL[seed], 12)
            geometry = block["claims"]["the_client_geometry_variants_hold"]
            self.assertTrue(geometry["clears"])
            for name, value in GEOMETRY[seed].items():
                self.assertAlmostEqual(geometry["variants"][name]["candidate_pooled"], value, 6)
                self.assertTrue(geometry["variants"][name]["above_absolute"])
                self.assertTrue(geometry["variants"][name]["no_harm"])
            self.assertAlmostEqual(geometry["diagnostic_only"]["client_rotate_+5"]["candidate_pooled"],
                                   ROT5[seed], 6)

    def test_the_bounded_receipt_passed_under_its_ceiling(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], "cad0ed23f8f025b41d937e8fe7066272bc94f439")
        self.assertEqual(receipt["git_dirty"], False)
        self.assertLess(receipt["elapsed_seconds"], 3600)
        self.assertEqual(receipt["elapsed_seconds"], 1959.588)
        self.assertLess(receipt["peak_job_commit_bytes"], 3072 * 1024 * 1024)
        self.assertEqual(receipt["peak_job_commit_bytes"], 2759106560)
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-214", card)
        self.assertIn("calibrated-mixture-reader-holds-ood", card)
        self.assertIn("runs/exp214-generalization-job.json", card)
        self.assertIn("the kill does not close the ground", card.lower())


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and forty", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(ninety-six)", state)
        self.assertIn("EXP-214", state)
        self.assertIn("runs/suite-checkpoint-r181-job.json", state)
        self.assertIn("passed `4,231` tests in `466.131` s at `87fe652` with `git_dirty: false`", state)
        self.assertIn("differs from `87fe652` only by receipt and citation files", state)
        self.assertIn("`4,231` tests in `461.552` s at `75481d5` with `git_dirty: false`", state)
        self.assertIn("`4,231` tests in `466.897` s at `6f024ce` with `git_dirty: false`", state)
        self.assertIn("`4,225` tests in `467.016` s at `8b5b01b` with `git_dirty: false`", state)
        for path in (README, GOALS, CARDS):
            self.assertIn("EXP-214", path.read_text(encoding="utf-8"))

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
