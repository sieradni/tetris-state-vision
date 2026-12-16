"""EXP-215's verdict, pinned: rotation augmentation closes the rotated gap but fails the clean claim.

The pre-registered card trains the EXP-212 frame head with label-preserving rotation augmentation uniform in
`[-8, 8]` degrees (seed `215000 + epoch`) feeding the EXP-214 calibrated-mixture reader, with the same `840` fit
boards, `120` held-out decision boards, control form and `logit > 0` inference. On three seeds the candidate
closes the rotation gap (`client_rotate_+5` learned pooled `0.910922`/`0.930153`/`0.957892` against baseline
`0.722689`/`0.727723`/`0.731937`, frame error `0.327427`/`0.223510`/`0.218354` against `0.601968`/`0.665269`/
`0.609275` cells), keeps the control and clean frame error, but refuses the clean-population claim (clean pooled
`0.915730`/`0.914941`/`0.921413` against baseline `0.956647`/`0.946244`/`0.969402`) and the geometry-variant
claim (`aspect_0.92` and `aspect_1.08` harm exceeds `0.030`). Attribution is
`rotation-augmented-frame-gap-closed-clean-short`, `void` is `false` and the kill does not fire. Attempt 1
(`runs/exp215-rotation-frame-attempt1*`) measured every variant arm in the baseline frame (V-428) and is kept
but not used.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp215-rotation-frame.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
BUG_LOG = ROOT / "docs" / "BUG_LOG.md"
CHANGELOG = ROOT / "CHANGELOG.md"
SCRIPT = ROOT / "scripts" / "exp215_rotation_frame.py"
RECEIPT = ROOT / "runs" / "exp215-rotation-frame-job.json"
SEEDS = ("0", "1", "2")
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
HEAD = "d0363a4b67426c45ac5efb145432936c2e8e6f58"
ATTR = "rotation-augmented-frame-gap-closed-clean-short"
POOLED = {"0": 0.915730, "1": 0.914941, "2": 0.921413}
BASELINE = {"0": 0.956647, "1": 0.946244, "2": 0.969402}
CONTROL = {"0": 0.010820, "1": 0.002033, "2": 0.017047}
CAND_MINUS_CONTROL = {"0": 0.904910, "1": 0.912907, "2": 0.904366}
BASE_ORACLE = {"0": 0.958018, "1": 0.960227, "2": 0.970327}
CAND_ORACLE = {"0": 0.964733, "1": 0.960395, "2": 0.969247}
FRAME_BASE = {"0": 0.225122, "1": 0.261093, "2": 0.234896}
FRAME_CAND = {"0": 0.256490, "1": 0.324573, "2": 0.279792}
FRAME_P95 = {"0": 0.365199, "1": 0.556155, "2": 0.380031}
FRAME_P99 = {"0": 0.406595, "1": 0.584043, "2": 0.460736}
ROT5_CAND = {"0": 0.910922, "1": 0.930153, "2": 0.957892}
ROT5_BASE = {"0": 0.722689, "1": 0.727723, "2": 0.731937}
ROT5_IMP = {"0": 0.188233, "1": 0.202429, "2": 0.225955}
ROT5_FRAME_CAND = {"0": 0.327427, "1": 0.223510, "2": 0.218354}
ROT5_FRAME_BASE = {"0": 0.601968, "1": 0.665269, "2": 0.609275}
ROTM5_CAND = {"0": 0.927080, "1": 0.953554, "2": 0.933218}
ROTM5_BASE = {"0": 0.676053, "1": 0.641478, "2": 0.704080}
ROTM5_IMP = {"0": 0.251027, "1": 0.312076, "2": 0.229138}
ROTM5_FRAME_CAND = {"0": 0.264952, "1": 0.228786, "2": 0.251949}
ROTM5_FRAME_BASE = {"0": 0.658984, "1": 0.672929, "2": 0.641386}
ROT8_CAND = {"0": 0.919292, "1": 0.940152, "2": 0.939615}
ROT8_BASE = {"0": 0.553186, "1": 0.565559, "2": 0.573238}
ROT8_FRAME_CAND = {"0": 0.403413, "1": 0.406048, "2": 0.308284}
ROT8_FRAME_BASE = {"0": 1.067650, "1": 1.032519, "2": 1.055537}
ROT8_TRUTH_CAND = {"0": 0.965974, "1": 0.963363, "2": 0.969818}
ROT8_TRUTH_BASE = {"0": 0.963075, "1": 0.963733, "2": 0.972057}
ASP92_CAND = {"0": 0.893490, "1": 0.896897, "2": 0.917612}
ASP92_BASE = {"0": 0.961098, "1": 0.944240, "2": 0.970456}
ASP108_CAND = {"0": 0.886330, "1": 0.915743, "2": 0.926239}
ASP108_BASE = {"0": 0.960000, "1": 0.938890, "2": 0.964658}
ASP92_SHORT = {"0": 0.067608, "1": 0.047343, "2": 0.052844}
ASP108_SHORT = {"0": 0.073670, "1": 0.023147, "2": 0.038420}
ROTP2_CAND = {"0": 0.950251, "1": 0.955253, "2": 0.950974}
ROTP2_BASE = {"0": 0.942431, "1": 0.925862, "2": 0.951971}
ROTM2_CAND = {"0": 0.948014, "1": 0.946966, "2": 0.942924}
ROTM2_BASE = {"0": 0.933673, "1": 0.901299, "2": 0.953986}
GEOM_NO_HARM = {
    "0": {"aspect_0.92": False, "aspect_1.08": False,
          "client_rotate_+2": True, "client_rotate_-2": True},
    "1": {"aspect_0.92": False, "aspect_1.08": True,
          "client_rotate_+2": True, "client_rotate_-2": True},
    "2": {"aspect_0.92": False, "aspect_1.08": False,
          "client_rotate_+2": True, "client_rotate_-2": True},
}
ACC50_FOURWIDE = {"0": 0.945000, "1": 0.937500, "2": 0.960000}
CLAIMS = ("the_rotation_augmented_frame_closes_the_rotation_gap",
          "the_clean_population_is_kept",
          "the_geometry_variants_hold",
          "the_control_does_not_lift",
          "the_frame_error_is_kept_on_clean_boards")
VERDICTS = {
    "the_rotation_augmented_frame_closes_the_rotation_gap": "met",
    "the_clean_population_is_kept": "refused",
    "the_geometry_variants_hold": "refused",
    "the_control_does_not_lift": "met",
    "the_frame_error_is_kept_on_clean_boards": "met",
}
GATES = ("base_pooled_reproduced", "base_board_median_reproduced",
         "base_client_median_reproduced", "decision_population_is_120_boards",
         "fit_population_is_840_boards", "frame_is_deterministic",
         "reader_is_deterministic", "baseline_reproduces_exp214")
FIGURES = ("0.915730", "0.914941", "0.921413", "0.956647", "0.946244", "0.969402",
           "0.560030", "0.540030", "0.010820", "0.002033", "0.017047", "0.904910",
           "0.912907", "0.904366", "0.958018", "0.960227", "0.970327", "0.964733",
           "0.960395", "0.969247", "0.910922", "0.930153", "0.957892", "0.722689",
           "0.727723", "0.731937", "0.188233", "0.202429", "0.225955", "0.327427",
           "0.223510", "0.218354", "0.601968", "0.665269", "0.609275", "0.927080",
           "0.953554", "0.933218", "0.676053", "0.641478", "0.704080", "0.251027",
           "0.312076", "0.229138", "0.264952", "0.228786", "0.251949", "0.658984",
           "0.672929", "0.641386", "0.919292", "0.940152", "0.939615", "0.553186",
           "0.565559", "0.573238", "0.403413", "0.406048", "0.308284", "1.067650",
           "1.032519", "1.055537", "0.965974", "0.963363", "0.969818", "0.963075",
           "0.963733", "0.972057", "0.893490", "0.896897", "0.917612", "0.961098",
           "0.944240", "0.970456", "0.886330", "0.915743", "0.926239", "0.960000",
           "0.938890", "0.964658", "0.067608", "0.047343", "0.052844", "0.073670",
           "0.023147", "0.038420", "0.030", "0.950251", "0.955253", "0.950974",
           "0.942431", "0.925862", "0.951971", "0.948014", "0.946966", "0.942924",
           "0.933673", "0.901299", "0.953986", "0.945000", "0.937500", "0.895509",
           "0.950000", "0.900000", "0.256490", "0.324573", "0.279792", "0.225122",
           "0.261093", "0.234896", "0.365199", "0.556155", "0.380031", "0.406595",
           "0.584043", "0.460736")


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-215 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_frame_head_trains_on_rotations(self):
        source = SCRIPT.read_text(encoding="utf-8")
        for phrase in ("ROTATION_DEG = 8.0", "AUG_SEED = 215000",
                       "P95_BAR = 0.900000", "P99_BAR = 0.800000",
                       "ACC_P50_BAR = 0.950000", "ACC_P95_BAR = 0.900000",
                       "TRUTH_BAR = 0.950000", "GEOMETRY_ABSOLUTE_BAR = 0.850000",
                       "GEOMETRY_HARM_MARGIN = 0.030",
                       "def rotate_batch(inputs, targets, padded, angles_deg):",
                       "def train_frame_aug(inputs, targets, factors, pitches, padded, arm):",
                       "angles = (torch.rand(count, generator=angle_generator)*2-1)*ROTATION_DEG",
                       "def summarise(per_seed, seeds):",
                       'attribution = "rotation-augmented-frame-gap-closed-clean-short"'):
            self.assertIn(phrase, source, phrase)
        for claim in CLAIMS:
            self.assertIn(claim, source, claim)

    def test_the_variant_arms_use_their_own_rectified_frames(self):
        # V-428: attempt 1 rectified every learned-frame arm in the baseline geometry.
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('for mode in ("learned", "truth"):', source)
        self.assertIn("arm_geos = {", source)
        self.assertIn('"baseline": vbase if mode == "learned" else vgeo', source)
        self.assertIn('"candidate": vpred if mode == "learned" else vgeo', source)
        self.assertIn('"control": vctrl if mode == "learned" else vgeo', source)
        self.assertIn("e.resize_rectify(vprepared[k], arm_geos[arm][k])", source)
        self.assertNotIn("geos[0][k]", source)

    def test_the_report_records_the_real_verdict(self):
        report = load()
        self.assertEqual(report["experiment"], "EXP-215")
        self.assertEqual(report["void"], False)
        self.assertEqual(report["kill_fired"], False)
        self.assertEqual(report["attribution"], ATTR)
        self.assertEqual(report["verdicts"], VERDICTS)
        self.assertEqual(report["git"]["head"], HEAD)
        self.assertEqual(report["git"]["dirty"], False)
        for claim in CLAIMS:
            self.assertEqual(report["aggregation"][claim]["met"],
                             VERDICTS[claim] == "met", claim)
        self.assertAlmostEqual(report["bar"]["banked"], 0.5400303927057506, 12)
        self.assertAlmostEqual(report["bar"]["pooled_bar"], 0.5600303927057506, 12)
        self.assertEqual(report["bar"]["rotation_deg"], 8.0)
        self.assertEqual(report["bar"]["aug_seed"], 215000)
        self.assertFalse(any(report["bar"]["kill"].values()) and report["kill_fired"])
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertEqual(set(block["gates"]), set(GATES))
            self.assertTrue(all(block["gates"].values()), seed)
            totals = block["totals"]
            self.assertAlmostEqual(totals["base"], 0.4556379977009091, 12)
            self.assertAlmostEqual(totals["baseline"], BASELINE[seed], 5)
            self.assertAlmostEqual(totals["candidate"], POOLED[seed], 5)
            self.assertAlmostEqual(totals["control"], CONTROL[seed], 5)
            self.assertAlmostEqual(totals["baseline_oracle"], BASE_ORACLE[seed], 5)
            self.assertAlmostEqual(totals["candidate_oracle"], CAND_ORACLE[seed], 5)
            localisation = block["localisation"]
            self.assertAlmostEqual(localisation["baseline_median_cells"], FRAME_BASE[seed], 5)
            self.assertAlmostEqual(localisation["learned_median_cells"], FRAME_CAND[seed], 5)
            self.assertAlmostEqual(localisation["learned_quantiles"]["p95"], FRAME_P95[seed], 5)
            self.assertAlmostEqual(localisation["learned_quantiles"]["p99"], FRAME_P99[seed], 5)
            for claim in CLAIMS:
                self.assertEqual(block["claims"][claim]["clears"],
                                 VERDICTS[claim] == "met", (seed, claim))
            rotation = block["claims"]["the_rotation_augmented_frame_closes_the_rotation_gap"]
            for name, cand, base, imp, frame_cand, frame_base in (
                    ("client_rotate_+5", ROT5_CAND, ROT5_BASE, ROT5_IMP,
                     ROT5_FRAME_CAND, ROT5_FRAME_BASE),
                    ("client_rotate_-5", ROTM5_CAND, ROTM5_BASE, ROTM5_IMP,
                     ROTM5_FRAME_CAND, ROTM5_FRAME_BASE)):
                variant = rotation["variants"][name]
                self.assertAlmostEqual(variant["candidate_pooled"], cand[seed], 5)
                self.assertAlmostEqual(variant["baseline_pooled"], base[seed], 5)
                self.assertAlmostEqual(variant["improvement"], imp[seed], 5)
                self.assertAlmostEqual(variant["candidate_frame_median_cells"],
                                       frame_cand[seed], 5)
                self.assertAlmostEqual(variant["baseline_frame_median_cells"],
                                       frame_base[seed], 5)
                self.assertTrue(variant["above_bar"])
                self.assertTrue(variant["improves"])
                self.assertTrue(variant["frame_clears"])
            clean = block["claims"]["the_clean_population_is_kept"]
            self.assertFalse(clean["clears"])
            self.assertAlmostEqual(clean["pooled"], POOLED[seed], 5)
            self.assertAlmostEqual(clean["baseline_pooled"], BASELINE[seed], 5)
            self.assertTrue(clean["pooled_beats_banked"])
            self.assertFalse(clean["pooled_within_harm"])
            self.assertTrue(clean["no_client_p50_below_banked"])
            self.assertAlmostEqual(clean["client_accuracy_p50"]["realmatch_fourwide"],
                                   ACC50_FOURWIDE[seed], 5)
            self.assertEqual(clean["accuracy_p50_clears"]["realmatch_fourwide"],
                             seed == "2")
            self.assertAlmostEqual(clean["client_p95"]["realmatch_fourwide"],
                                   0.900282 if seed == "0" else
                                   (0.895509 if seed == "1" else 0.923077), 5)
            self.assertEqual(clean["p95_clears"]["realmatch_fourwide"], seed != "1")
            geometry = block["claims"]["the_geometry_variants_hold"]
            self.assertFalse(geometry["clears"])
            for name, cand, base, short in (
                    ("aspect_0.92", ASP92_CAND, ASP92_BASE, ASP92_SHORT),
                    ("aspect_1.08", ASP108_CAND, ASP108_BASE, ASP108_SHORT)):
                variant = geometry["variants"][name]
                self.assertAlmostEqual(variant["candidate_pooled"], cand[seed], 5)
                self.assertAlmostEqual(variant["baseline_pooled"], base[seed], 5)
                self.assertAlmostEqual(-variant["difference"], short[seed], 5)
                self.assertTrue(variant["above_absolute"])
                self.assertEqual(variant["no_harm"], GEOM_NO_HARM[seed][name])
            for name, cand, base in (
                    ("client_rotate_+2", ROTP2_CAND, ROTP2_BASE),
                    ("client_rotate_-2", ROTM2_CAND, ROTM2_BASE)):
                variant = geometry["variants"][name]
                self.assertAlmostEqual(variant["candidate_pooled"], cand[seed], 5)
                self.assertAlmostEqual(variant["baseline_pooled"], base[seed], 5)
                self.assertTrue(variant["no_harm"])
            control = block["claims"]["the_control_does_not_lift"]
            self.assertTrue(control["clears"])
            self.assertAlmostEqual(control["pooled"], CONTROL[seed], 5)
            self.assertAlmostEqual(control["candidate_minus_control"],
                                   CAND_MINUS_CONTROL[seed], 5)
            frame = block["claims"]["the_frame_error_is_kept_on_clean_boards"]
            self.assertTrue(frame["clears"])
            self.assertAlmostEqual(frame["baseline_median_cells"], FRAME_BASE[seed], 5)
            self.assertAlmostEqual(frame["candidate_median_cells"], FRAME_CAND[seed], 5)
            self.assertAlmostEqual(frame["candidate_quantiles"]["p95"],
                                   FRAME_P95[seed], 5)
            self.assertAlmostEqual(frame["candidate_quantiles"]["p99"],
                                   FRAME_P99[seed], 5)
            variants = block["client_variants"]
            for name, cand, base, frame_cand, frame_base in (
                    ("client_rotate_+8", ROT8_CAND, ROT8_BASE,
                     ROT8_FRAME_CAND, ROT8_FRAME_BASE),):
                variant = variants[name]
                self.assertAlmostEqual(variant["learned"]["candidate"]["pooled"],
                                       cand[seed], 5)
                self.assertAlmostEqual(variant["learned"]["baseline"]["pooled"],
                                       base[seed], 5)
                self.assertAlmostEqual(variant["frame"]["candidate_median_cells"],
                                       frame_cand[seed], 5)
                self.assertAlmostEqual(variant["frame"]["baseline_median_cells"],
                                       frame_base[seed], 5)
                self.assertAlmostEqual(variant["truth"]["candidate"]["pooled"],
                                       ROT8_TRUTH_CAND[seed], 5)
                self.assertAlmostEqual(variant["truth"]["baseline"]["pooled"],
                                       ROT8_TRUTH_BASE[seed], 5)
            self.assertFalse(any(block["kill"].values()), seed)

    def test_the_bounded_receipt_and_the_defect_record(self):
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["git_head"], HEAD)
        self.assertEqual(receipt["git_dirty"], False)
        self.assertEqual(receipt["elapsed_seconds"], 2742.33)
        self.assertEqual(receipt["peak_job_commit_bytes"], 4140982272)
        self.assertLess(receipt["peak_job_commit_bytes"], 5632 * 1024 * 1024)
        self.assertEqual(receipt["launch_budget"]["verdict"], "launch-budget-admitted")
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-215", card)
        self.assertIn(ATTR, card)
        self.assertIn("runs/exp215-rotation-frame-job.json", card)
        self.assertIn("runs/exp215-rotation-frame-attempt1", card)
        self.assertIn("V-428", card)
        self.assertIn("the kill does not fire", card.lower())
        bug_log = BUG_LOG.read_text(encoding="utf-8")
        self.assertIn("## V-428", bug_log)
        self.assertIn("baseline frame", bug_log)
        self.assertIn("runs/exp215-rotation-frame-attempt1", bug_log)
        changelog = CHANGELOG.read_text(encoding="utf-8")
        self.assertIn("EXP-215", changelog)
        self.assertIn("V-428", changelog)


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and forty-one",
                      DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(ninety-seven)", state)
        self.assertIn("EXP-215", state)
        self.assertIn("runs/suite-checkpoint-r187-job.json", state)
        self.assertIn("runs/suite-checkpoint-r185-job.json", state)
        self.assertIn("runs/suite-checkpoint-r184-job.json", state)
        for path in (README, GOALS, CARDS, CHANGELOG, BUG_LOG):
            self.assertIn("EXP-215", path.read_text(encoding="utf-8"))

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
