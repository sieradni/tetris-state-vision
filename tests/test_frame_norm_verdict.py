"""EXP-212's verdict, pinned: a palette-normalised frame head localises fourwide; the fourtris read stays short.

The pre-registered card changes one input path from EXP-211: the frame head sees the prepared padded image resized
to `192 x 216` with per-image per-channel standardisation (each channel minus its image mean, divided by its image
standard deviation plus `1e-3`), and both frame heads train `60` epochs (cosine). The architecture, loss, targets
(`840` fit boards a seed from `TRAIN_CLIENTS_V4`), read head and `120` held-out real-match decision boards are
EXP-211's. On three seeds the learned-frame reader reads pooled F1 `0.833269`/`0.667787`/`0.797546` against the
`0.560030` bar (banked `0.540030`), with client medians `fourtris` `0.857143`/`0.229391`/`0.641711`, `fourwide`
`0.891813`/`0.935065`/`0.931818` and `blueprint` `0.857143`/`0.748703`/`0.871381`; `fourwide` AUROC is
`0.981916`/`0.989311`/`0.988366` and the control reads `0.003152`/`0.006506`/`0.050458`. Learned frame error falls
from `4.008605` cells to `0.225122`/`0.261093`/`0.234896`, with `fourwide` at `0.219478`/`0.180815`/`0.442744`
cells against frozen `6.599661`. At the truth frame the read head reads `0.986493`/`0.989189`/`0.985792` pooled
(`fourwide` `0.960000`/`0.966275`/`0.953463`). Claim `2` (fourwide localisation) and claim `3` (control) are met;
claim `1` is refused overall because `fourtris` is harmed in seeds `1` and `2` (`0.229391`/`0.641711` against banked
`0.708277`/`0.701795`), even though pooled clears the bar and `fourwide` beats its banked target in every seed. The
kill does not close the ground: the decomposition gives `frame_component_pooled` `0.153224`/`0.321402`/`0.188246`,
and per-client frame components `fourtris` `0.240721`/`0.757348`/`0.405619` against `fourwide`
`0.064782`/`0.041362`/`0.027496`, with `fourtris` reading `1.000000` pooled at the truth frame but
`0.758921`/`0.242652`/`0.594381` at the learned frame. `src/` takes nothing.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "exp212-frame-norm.json"
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
DIRECTION = ROOT / "docs" / "DIRECTION.md"
README = ROOT / "README.md"
GOALS = ROOT / "docs" / "CORE_GOALS.md"
SCRIPT = ROOT / "scripts" / "exp212_frame_norm.py"
RECEIPT = ROOT / "runs" / "exp212-frame-norm-job.json"
SEEDS = ("0", "1", "2")
POOLED = {"0": 0.8332691567192916, "1": 0.6677867725675881, "2": 0.7975460122699386}
ORACLE = {"0": 0.9864928909952607, "1": 0.9891885469882381, "2": 0.9857920909306179}
CONTROL = {"0": 0.003152443143436163, "1": 0.006505576208178439, "2": 0.05045769144898415}
FOURTRIS = {"0": 0.8571428571428572, "1": 0.22939068100358423, "2": 0.6417112299465241}
FOURWIDE = {"0": 0.8918128654970761, "1": 0.9350649350649352, "2": 0.9318181818181819}
BLUEPRINT = {"0": 0.8571428571428571, "1": 0.748702742772424, "2": 0.8713813068651779}
FOURWIDE_AUROC = {"0": 0.9819163694691786, "1": 0.9893107932202093, "2": 0.9883663858827665}
FRAME = {"0": 0.22512240707874298, "1": 0.26109321415424347, "2": 0.23489614576101303}
FROZEN = 4.008604526519775
CONTROL_FRAME = {"0": 1.1171363592147827, "1": 0.8857611417770386, "2": 0.9974018633365631}
FOURTRIS_FRAME = {"0": 0.20579416304826736, "1": 0.2588093429803848, "2": 0.19133981317281723}
FOURWIDE_FRAME = {"0": 0.21947822719812393, "1": 0.18081527948379517, "2": 0.4427440017461777}
BLUEPRINT_FRAME = {"0": 0.28406646847724915, "1": 0.4050345867872238, "2": 0.22881001234054565}
FOURWIDE_FROZEN = 6.599661111831665
ORACLE_FOURWIDE = {"0": 0.9600000000000001, "1": 0.9662751042061387, "2": 0.9534632034632033}
BANKED = 0.5400303927057506
BAR = 0.5600303927057506
BANKED_FOURWIDE = {"0": 0.401248, "1": 0.40483, "2": 0.390751}
BANKED_FOURTRIS = {"0": 0.708277, "1": 0.702022, "2": 0.701795}
FOURTRIS_POOLED = {"0": 0.7589208006962578, "1": 0.2426516572858036, "2": 0.594381468703795}
FOURTRIS_AUROC = {"0": 0.9785883967841346, "1": 0.7898016248443935, "2": 0.9731657081752063}
FRAME_COMPONENT = {"0": 0.15322373427596914, "1": 0.32140177442065, "2": 0.18824607866067933}
READ_COMPONENT = {"0": 0.4464624982895101, "1": 0.4491581542824875, "2": 0.44576169822486733}
READER_VS_BANKED = {"0": 0.293238764013541, "1": 0.12775637986183752, "2": 0.257515619564188}
ORACLE_MINUS_EXP210 = {"0": 0.2912036840781467, "1": 0.3593802277810404, "2": 0.389778246796473}
CLIENT_FRAME_COMPONENT = {
    "realmatch_fourtris": {"0": 0.2407214175506116, "1": 0.7573483427141964, "2": 0.40561853129620495},
    "realmatch_fourwide": {"0": 0.06478189263554912, "1": 0.04136174513939461, "2": 0.027495711531999922},
    "realmatch_blueprint": {"0": 0.16964404259140065, "1": 0.3503480278422274, "2": 0.1839185033054388},
}
EXP210_ORACLE = {"0": 0.695289206917114, "1": 0.6298083192071977, "2": 0.5960138441341449}
FOURWIDE_POOLED = {"0": 0.8943421949556918, "1": 0.9251700680272108, "2": 0.9298813376483279}

FIGURES = ("0.833269", "0.667787", "0.797546", "0.986493", "0.989189", "0.985792",
           "0.003152", "0.006506", "0.050458", "0.225122", "0.261093", "0.234896",
           "0.219478", "0.180815", "0.442744", "0.891813", "0.935065", "0.931818",
           "0.857143", "0.229391", "0.641711", "0.748703", "0.871381")


def load():
    if not REPORT.is_file():
        raise unittest.SkipTest("the EXP-212 report is not committed yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


class InstrumentTests(unittest.TestCase):
    def test_the_frame_input_is_standardised_and_the_heads_are_learned(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def frame_input(prepared):", source)
        self.assertIn("per-image per-channel standardised", source)
        self.assertIn("class FrameNet", source)
        self.assertIn("class Reader", source)
        self.assertIn("FRAME_EPOCHS = 60", source)
        self.assertIn("if arm == \"control\":", source)
        report = load()
        self.assertFalse(report["void"])
        self.assertIn("frozen checkpoint's predicted lattice is not an input to the candidate",
                      report["shipping_frame"])
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertTrue(all(block["gates"].values()), block["gates"])
            self.assertTrue(block["gates"]["frame_is_deterministic"])
            self.assertTrue(block["gates"]["reader_is_deterministic"])
            self.assertAlmostEqual(block["detail"]["base"]["pooled"], 0.4556379977009091, 12)
            self.assertAlmostEqual(block["detail"]["base"]["board_median"], 0.39801980198019804, 9)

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
        self.assertTrue(receipt["git_head"].startswith("8ce9e4d"))
        self.assertEqual(receipt["memory_bytes"], 3072 * 1024 ** 2)
        self.assertLessEqual(receipt["peak_job_commit_bytes"], receipt["memory_bytes"])
        self.assertLessEqual(receipt["elapsed_seconds"], 3600.0)


class MeasurementTests(unittest.TestCase):
    def test_the_three_seed_table_matches_the_report(self):
        report = load()
        for seed in SEEDS:
            block = report["seeds"][seed]
            self.assertAlmostEqual(block["totals"]["reader"], POOLED[seed], 12)
            self.assertAlmostEqual(block["totals"]["oracle"], ORACLE[seed], 12)
            self.assertAlmostEqual(block["totals"]["control"], CONTROL[seed], 12)
            self.assertAlmostEqual(block["detail"]["reader"]["client_median"]["realmatch_fourtris"],
                                   FOURTRIS[seed], 12)
            self.assertAlmostEqual(block["detail"]["reader"]["client_median"]["realmatch_fourwide"],
                                   FOURWIDE[seed], 12)
            self.assertAlmostEqual(block["detail"]["reader"]["client_median"]["realmatch_blueprint"],
                                   BLUEPRINT[seed], 12)
            self.assertAlmostEqual(block["detail"]["reader"]["client_auroc"]["realmatch_fourwide"],
                                   FOURWIDE_AUROC[seed], 12)
            self.assertAlmostEqual(block["detail"]["reader"]["client_pooled"]["realmatch_fourtris"],
                                   FOURTRIS_POOLED[seed], 6)
            self.assertAlmostEqual(block["detail"]["reader"]["client_pooled"]["realmatch_fourwide"],
                                   FOURWIDE_POOLED[seed], 12)
            self.assertAlmostEqual(block["detail"]["reader"]["client_auroc"]["realmatch_fourtris"],
                                   FOURTRIS_AUROC[seed], 12)
            self.assertAlmostEqual(block["detail"]["oracle"]["client_median"]["realmatch_fourwide"],
                                   ORACLE_FOURWIDE[seed], 12)
            localisation = block["localisation"]
            self.assertAlmostEqual(localisation["learned_median_cells"], FRAME[seed], 12)
            self.assertAlmostEqual(localisation["frozen_median_cells"], FROZEN, 9)
            self.assertAlmostEqual(localisation["control_median_cells"], CONTROL_FRAME[seed], 12)
            self.assertAlmostEqual(localisation["per_client_median_cells"]["realmatch_fourtris"],
                                   FOURTRIS_FRAME[seed], 12)
            self.assertAlmostEqual(localisation["per_client_median_cells"]["realmatch_fourwide"],
                                   FOURWIDE_FRAME[seed], 12)
            self.assertAlmostEqual(localisation["per_client_median_cells"]["realmatch_blueprint"],
                                   BLUEPRINT_FRAME[seed], 12)
            self.assertAlmostEqual(localisation["frozen_per_client_median_cells"]["realmatch_fourwide"],
                                   FOURWIDE_FROZEN, 9)
            self.assertGreaterEqual(FOURWIDE[seed], BANKED_FOURWIDE[seed])
            self.assertGreaterEqual(POOLED[seed], BAR)
            self.assertLessEqual(localisation["fourwide_median_cells"], 0.50)
            self.assertTrue(localisation["fourwide_clears"])
            self.assertTrue(localisation["clears"])

    def test_the_claims_and_decomposition_match_the_report(self):
        report = load()
        self.assertEqual(report["void"], False)
        self.assertEqual(report["attribution"], "frame-norm-lifts-fourwide-read-short")
        self.assertEqual(report["verdicts"],
                         {"the_frame_reader_clears_the_banked_bar": "refused",
                          "the_frame_head_localises_fourwide": "met",
                          "the_control_does_not_lift": "met"})
        clears = {"0": True, "1": False, "2": False}
        for seed in SEEDS:
            block = report["seeds"][seed]
            claim = block["claims"]["the_frame_reader_clears_the_banked_bar"]
            self.assertTrue(claim["pooled_beats_banked"])
            self.assertAlmostEqual(claim["pooled"], POOLED[seed], 12)
            self.assertAlmostEqual(claim["banked"], BANKED, 12)
            self.assertAlmostEqual(claim["bar"], BAR, 12)
            self.assertTrue(claim["fourwide_not_harmed"])
            self.assertTrue(claim["fourwide_above_chance"])
            self.assertEqual(claim["no_client_harmed"], seed == "0")
            self.assertEqual(claim["clears"], clears[seed])
            self.assertAlmostEqual(claim["fourwide_change_vs_banked"],
                                   FOURWIDE[seed] - BANKED_FOURWIDE[seed], 9)
            self.assertAlmostEqual(claim["client_median_change_vs_banked"]["realmatch_fourtris"],
                                   FOURTRIS[seed] - BANKED_FOURTRIS[seed], 9)
            localisation = block["claims"]["the_frame_head_localises_fourwide"]
            self.assertTrue(localisation["clears"])
            self.assertTrue(localisation["fourwide_clears"])
            control = block["claims"]["the_control_does_not_lift"]
            self.assertTrue(control["clears"])
            self.assertAlmostEqual(control["reader_minus_control"], POOLED[seed] - CONTROL[seed], 9)
            decomposition = block["decomposition"]
            self.assertAlmostEqual(decomposition["frame_component_pooled"], FRAME_COMPONENT[seed], 12)
            self.assertAlmostEqual(decomposition["read_component_vs_banked_pooled"], READ_COMPONENT[seed], 12)
            self.assertAlmostEqual(decomposition["reader_vs_banked_pooled"], READER_VS_BANKED[seed], 12)
            self.assertAlmostEqual(decomposition["oracle_minus_exp210_oracle_pooled"],
                                   ORACLE_MINUS_EXP210[seed], 12)
            self.assertAlmostEqual(ORACLE[seed] - EXP210_ORACLE[seed], ORACLE_MINUS_EXP210[seed], 12)
            self.assertAlmostEqual(ORACLE[seed] - POOLED[seed], FRAME_COMPONENT[seed], 12)
            for name, values in CLIENT_FRAME_COMPONENT.items():
                self.assertAlmostEqual(decomposition["per_client_frame_component_pooled"][name],
                                       values[seed], 12)
        self.assertEqual(report["aggregation"]["the_frame_reader_clears_the_banked_bar"]["met"], False)
        self.assertEqual(report["aggregation"]["the_frame_head_localises_fourwide"]["met"], True)
        self.assertEqual(report["aggregation"]["the_control_does_not_lift"]["met"], True)
        card = CARDS.read_text(encoding="utf-8")
        self.assertIn("## EXP-212", card)
        self.assertIn("the ground stays open", card.lower())


class VerdictTests(unittest.TestCase):
    def test_the_pages_agree_to_six_decimals(self):
        for path in (CARDS, DIRECTION, STATE, README, GOALS):
            text = path.read_text(encoding="utf-8")
            for figure in FIGURES:
                self.assertIn(figure, text, f"{path.name} {figure}")

    def test_the_entry_points_name_the_newest_ground(self):
        self.assertIn("addendum one hundred and thirty-eight", DIRECTION.read_text(encoding="utf-8"))
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("(ninety-four)", state)
        self.assertIn("EXP-212", state)
        for path in (README, GOALS, CARDS):
            self.assertIn("EXP-212", path.read_text(encoding="utf-8"))

    def test_the_closed_grounds_stay_closed(self):
        state = STATE.read_text(encoding="utf-8")
        self.assertIn("receptive-field axis is closed", state)
        self.assertIn("capacity ground is **closed**", state)
        self.assertIn("a per-board risk **fitted** on the fit boards", state)
        self.assertIn("the abstention ground is closed", state)
        self.assertLessEqual(len(state.splitlines()), 400)


if __name__ == "__main__":
    unittest.main()
