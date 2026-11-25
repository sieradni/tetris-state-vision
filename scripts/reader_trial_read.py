"""Stage 2 of the reader trial (EXP-018, EXP-019): the gate triad and the coverage curve.

Stage 1 is `train_m2_stream.py --corpus v4b`; this reads the finished fit's checkpoint and scores
its dense locked-occupancy read on two declared populations:

- the **training mix** (diagnostic): the same `12` groups x `3` views the trainer probes, on the
  run's own seed;
- the **held-out client split** (deciding): every *read-admissible* development client of the
  admitted population, `HELDOUT_PER_CLIENT` cases each, every one declared `held_out`.  Read
  admissibility is a declared population rule, not a per-run surprise: a client enters the deciding
  population only when its effective cell band, computed from its own geometry at the reader's
  input side, is at or above the reader's own label floor.  A client below that floor carries no
  cell the instrument can label by construction, so it is reported with its measured band and kept
  out of the population rather than counted as an exclusion (EXP-019).

No training, no search and no threshold fit.  The three figures are the declared gate triad:
F1 at the fixed `0.0` crossing, the best value over a declared sweep (separation, never the gate),
and the label-free per-board figure (`otsu_board`, each board decided at its own crossing).  The
coverage curve separates "wrong" from "not determined" by abstaining on boards whose own read is
not separated, and it reads no label.

`--plan` resolves the whole contract - populations, budgets, report keys - without importing torch,
so the card's promises can be checked without running the trial.  The scored path refuses to run
outside a bounded job.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

TRIAL = "EXP-018"
SPACE = "v4b"
CORPUS_SUMMARY = ROOT/"docs/corpus-v4b-audit.json"
# The bar is the repository's predeclared per-cell threshold, imported rather than restated.
from percell_gate import CELL_F1_THRESHOLD  # noqa: E402

CELL_BAR = CELL_F1_THRESHOLD
# EXP-023 reports what adaptation costs the mix it came from.  The floor is a declared
# diagnostic, never part of the adaptation verdict: the probe asks what these clients' pixels
# support, and a reader that reaches the bar on them has answered even if it forgot the mix.
RETENTION_FLOOR = 0.60
TRAIN_GROUPS = 12
HELDOUT_PER_CLIENT = 5
HELDOUT_GROUP_SCAN = 256
# A declared grid, not a fit: `0.0` is the gate and the sweep only reports separation.
SWEEP = tuple(round(-1.0+0.05*index, 4) for index in range(41))
# Declared label-free abstention floors, in logits, on the board's own occupied/empty gap.
COVERAGE_FLOORS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
BUDGETS = {
    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 2, "threads": 1},
    "fit": {"memory_mib": 4096, "wall_seconds": 3600, "work_items": 512, "threads": 1},
    # 36 training boards + 20 held-out + the 20-board untrained control.
    "read": {"memory_mib": 4096, "wall_seconds": 1800,
             "work_items": TRAIN_GROUPS*3+HELDOUT_PER_CLIENT*4*2, "threads": 1},
}
FIT_STEPS = 512
FIT_INTERNAL_WALL = 1800
# The reader's own label floor, in prepared pixels: `targets_for` sets `readable_scale` only when
# ``min(|u|, |v|) >= 10`` on the board lattice, and an unreadable board has no known cell at all.
READ_CELL_FLOOR_PX = 10
MAX_SIDE = 512
# One registry entry per pre-registered trial.  `EXP-018` keeps the values its card declared and its
# receipts were produced under (`cell_floor_px: None` means every development client is in, which is
# exactly the population that card enumerated).  `EXP-019` is the budget and admission correction:
# its fit stop is priced from the measured v4b step cost, and its deciding population is filtered by
# the reader's own label floor.  A card's numbers live here so `--plan` and the scored read cannot
# drift from the card's prose.
TRIALS = {
    "EXP-018": {"steps": FIT_STEPS, "fit_internal_wall": FIT_INTERNAL_WALL,
                "cell_floor_px": None, "budgets": BUDGETS},
    "EXP-019": {"steps": FIT_STEPS, "fit_internal_wall": 2400,
                "cell_floor_px": READ_CELL_FLOOR_PX,
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 2,
                                "threads": 1},
                    "fit": {"memory_mib": 4096, "wall_seconds": 3000, "work_items": FIT_STEPS,
                            "threads": 1},
                    # 36 training boards + 15 held-out + the 15-board untrained control.
                    "read": {"memory_mib": 4096, "wall_seconds": 1200,
                             "work_items": TRAIN_GROUPS*3+HELDOUT_PER_CLIENT*3*2, "threads": 1},
                }},
    # EXP-020 changes one declared number: the training budget.  `runs/exp019-fit-job.json` completed
    # `512` steps in `1,886.686` s, and the read then landed `0.023176` below the bar on the mix it
    # trained on with every gate green.  `1,024` steps at the measured constant rate is the cheapest
    # decisive test of whether that gap is a budget bound; the population, rule, gates, bar, control
    # and read are EXP-019's, unchanged.  Priced in the card from the measured `3.9` s slowest step.
    "EXP-020": {"steps": 1024, "fit_internal_wall": 4800,
                "cell_floor_px": READ_CELL_FLOOR_PX,
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 2,
                                "threads": 1},
                    "fit": {"memory_mib": 4096, "wall_seconds": 6000, "work_items": 1024,
                            "threads": 1},
                    "read": {"memory_mib": 4096, "wall_seconds": 1200,
                             "work_items": TRAIN_GROUPS*3+HELDOUT_PER_CLIENT*3*2, "threads": 1},
                }},
    # EXP-021 finishes EXP-020's experiment; it changes no scientific variable.  EXP-020's fit was
    # killed by the runner's wall clock when the machine suspended (`runs/exp020-fit-job.json`,
    # `wall_timeout`, exit `124`, `8,021.305` s, no summary), leaving a committed step-`192`
    # snapshot and no verdict.  The same `1,024` constant-rate steps are therefore executed as four
    # bounded segments that continue that snapshot; `fit_internal_wall` is now a per-segment stop and
    # `budgets.fit` is the per-segment runner envelope (`256` steps at a time).
    "EXP-021": {"steps": 1024, "fit_internal_wall": 1300,
                "cell_floor_px": READ_CELL_FLOOR_PX,
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 2,
                                "threads": 1},
                    "fit": {"memory_mib": 4096, "wall_seconds": 1600, "work_items": 256,
                            "threads": 1},
                    "read": {"memory_mib": 4096, "wall_seconds": 1200,
                             "work_items": TRAIN_GROUPS*3+HELDOUT_PER_CLIENT*3*2, "threads": 1},
                }},
    # EXP-022 keeps EXP-021's budget and every read-side declaration and corrects one construction
    # rule: the reader's own `10` px floor now admits the *training* stream too (V-236), so a v4
    # drawing that labels no cell is skipped rather than handed to the trainer.  The correction
    # changes the frozen catalogue (and archives the samplers, V-237), so the fit is a fresh
    # trajectory from step `0`, not a continuation; `fit_internal_wall` and `budgets.fit` are
    # per-segment numbers exactly as in EXP-021.
    "EXP-022": {"steps": 1024, "fit_internal_wall": 1300,
                "cell_floor_px": READ_CELL_FLOOR_PX,
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 2,
                                "threads": 1},
                    "fit": {"memory_mib": 4096, "wall_seconds": 1600, "work_items": 256,
                            "threads": 1},
                    "read": {"memory_mib": 4096, "wall_seconds": 1200,
                             "work_items": TRAIN_GROUPS*3+HELDOUT_PER_CLIENT*3*2, "threads": 1},
                }},
    # EXP-023 answers the question EXP-022 could not: when the reader is *given* the three held-out
    # clients' appearance, do their pixels support the bar?  It is an upper-bound probe, not a
    # transfer claim.  The arm's training stream draws the development split's own clients (corpus
    # `v4a`, group offset 64, past every group the read enumerates), so no scored board is trained
    # on; the read then scores the same `15` boards against the same `0.70` bar.  A pass prices the
    # EXP-022 deficit as appearance transfer; a fail implicates capacity or objective instead.
    # `EXP-023E` is the one-step extension declared before either run exists: one further
    # `256`-step segment warm-started from the primary checkpoint, used only when the primary is
    # short, and read on the same population with the same gates and bar.  Its source digest is
    # resolved from the primary run's own summary at read time, so the lineage is checked rather
    # than asserted.
    "EXP-023": {"steps": 256, "fit_internal_wall": 1300,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "adaptation",
                "adaptation": {"corpus": "v4a", "group_offset": 64,
                               "source_run": "runs/exp022-fit-4",
                               "source_weights_sha256":
                                   "b1233bca1476aa431666d48d3888286d23213f56fab54548d30a87d6412ccd34",
                               "primary_of": None},
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 2,
                                "threads": 1},
                    "fit": {"memory_mib": 4096, "wall_seconds": 1600, "work_items": 256,
                            "threads": 1},
                    "read": {"memory_mib": 4096, "wall_seconds": 1200,
                             "work_items": TRAIN_GROUPS*3+HELDOUT_PER_CLIENT*3*2, "threads": 1},
                }},
    "EXP-023E": {"steps": 256, "fit_internal_wall": 1300,
                 "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "adaptation",
                 "adaptation": {"corpus": "v4a", "group_offset": 64,
                                "source_run": "runs/exp023-fit",
                                "source_weights_sha256": None, "primary_of": "EXP-023"},
                 "budgets": {
                     "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 2,
                                 "threads": 1},
                     "fit": {"memory_mib": 4096, "wall_seconds": 1600, "work_items": 256,
                             "threads": 1},
                     "read": {"memory_mib": 4096, "wall_seconds": 1200,
                              "work_items": TRAIN_GROUPS*3+HELDOUT_PER_CLIENT*3*2,
                              "threads": 1},
                 }},
    # EXP-024 is the first arm that can *transfer* rather than demonstrate: EXP-023 showed the
    # deficit is appearance, so this arm removes the client's own inks from training and reads the
    # untouched `15` boards.  Retention is a deciding gate here, not a reported side number: `pass`
    # needs the held-out population *and* the mix at or above `0.70`.  The generator axis is declared
    # as `v4r` (the v4b space and training split with seven piece inks and one garbage ink drawn per
    # drawing from the whole admitted pool), and `appearance_identity` proves from the ledger that the
    # axis was exercised and that only admitted training clients were trained.
    "EXP-024": {"steps": 256, "fit_internal_wall": 1300,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "retention",
                "appearance": {"corpus": "v4r", "pool": "ALL_CLIENTS_V4B",
                               "piece_inks": 7, "min_randomized_fraction": 0.5},
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 2,
                                "threads": 1},
                    "fit": {"memory_mib": 4096, "wall_seconds": 1600, "work_items": 256,
                            "threads": 1},
                    "read": {"memory_mib": 4096, "wall_seconds": 1200,
                             "work_items": TRAIN_GROUPS*3+HELDOUT_PER_CLIENT*3*2, "threads": 1},
                }},
    # EXP-025 is the declared last arm for ink randomization: EXP-024 showed the axis is exercised
    # and close at `256` steps (`0.605918` mix, `0.675127` held-out, both best-swept within `0.02` of
    # the bar), so this card spends the full `1,024`-step budget warm-started from that checkpoint.
    # Same populations, same bar, same read instrument and the same both-populations rule; if both
    # terms still miss, the axis is retired rather than extended again.
    "EXP-025": {"steps": 1024, "fit_internal_wall": 2500,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "retention",
                "appearance": {"corpus": "v4r", "pool": "ALL_CLIENTS_V4B",
                               "piece_inks": 7, "min_randomized_fraction": 0.5},
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 2,
                                "threads": 1},
                    "fit": {"memory_mib": 4096, "wall_seconds": 2600, "work_items": 1024,
                            "threads": 1},
                    "read": {"memory_mib": 4096, "wall_seconds": 1200,
                             "work_items": TRAIN_GROUPS*3+HELDOUT_PER_CLIENT*3*2, "threads": 1},
                }},
    # EXP-026 is the last appearance-stream arm: EXP-025 showed pure randomization fits the mix and
    # does not transfer, so the mixed axis keeps the client's own ink on a declared half of the
    # drawings and draws the pool on the other half. Same populations, bar, rule and read instrument;
    # `pass` again needs both terms at or above `0.70`.
    "EXP-026": {"steps": 1024, "fit_internal_wall": 2500,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "retention",
                "appearance": {"corpus": "v4m", "pool": "ALL_CLIENTS_V4B",
                               "piece_inks": 7, "keep_client_ink": 0.5,
                               "min_randomized_fraction": 0.45,
                               "max_randomized_fraction": 0.55},
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 2,
                                "threads": 1},
                    "fit": {"memory_mib": 4096, "wall_seconds": 2600, "work_items": 1024,
                            "threads": 1},
                    "read": {"memory_mib": 4096, "wall_seconds": 1200,
                             "work_items": TRAIN_GROUPS*3+HELDOUT_PER_CLIENT*3*2, "threads": 1},
                }},
    # EXP-027 is a read, not a training arm: it scores the frozen EXP-026 checkpoint on the same
    # `15` held-out boards under a paired ink intervention.  Each board is rendered three times -
    # its own ink, one fixed training client's palette, and one unseen audit client's palette - so
    # the declared `0.02` F1 jump from the training palette decides whether appearance carries
    # usable information, and the unseen palette prices the contrast-only reading.  `steps` names
    # the source run's budget; nothing is trained here, and `scripts/reader_paired_read.py` is the
    # instrument that applies this entry.
    "EXP-027": {"steps": 1024, "fit_internal_wall": 2500,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "paired",
                "paired": {"source_run": "runs/exp026-fit",
                           "source_weights_sha256":
                               "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
                           "source_read": "runs/exp026-read.json",
                           "training_palette_client": "access_hc_v4",
                           "diagnostic_palette_client": "stream_dark_v4",
                           "jump_floor": 0.02,
                           "conditions": ["own", "training_palette", "unseen_palette"]},
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 3,
                                "threads": 1},
                    # 15 pairs x 3 conditions; no training and no untrained control.
                    "read": {"memory_mib": 4096, "wall_seconds": 1200, "work_items": 45,
                             "threads": 1},
                }},
    # EXP-028 is the second read on the same frozen checkpoint: each of the `15` held-out boards
    # is rendered three times with only the nine declared *non-ink* appearance fields substituted -
    # its own look, one training client's look, and one unseen audit client's look - so the
    # declared `0.02` F1 jump decides whether appearance outside the ink carries usable
    # information.  The board keeps its own eight inks, continuous draw, layout, capture side and
    # cell geometry.  Nothing is trained; `scripts/reader_appearance_read.py` is the instrument.
    "EXP-028": {"steps": 1024, "fit_internal_wall": 2500,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "appearance",
                "appearance": {"source_run": "runs/exp026-fit",
                               "source_weights_sha256":
                                   "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
                               "source_read": "runs/exp026-read.json",
                               "training_appearance_client": "access_hc_v4",
                               "diagnostic_appearance_client": "stream_dark_v4",
                               "jump_floor": 0.02,
                               "conditions": ["own", "training_appearance",
                                              "unseen_appearance"]},
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 3,
                                "threads": 1},
                    # 15 triples x 3 conditions; no training and no untrained control.
                    "read": {"memory_mib": 4096, "wall_seconds": 1200, "work_items": 45,
                             "threads": 1},
                }},
    # EXP-029 prices the registration term every appearance arm held fixed.  Every read from
    # EXP-022 to EXP-028 scored its cells at the checkpoint's own predicted lattice, and the
    # training receipts record what that lattice is worth on the deciding split:
    # `runs/exp026-fit/summary.json` reports `development.mean_geometry_error_cells = 3.048582`,
    # worse than its own untrained initialisation (`2.238397`) and twelve times the `0.25`-cell
    # bar, while M48 measured that a `2.48`-cell displacement takes a fixed read from `0.974763`
    # to `0.037152`.  This read therefore scores the same frozen bytes twice - the model's own
    # lattice and the granted target lattice - with the prepared pixels held byte-identical, so
    # the delta is the registration term alone.  Nothing is trained and no threshold enters the
    # record; `scripts/reader_lattice_read.py` is the instrument.
    "EXP-029": {"steps": 1024, "fit_internal_wall": 2500,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "lattice",
                "lattice": {"source_run": "runs/exp026-fit",
                            "source_weights_sha256":
                                "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
                            "source_read": "runs/exp026-read.json",
                            "jump_floor": 0.02, "conditions": ["own", "oracle"],
                            "journal": "runs/exp029-read.json"},
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 3,
                                "threads": 1},
                    # 36 mix boards + 15 held-out boards, two conditions each: 102 boards.
                    "read": {"memory_mib": 4096, "wall_seconds": 1200, "work_items": 102,
                             "threads": 1},
                }},
    # EXP-030 prices the mechanism EXP-029 could only bound.  Granting the target lattice moved the
    # held-out read to `0.898894`, but no mechanism in the record predicts a lattice; the one the
    # programme has is the deterministic board-box plus column-consensus stage measured at `0.329`
    # cells on its own population.  This read forces the same frozen reader's lattice to that stage's
    # basis on the deciding boards, with the oracle carried from EXP-029 as a ceiling that never
    # decides.  The stage is a measurement instrument: nothing is fitted on these rows and nothing
    # enters the inference path; a pass makes it the admissible teacher for a learned canonicalizer.
    "EXP-030": {"steps": 1024, "fit_internal_wall": 2500,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "stage",
                "stage": {"source_run": "runs/exp026-fit",
                          "source_weights_sha256":
                              "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
                          "source_read": "runs/exp029-read.json", "own_f1": 0.656766,
                          "jump_floor": 0.02, "conditions": ["own", "stage", "oracle"],
                          "detector": "box_search.detect_box",
                          "consensus": "column_consensus.anchor_lattice",
                          "expected_mean_cells": 0.329, "sanity_ceiling_cells": 1.5,
                          "journal": "runs/exp030-read.json"},
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 3,
                                "threads": 1},
                    # 15 held-out boards x 3 conditions; no training and no mix population.
                    "read": {"memory_mib": 4096, "wall_seconds": 1200, "work_items": 45,
                             "threads": 1},
                }},
    # EXP-031 closes the adjudication EXP-030 left open.  EXP-030's stage arm moved the held-out read
    # `0.656766` -> `0.847703` and its own basis-sanity gate refused it on a `1.5`-cell constant
    # (V-244, open).  The control is not a threshold but a wrong convention: the stage's basis is
    # rebuilt from the same anchors with `u` and `v` exchanged, so a genuine geometry mechanism
    # lifts only the arm whose basis is the board's.  The stage must reproduce EXP-030's `0.847703`
    # to `1e-9` and the swapped arm must not clear the floor for the verdict to be `stage-confirmed`.
    "EXP-031": {"steps": 1024, "fit_internal_wall": 2500,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "convention",
                "convention": {"source_run": "runs/exp026-fit",
                               "source_weights_sha256":
                                   "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
                               "source_read": "runs/exp030-read.json",
                               "own_f1": 0.656766, "stage_f1": 0.847703,
                               "jump_floor": 0.02,
                               "conditions": ["own", "stage", "flipped", "oracle"],
                               "build": ("the stage's own anchored basis with u and v exchanged, "
                                         "same origin, same pixels"),
                               "rule": ("confirmed only when stage-own >= 0.02 and "
                                        "flipped-own < 0.02"),
                               "minimum_separation_cells": 1.0,
                               "journal": "runs/exp031-read.json"},
                "budgets": {
                    "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 3,
                                "threads": 1},
                    # 15 held-out boards x 4 conditions; no training and no mix population.
                    "read": {"memory_mib": 4096, "wall_seconds": 1200, "work_items": 60,
                             "threads": 1},
                }},
    # EXP-032 is the ranked next mechanism the confirmed stage made admissible: a learned student of
    # the deterministic stage.  It sees only prepared pixels, is trained only on training drawings
    # against the stage's basis as teacher (504 drawings: 36 declared training rows x 14 render
    # seeds), and is scored on the same 15 held-out boards as own `0.656766`, stage `0.847703` and
    # oracle `0.898894`.  It earns the standing read only by beating `0.847703` by the declared `0.02`
    # floor with every gate green; the residual it is aimed at is `0.051191`.
    "EXP-032": {"steps": 1024, "fit_internal_wall": 2500,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "student",
                "student": {"source_run": "runs/exp026-fit",
                            "source_weights_sha256":
                                "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
                            "source_read": "runs/exp031-read.json",
                            "own_f1": 0.656766, "stage_f1": 0.847703, "oracle_f1": 0.898894,
                            "residual": 0.051191, "jump_floor": 0.02,
                            "conditions": ["own", "stage", "student", "oracle"],
                            "teacher": "box_search.detect_box + column_consensus.anchor_lattice",
                            "loss": "mean per-cell basis distance in target cells",
                            "resolution": [96, 192], "train_seed": 20261026,
                            "render_seeds": [0, 11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121,
                                             132, 143],
                            "epochs": 14, "batch": 16, "lr": 0.003,
                            "head": "global", "prior": "single",
                            "rule": ("confirmed only when student-stage >= 0.02 with every gate "
                                     "green"),
                            "journal": "runs/exp032-read.json",
                            "weights": "runs/exp032-student/weights.pt"},
                "budgets": {
                    "profile": {"memory_mib": 6144, "wall_seconds": 900, "work_items": 3,
                                "threads": 1},
                    # one training fit over 504 drawings plus 60 held-out reads.
                    "read": {"memory_mib": 6144, "wall_seconds": 1800, "work_items": 1,
                             "threads": 1},
                }},
    # EXP-033 replaces EXP-032, whose fit diverged (V-247): the recorded loss curve runs 46.9 -> 18-29
    # and never approaches the teacher, so its 0.268507 measures a broken optimisation, not the
    # mechanism.  The repair is declared here, not chosen after seeing a number: the promise of a
    # 504-drawing fit is that it can *memorise* the teacher, so the card adds an optimisation gate on
    # the training drawings themselves (<= 0.75 cells), a spatial head (a global average pool discards
    # the position the basis is made of), the median prior over training labels rather than one
    # sample, and a third of the learning rate for twice the epochs.  The deciding rule is unchanged.
    "EXP-033": {"steps": 1024, "fit_internal_wall": 2500,
                "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "student",
                "student": {"source_run": "runs/exp026-fit",
                            "source_weights_sha256":
                                "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
                            "source_read": "runs/exp032-read.json",
                            "own_f1": 0.656766, "stage_f1": 0.847703, "oracle_f1": 0.898894,
                            "residual": 0.051191, "jump_floor": 0.02,
                            "conditions": ["own", "stage", "student", "oracle"],
                            "teacher": "box_search.detect_box + column_consensus.anchor_lattice",
                            "loss": "mean per-cell basis distance in target cells",
                            "resolution": [96, 192], "train_seed": 20261026,
                            "render_seeds": [0, 11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121,
                                             132, 143],
                            "epochs": 24, "batch": 16, "lr": 0.0008,
                            "head": "spatial", "prior": "median", "fit_ceiling_cells": 0.75,
                            "rule": ("confirmed only when student-stage >= 0.02 with every gate "
                                     "green"),
                            "journal": "runs/exp033-read.json",
                            "weights": "runs/exp033-student/weights.pt"},
                "budgets": {
                    "profile": {"memory_mib": 6144, "wall_seconds": 900, "work_items": 3,
                                "threads": 1},
                    "read": {"memory_mib": 6144, "wall_seconds": 1800, "work_items": 1,
                             "threads": 1},
                }},
}
REPORT_KEYS = (
    "trial", "space", "seed", "checkpoint", "identity", "populations", "budgets",
    "train", "heldout", "control", "coverage_curve", "gates", "decision", "status",
    "limitations",
)
POPULATION_KEYS = (
    "cases", "excluded", "clients", "known_cells", "occupied_cells", "prevalence",
    "true_positive", "false_positive", "false_negative", "f1_at_zero", "f1_best_swept",
    "swept_threshold", "f1_label_free_per_board", "f1_all_empty_baseline", "exact_boards",
    "board_exact_rate", "by_client",
)


def _split_groups(split):
    if SPACE == "v4b":
        from holdout_v4 import split_groups
    else:
        from holdout import split_groups
    return split_groups(split)


def dev_clients(space=SPACE):
    """The admitted population's development clients, from the committed client declarations."""
    if space == "v4b":
        from clients_v4 import DEV_CLIENTS_V4B as declared
    else:
        from clients_v4 import DEV_CLIENTS_V4 as declared
    return tuple(sorted(declared, key=lambda client: client.name))


def client_cell_band(client, max_side=MAX_SIDE):
    """The effective cell the reader would see, from the client's geometry alone.

    ``prepare_image`` only ever scales a capture *down* to ``max_side``, so the prepared band is the
    saved-capture band times that factor.  This is the same quantity `targets_for` compares with
    ``READ_CELL_FLOOR_PX`` when it decides whether a board is readable at all, computed without a
    render, a model or torch.
    """
    from tetris_vision.render_v4 import declared_effective_cell
    return declared_effective_cell(client) * min(1.0, max_side/max(client.capture, 1))


def read_population_rule(trial=TRIAL, space=SPACE):
    """Every development client, its measured band, and whether the declared rule admits it.

    A client whose band is below the reader's label floor cannot contribute a scored board, so the
    honest place to say so is population construction - not a per-case exclusion discovered after a
    training run.  The rule is a declared number (``READ_CELL_FLOOR_PX``), the band is derived from
    the client's own geometry, and the result is printed by ``--plan`` before any run exists.
    """
    floor = TRIALS[trial]["cell_floor_px"]
    rows = []
    for client in dev_clients(space):
        band = client_cell_band(client)
        rows.append({"client": client.name, "band_px": round(band, 3),
                     "held_out": bool(client.held_out),
                     "admitted": floor is None or band >= floor})
    return {"cell_floor_px": floor, "clients": rows,
            "admitted": [row["client"] for row in rows if row["admitted"]],
            "below_floor": [{"client": row["client"], "band_px": row["band_px"]}
                            for row in rows if not row["admitted"]]}


def training_population(groups=TRAIN_GROUPS):
    """The trainer's own probe population: ``groups`` x ``3`` views of the training split."""
    start = _split_groups("training")[0]
    return tuple({"split": "training", "group_index": start+group, "view": view,
                  "name": f"training-{group}-v{view}"}
                 for group in range(groups) for view in (0, 1, 2))


def heldout_population(per_client=HELDOUT_PER_CLIENT, trial=TRIAL):
    """Every read-admissible development client, enumerated, never inferred."""
    if SPACE == "v4b":
        from holdout_v4 import local_group as index_of
    else:
        from holdout import local_group as index_of
    from m2_stream_v4 import sample_client_v4

    names = tuple(read_population_rule(trial)["admitted"])
    if not names:
        raise ValueError("the declared read-population rule admits no development client")
    counts, rows = {name: 0 for name in names}, []
    for group_index in list(_split_groups("development"))[:HELDOUT_GROUP_SCAN]:
        for view in (0, 1, 2):
            client = sample_client_v4(index_of("development", group_index), view, "development",
                                      space=SPACE)
            if client.name not in counts or counts[client.name] >= per_client:
                continue
            counts[client.name] += 1
            rows.append({"split": "development", "group_index": group_index, "view": view,
                         "client": client.name, "held_out": bool(client.held_out),
                         "name": f"dev-{group_index}-v{view}"})
        if all(value >= per_client for value in counts.values()):
            break
    short = {name: value for name, value in counts.items() if value < per_client}
    if short:
        raise ValueError(f"the held-out population is short: {short}")
    return tuple(rows)


def plan(seed=20261026, trial=TRIAL):
    """The resolved contract the card states, computed without a render, a model or torch."""
    declared = TRIALS[trial]
    train, heldout = training_population(), heldout_population(trial=trial)
    rule = read_population_rule(trial)
    return {
        "trial": trial, "space": SPACE, "seed": seed,
        "cell_bar": CELL_BAR, "sweep": list(SWEEP), "coverage_floors": list(COVERAGE_FLOORS),
        "fit": {"steps": declared["steps"],
                "internal_wall_seconds": declared["fit_internal_wall"],
                "model": "accuracy",
                "corpus": (TRIALS[trial].get("appearance", {}).get("corpus")
                           or TRIALS[trial].get("adaptation", {}).get("corpus", SPACE)),
                "capture_max_side": MAX_SIDE,
                "evaluate_every": 128, "development_groups": 8, "threads": 1},
        "populations": {"training": len(train), "heldout": len(heldout),
                        "training_cases": [dict(row) for row in train],
                        "heldout_cases": [dict(row) for row in heldout],
                        # The declared rule and its measurement, so a reader can see that the
                        # deciding population contains no board that is empty by construction.
                        "read_population_rule": rule},
        "heldout_clients": sorted({row["client"] for row in heldout}),
        "budgets": declared["budgets"],
        "verdict_rule": declared.get("verdict_rule", "transfer"),
        "retention_floor": RETENTION_FLOOR,
        "adaptation": declared.get("adaptation"),
        "appearance": declared.get("appearance"),
        "paired": declared.get("paired"),
        "report_keys": list(REPORT_KEYS), "population_keys": list(POPULATION_KEYS),
        "corpus_summary": str(CORPUS_SUMMARY.relative_to(ROOT)),
    }


# --- pure scoring arithmetic ---------------------------------------------------------------

def cell_counts(logits, labels, shift=0.0):
    """(tp, fp, fn) over the known cells at a crossing of ``shift``; no label enters the decision."""
    if len(logits) != len(labels):
        raise ValueError("one label per known cell required")
    true_positive = false_positive = false_negative = 0
    for value, label in zip(logits, labels):
        predicted = value-shift > 0
        if predicted and label:
            true_positive += 1
        elif predicted:
            false_positive += 1
        elif label:
            false_negative += 1
    return true_positive, false_positive, false_negative


def f1(true_positive, false_positive, false_negative):
    denominator = 2*true_positive+false_positive+false_negative
    return None if denominator == 0 else 2*true_positive/denominator


def swept_best(boards, sweep=SWEEP):
    """Best pooled F1 over the declared grid; a separation diagnostic, never the gate."""
    values = [f1(*_pooled(boards, shift)) for shift in sweep]
    scored = [(value, shift) for value, shift in zip(values, sweep) if value is not None]
    if not scored:
        raise ValueError("swept F1 needs occupied or predicted cells")
    best = max(scored, key=lambda pair: (pair[0], -abs(pair[1])))
    return best[0], best[1]


def coverage_point(records, floor):
    """Coverage and exactness above a declared label-free confidence floor."""
    accepted = [row for row in records if not row["degenerate"] and row["confidence"] >= floor]
    exact = sum(1 for row in accepted if row["exact"])
    return {"floor": floor, "coverage": round(len(accepted)/len(records), 6) if records else None,
            "boards": len(accepted), "exact_boards": exact,
            "exactness": round(exact/len(accepted), 6) if accepted else None,
            "known_cells": sum(row["known_cells"] for row in accepted)}


def coverage_curve(records, floors=COVERAGE_FLOORS):
    return [coverage_point(records, floor) for floor in floors]


def adaptation_gate(run, summary, trial, heldout_boards):
    """The declared adaptation contract, checked against the run's own artifacts.

    A warm-started arm is a different claim from a fresh one, so the read refuses to score it
    on the command line's word: the corpus is the declared one, the saved initial tensors are
    the declared source's weights, every training drawing came from the declared development
    clients, and **no board the read scores was ever trained on** (compared by the render's own
    pixel digest).  The extension resolves its source digest from the primary run's summary.
    """
    declared = TRIALS[trial].get("adaptation")
    if declared is None:
        return None
    arguments = summary.get("arguments", {})
    origin = summary.get("initial_weights_from") or {}
    contract = summary.get("recovery_contract", {})
    source_weights = declared.get("source_weights_sha256")
    if source_weights is None:
        primary = TRIALS[declared["primary_of"]]["adaptation"]["source_run"]
        source_weights = _summary(Path(primary)).get("checkpoint_sha256")
    rows = [json.loads(line) for line in
            (Path(run)/"training.jsonl").read_text(encoding="utf-8").splitlines() if line]
    trained_clients = sorted({row.get("client") for row in rows})
    trained_hashes = {row.get("image_pixels_sha256") for row in rows}
    read_hashes = {board.get("pixels_sha256") for board in heldout_boards}
    expected_clients = sorted({row["client"] for row in heldout_population(trial=trial)})
    checks = {
        "corpus": (arguments.get("corpus") == declared["corpus"]
                   and contract.get("corpus") == declared["corpus"]),
        "source_run": str(origin.get("run", "")).replace("\\", "/")
            .endswith(declared["source_run"]),
        "source_weights": origin.get("weights_sha256") == source_weights,
        "trained_clients": trained_clients == expected_clients,
        "read_boards_unseen": bool(read_hashes) and not (trained_hashes & read_hashes),
        "step_budget": summary.get("steps") == TRIALS[trial]["steps"],
    }
    return {"passed": all(checks.values()), "checks": checks,
            "detail": (f"corpus {arguments.get('corpus')}; "
                       f"trained clients {len(trained_clients)}; "
                       f"read boards trained on {len(trained_hashes & read_hashes)}")}


def appearance_gate(run, summary, trial):
    """The declared generator axis, checked against the run's own ledger.

    The claim EXP-024 makes is that the reader trained on drawings whose inks came from the whole
    admitted pool and not from the drawing client.  That is verified here, not trusted: every row
    carries an ``ink_draw`` with the pool's digest, every colour is a member of the live pool, at
    least the declared fraction of drawings differ from their client's own palette, the axis is
    exercised with more than one palette, and the trained clients are exactly the training split's
    (so no held-out client and no development drawing is in the stream).
    """
    declared = TRIALS[trial].get("appearance")
    if declared is None:
        return None
    from m2_stream_v4 import admitted_ink_pool, ink_mode_for
    from tetris_vision.clients_v4 import CLIENTS_BY_NAME_V4B, TRAIN_CLIENTS_V4B, DEV_CLIENTS_V4B, palette_v4

    pool = admitted_ink_pool()
    piece_set, garbage_set = set(pool["pieces"]), set(pool["garbage"])
    rows = [json.loads(line) for line in
            (Path(run)/"training.jsonl").read_text(encoding="utf-8").splitlines() if line]
    trained_clients = sorted({row.get("client") for row in rows})
    expected_clients = sorted({client.name for client in TRAIN_CLIENTS_V4B})
    heldout_names = {client.name for client in DEV_CLIENTS_V4B}
    draws, members, differing, pool_rows = [], True, 0, 0
    for row in rows:
        ink = row.get("ink_draw") or {}
        pieces, garbage = ink.get("pieces"), ink.get("garbage")
        mode = ink.get("mode", "pool")
        if ink.get("pool_sha256") != pool["sha256"] or type(pieces) is not list:
            members = False
            continue
        if declared.get("keep_client_ink", 0.0) > 0.0:
            # The mixed axis is only a declared axis if its coin decides the mode: recompute it from
            # the run seed and the slot the ledger records instead of trusting the row's own label.
            # The row's own ``seed`` is the per-group scene base seed, not the run seed, so the coin
            # is taken from the summary's arguments.
            run_seed, group, view = summary.get("arguments", {}).get("seed"), \
                row.get("group_index"), row.get("view")
            if run_seed is None or group is None or view is None:
                members = False
            elif mode != ink_mode_for(run_seed, group, view, declared["keep_client_ink"]):
                members = False
        draws.append(tuple(pieces))
        if mode == "pool":
            pool_rows += 1
            if not (set(pieces) <= piece_set and garbage in garbage_set):
                members = False
            own = palette_v4(CLIENTS_BY_NAME_V4B[row["client"]])["pieces"]
            if tuple(pieces) != tuple(own):
                differing += 1
        elif mode == "client":
            # A client-mode row must carry exactly the client draw's own palette, so the mixed axis
            # cannot smuggle pool colours into the half it declares as the client's.
            recorded = (row.get("appearance_draw") or {}).get("palette_pieces")
            if recorded is None or list(pieces) != list(recorded):
                members = False
        else:
            members = False
    fraction = pool_rows/len(rows) if rows else 0.0
    arguments = summary.get("arguments", {})
    contract = summary.get("recovery_contract", {})
    checks = {
        "corpus": arguments.get("corpus") == declared["corpus"]
                  and contract.get("corpus") == declared["corpus"],
        "pool_membership": bool(rows) and members,
        "axis_exercised": len(set(draws)) > 1
                          and declared["min_randomized_fraction"] <= fraction
                          <= declared.get("max_randomized_fraction", 1.0)
                          and (declared["min_randomized_fraction"] > 0.0 or fraction > 0.0),
        "trained_clients": trained_clients == expected_clients,
        "heldout_absent": not (set(trained_clients) & heldout_names),
        "step_budget": summary.get("steps") == TRIALS[trial]["steps"],
    }
    return {"passed": all(checks.values()), "checks": checks,
            "detail": (f"corpus {arguments.get('corpus')}; {len(rows)} drawings; "
                       f"{len(set(draws))} distinct ink palettes; "
                       f"pool-drawn fraction {round(fraction, 4)}")}


def population_report(name, boards, excluded_rows=()):
    """One population's declared block; every key is computed here, none is copied.

    ``excluded_rows`` is the population's measured exclusion list: a case the reader cannot score at
    its own input scale is counted here, never averaged into a metric and never a vacuous ``exact``.
    """
    excluded_rows = tuple(excluded_rows)
    excluded = len(excluded_rows)
    known = sum(len(board["logits"]) for board in boards)
    labels = [label for board in boards for label in board["labels"]]
    occupied = sum(1 for label in labels if label)
    tp, fp, fn = _pooled(boards, 0.0)
    # A population can have no scorable board at all once its exclusions are measured; then every
    # cell metric is null rather than a vacuous sweep over nothing (V-229).
    best, threshold = swept_best(boards) if boards else (None, None)
    per_board = _pooled(boards, None)
    by_client = {}
    for board in boards:
        by_client.setdefault(board["client"], []).append(board)
    return {
        "population": name, "cases": len(boards)+excluded, "excluded": excluded,
        "excluded_cases": [case["case"] for case in excluded_rows],
        "excluded_clients": sorted({case["client"] for case in excluded_rows
                                    if case.get("client")}),
        "clients": sorted(by_client), "known_cells": known, "occupied_cells": occupied,
        "prevalence": round(occupied/known, 6) if known else None,
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
        "f1_at_zero": _round(f1(tp, fp, fn)),
        "f1_best_swept": _round(best), "swept_threshold": threshold,
        "f1_label_free_per_board": _round(f1(*per_board)),
        # The degenerate reader that predicts every cell empty: the floor any mechanism must beat.
        "f1_all_empty_baseline": 0.0 if occupied else None,
        "exact_boards": sum(1 for board in boards if board["exact_board"]),
        "board_exact_rate": (round(sum(1 for board in boards if board["exact_board"])/len(boards), 6)
                             if boards else None),
        "by_client": {client: _client_block(rows) for client, rows in sorted(by_client.items())},
    }


def _client_block(rows):
    tp, fp, fn = _pooled(rows, 0.0)
    return {"cases": len(rows), "known_cells": sum(len(row["logits"]) for row in rows),
            "true_positive": tp, "false_positive": fp, "false_negative": fn,
            "f1_at_zero": _round(f1(tp, fp, fn)),
            "f1_label_free_per_board": _round(f1(*_pooled(rows, None))),
            "board_exact_rate": round(sum(1 for row in rows if row["exact_board"])/len(rows), 6)}


def _pooled(boards_, shift):
    """Pooled counts at ``shift``; ``None`` means each board's own label-free crossing."""
    total = [0, 0, 0]
    for board in boards_:
        crossing = board["label_free_shift"] if shift is None else shift
        counts = cell_counts(board["logits"], board["labels"], crossing)
        total = [left+right for left, right in zip(total, counts)]
    return total


def _round(value):
    return None if value is None else round(value, 6)


def decide(train, heldout, gates, trial=TRIAL):
    """The pre-declared rule: one verdict, named conditions, no post-hoc threshold."""
    failed = [name for name, gate in gates.items() if not gate["passed"]]
    if failed:
        return {"verdict": "refused", "reasons": failed,
                "rule": "a correctness or coverage gate failed, so no metric is claimable"}
    if TRIALS[trial].get("verdict_rule") == "retention":
        mix, held = train["f1_at_zero"], heldout["f1_at_zero"]
        mix_ok = mix is not None and mix >= CELL_BAR
        held_ok = held is not None and held >= CELL_BAR
        detail = (f"mix {mix} and held-out {held} against {CELL_BAR}")
        if mix_ok and held_ok:
            return {"verdict": "pass", "reasons": [],
                    "rule": f"{detail}: both populations hold the bar"}
        if mix_ok:
            return {"verdict": "fit-only", "reasons": ["heldout_below_bar"],
                    "rule": (f"{detail}: randomization kept the mix and did not transfer, so this "
                             f"axis is too blunt at this budget")}
        if held_ok:
            return {"verdict": "transfer-only", "reasons": ["training_mix_below_bar"],
                    "rule": (f"{detail}: the read transferred and the mix did not hold, so the arm "
                             f"trades retention for transfer")}
        return {"verdict": "neither", "reasons": ["training_mix_below_bar",
                                                 "heldout_below_bar"],
                "rule": (f"{detail}: neither population holds the bar, so randomization at this "
                         f"budget costs more than it buys")}
    if TRIALS[trial].get("verdict_rule") == "adaptation":
        retention = {"floor": RETENTION_FLOOR, "value": train["f1_at_zero"],
                     "pass": (train["f1_at_zero"] is not None
                              and train["f1_at_zero"] >= RETENTION_FLOOR),
                     "rule": "the mix is a reported cost of adaptation, not part of the verdict"}
        adapted = heldout["f1_at_zero"]
        if adapted is None or adapted < CELL_BAR:
            return {"verdict": "not-adaptable", "reasons": ["adapted_population_below_bar"],
                    "retention": retention,
                    "rule": (f"after {TRIALS[trial]['steps']} adaptation steps the three "
                             f"held-out clients read {adapted}, below {CELL_BAR}: their pixels do "
                             f"not carry the bar at this budget, so capacity or objective is "
                             f"implicated rather than appearance transfer")}
        return {"verdict": "adaptable", "reasons": [], "retention": retention,
                "rule": (f"after {TRIALS[trial]['steps']} adaptation steps the three held-out "
                         f"clients read {adapted} at or above {CELL_BAR}: the EXP-022 deficit is "
                         f"appearance transfer, not an information or capacity bound")}
    if train["f1_at_zero"] is None or train["f1_at_zero"] < CELL_BAR:
        return {"verdict": "not-learned", "reasons": ["training_mix_below_bar"],
                "rule": (f"the reader reached {train['f1_at_zero']} F1 at 0.0 on the mix it trained on, "
                         f"below the predeclared {CELL_BAR}; an underfit names the budget, not transfer")}
    if heldout["f1_at_zero"] is None or heldout["f1_at_zero"] < CELL_BAR:
        from percell_gate import decision_mechanism
        mechanism = decision_mechanism({"nonempty": {"true_positive": heldout["true_positive"],
                                                     "false_positive": heldout["false_positive"],
                                                     "false_negative": heldout["false_negative"]}})
        return {"verdict": "no-transfer", "reasons": ["heldout_below_bar"], "mechanism": mechanism,
                "rule": (f"the reader learned its mix ({train['f1_at_zero']}) and reached "
                         f"{heldout['f1_at_zero']} on held-out clients, below {CELL_BAR}")}
    return {"verdict": "pass", "reasons": [],
            "rule": (f"training mix {train['f1_at_zero']} and held-out clients "
                     f"{heldout['f1_at_zero']} both at or above {CELL_BAR}")}


# --- owned artifacts only ------------------------------------------------------------------

def _summary(run):
    path = Path(run)/"summary.json"
    if not path.is_file():
        raise ValueError(f"{run}: a training summary is required")
    return json.loads(path.read_text())


def identity(run):
    """Derive the model/scope identity from the artifacts, never from a handwritten label."""
    summary = _summary(run)
    manifest = json.loads((Path(run)/"checkpoint"/"manifest.json").read_text())
    if manifest.get("weights_sha256") != summary.get("checkpoint_sha256"):
        raise ValueError("checkpoint bytes differ from the run's recorded weights")
    if json.loads(json.dumps(manifest.get("config"))) != json.loads(json.dumps(summary.get("config"))):
        raise ValueError("checkpoint config differs from the run contract")
    return {"run": str(run), "weights_sha256": manifest["weights_sha256"],
            "architecture": manifest.get("architecture"), "config": summary.get("config"),
            "steps": summary.get("steps"), "corpus": summary.get("arguments", {}).get("corpus"),
            "space": SPACE, "seed": summary.get("arguments", {}).get("seed"),
            "status": summary.get("status")}


def _board_from_case(model, row, case, prepare_image, targets_for, visible_window, otsu_board):
    """Score one already-rendered case; the paired read renders its own ink conditions."""
    import torch

    prepared = prepare_image(case.frame.image, max_side=512)
    target = targets_for(case.frame.state, prepared)
    with torch.no_grad():
        output = model(prepared.pixels[None], prepared.valid[None])
        raw = visible_window(output["final"]["occupancy"], target, "occupancy")
        shifted = otsu_board(raw, raw.shape[1])
    if raw.numel() != 200:
        raise ValueError("the read window is not one 10x20 board")
    known = target["known"].reshape(-1)
    if not bool(known.any()):
        # The admitted population's resolution-holdout client sits below the reader's own cell floor,
        # so the board carries no cell the image determines at the model's input scale. It is a
        # measured, counted exclusion - never a scored board, never a vacuous "exact".
        raise ValueError("no known cell at the reader's input scale")
    logits = [float(value) for value in raw.reshape(-1)[known]]
    labels = [bool(value) for value in target["occupied"].reshape(-1)[known]]
    shift = float((raw-shifted).reshape(-1)[0])
    decided = [value-shift > 0 for value in logits]
    occupied_side = [value for value, take in zip(logits, decided) if take]
    empty_side = [value for value, take in zip(logits, decided) if not take]
    degenerate = not occupied_side or not empty_side
    confidence = 0.0 if degenerate else min(occupied_side)-max(empty_side)
    return {"name": row["name"], "client": case.record["client"], "split": row["split"],
            # The render's own pixel digest, so the adaptation gate can prove the arm never
            # trained on a board this read scores.
            "pixels_sha256": case.record["image_pixels_sha256"],
            "sample_id": case.record["sample_id"], "logits": logits, "labels": labels,
            "known_cells": len(logits), "label_free_shift": shift,
            "exact": all((value > 0) == label for value, label in zip(logits, labels)),
            "exact_board": all((value-shift > 0) == label for value, label in zip(logits, labels)),
            "confidence": confidence, "degenerate": degenerate}


def _board(model, row, sample, prepare_image, targets_for, visible_window, otsu_board):
    return _board_from_case(model, row, sample(row["group_index"], row["view"], row["split"]),
                            prepare_image, targets_for, visible_window, otsu_board)


def score(run, seed=None, trial=TRIAL):
    """Score a finished fit on both declared populations and return the report body."""
    identity_block = identity(run)
    summary = _summary(run)
    seed = summary.get("arguments", {}).get("seed") if seed is None else seed
    if not isinstance(seed, int):
        raise ValueError("the run's seed is required")

    from tetris_vision.checkpoint import load_checkpoint
    from tetris_vision.losses import targets_for, visible_window
    from tetris_vision.model import otsu_board
    from tetris_vision.preprocess import prepare_image
    from m2_stream_v4 import sample_case_v4

    import torch
    from tetris_vision.model import ModelConfig, TetrisStateNet

    model, _ = load_checkpoint(Path(run)/"checkpoint")
    model.eval()
    sample = lambda group, view, split: sample_case_v4(group, view, split, seed, space=SPACE)

    def collect(scorer, rows):
        boards, excluded = [], []
        for row in rows:
            try:
                boards.append(_board(scorer, row, sample, prepare_image, targets_for,
                                     visible_window, otsu_board))
            except ValueError as error:
                excluded.append({"case": row["name"], "client": row.get("client"),
                                 "reason": str(error)})
        return boards, excluded

    # The control is the identical architecture at its untrained initialization under the run's own
    # seed: it prices what the training bought, on the same boards, with no extra run.
    torch.manual_seed(seed)
    control_model = TetrisStateNet(ModelConfig(**identity_block["config"])).eval()

    train_rows = training_population()
    heldout_rows = heldout_population(trial=trial)
    train_boards, train_excluded = collect(model, train_rows)
    heldout_boards, heldout_excluded = collect(model, heldout_rows)
    control_boards, control_excluded = collect(control_model, heldout_rows)
    control = population_report("control", control_boards, control_excluded)
    train = population_report("training", train_boards, train_excluded)
    heldout = population_report("heldout", heldout_boards, heldout_excluded)

    corpus = json.loads(CORPUS_SUMMARY.read_text()) if CORPUS_SUMMARY.is_file() else {}
    train_clients = {board["client"] for board in train_boards}
    gates = {
        # Declared only for the warm-started adaptation trials; every other trial has no
        # adaptation block and the gate is absent, not vacuously green.
        **({"adaptation_identity": adaptation_gate(run, summary, trial, heldout_boards)}
           if TRIALS[trial].get("adaptation") else {}),
        **({"appearance_identity": appearance_gate(run, summary, trial)}
           if TRIALS[trial].get("appearance") else {}),
        "corpus_valid": {"passed": corpus.get("verdict") == "corpus-valid" and
                         bool(corpus.get("population", {}).get("admitted")),
                         "detail": f"{CORPUS_SUMMARY.name}: {corpus.get('verdict')}"},
        "run_complete": {"passed": summary.get("status") == "complete" and
                         summary.get("steps") == TRIALS[trial]["steps"],
                         "detail": f"status {summary.get('status')} at {summary.get('steps')} steps"},
        "label_integrity": {"passed": not train_excluded and not heldout_excluded and
                            all(board["known_cells"] for board in train_boards+heldout_boards),
                            "detail": f"{len(train_excluded)} training and "
                                      f"{len(heldout_excluded)} held-out cases excluded"},
        "population_identity": {"passed": bool(heldout_rows) and
                                all(row["held_out"] for row in heldout_rows) and
                                not ({row["client"] for row in heldout_rows} & train_clients),
                                "detail": "held-out clients are declared held out and disjoint "
                                          "from the training mix's clients"},
        "exclusion_budget": {"passed": len(train_excluded) <= 0.1*len(train_rows) and
                             len(heldout_excluded) <= 0.1*len(heldout_rows),
                             "detail": "at most 10% of either population may be excluded"},
    }
    heldout = dict(heldout, coverage_curve=coverage_curve(heldout_boards))
    train = dict(train, coverage_curve=coverage_curve(train_boards))
    control = dict(control, coverage_curve=coverage_curve(control_boards))
    return {
        "trial": trial, "space": SPACE, "seed": seed, "checkpoint": str(Path(run)/"checkpoint"),
        "identity": identity_block, "populations": plan(seed, trial)["populations"] | {"scored": True},
        "budgets": TRIALS[trial]["budgets"], "train": train, "heldout": heldout, "control": control,
        "coverage_curve": heldout["coverage_curve"], "gates": gates,
        "decision": decide(train, heldout, gates, trial), "status": "scored",
        "limitations": [
            "Synthetic generators only: a green read is label integrity and transfer between "
            "generated clients, not real-screenshot accuracy.",
            "The coverage curve abstains on the board's own read, so it prices what the read "
            "knows, not what a deployed product would do with a later refiner.",
            f"The fit is the declared {TRIALS[trial]['steps']}-step budget; `not-learned` names the "
            "budget and is not evidence about the architecture.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="owned training run directory (stage 1)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--trial", choices=tuple(TRIALS), default=TRIAL,
                        help="the pre-registered trial whose declarations this read applies")
    parser.add_argument("--plan", action="store_true",
                        help="resolve the declared contract without a model, a render or torch")
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(plan(args.seed or 20261026, args.trial), indent=2, sort_keys=True))
        return 0
    if args.run is None or args.output is None:
        parser.error("a scored read needs --run and --output")
    from probe_model import require_bounded_job
    require_bounded_job()
    report = score(args.run, args.seed, args.trial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"trial": args.trial, "verdict": report["decision"]["verdict"],
                      "heldout_f1": report["heldout"]["f1_at_zero"]}, allow_nan=False))
    return 0 if report["decision"]["verdict"] in (
        "pass", "not-learned", "no-transfer", "adaptable", "not-adaptable",
        "fit-only", "transfer-only", "neither") else 2


if __name__ == "__main__":
    raise SystemExit(main())


TRIALS["EXP-034"] = {
    "steps": 1024, "fit_internal_wall": 2500, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "student",
    "student": {
        "source_run": "runs/exp026-fit",
        "source_weights_sha256":
            "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
        "source_read": "runs/exp034-read.json",
        "own_f1": 0.656766, "stage_f1": 0.847703, "oracle_f1": 0.898894,
        "residual": 0.051191, "jump_floor": 0.02,
        "conditions": ["own", "stage", "student", "oracle"],
        "teacher": "box_search.detect_box + column_consensus.anchor_lattice",
        "loss": "mean per-cell basis distance in target cells",
        "resolution": [96, 192], "train_seed": 20261026,
        "render_seeds": [0, 11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132, 143],
        "epochs": 24, "batch": 16, "lr": 0.001,
        "head": "spatial", "prior": "median", "mode": "correction",
        "fit_ceiling_cells": 0.75,
        "rule": "confirmed only when student-stage >= 0.02 with every gate green",
        "journal": "runs/exp034-read.json",
        "weights": "runs/exp034-student/weights.pt",
    },
    "budgets": {
        "profile": {"memory_mib": 6144, "wall_seconds": 900, "work_items": 3, "threads": 1},
        "read": {"memory_mib": 6144, "wall_seconds": 1800, "work_items": 1, "threads": 1},
    },
}


TEACHER_MIX_RULE = {
    "rule": ("no student card is admissible unless it declares a per-client teacher-error table "
             "over the declared training mix (V-249): a teacher is only a teacher where it was "
             "measured"),
    "table_key": "teacher_mix_table",
    "minimum_clients": 3,
    "required_fields": ("client", "cells", "cases"),
}


def teacher_mix_verdict(trial, loader=None):
    """V-249 made executable: does this student card declare a measured teacher on its own mix?

    Returns ``None`` for a trial that is not a student card.  For one that is, the declaration must
    name a committed table, the table must exist, and it must carry per-client cells for at least
    ``TEACHER_MIX_RULE['minimum_clients']`` clients of the declared training mix.  The check reads
    only committed declarations and committed artifacts - it never measures anything itself.
    """
    declared = TRIALS.get(trial, {}).get("student")
    if not declared:
        return None
    loader = _load_table if loader is None else loader
    table_path = declared.get(TEACHER_MIX_RULE["table_key"])
    reasons = []
    if not table_path:
        reasons.append("no_teacher_mix_table")
    rows, detail = [], ""
    if table_path:
        try:
            body = loader(table_path)
        except (OSError, ValueError) as error:
            reasons.append("teacher_mix_table_unreadable")
            detail = str(error)[:200]
            body = None
        if body is not None:
            entries = body.get("clients", body if isinstance(body, list) else [])
            if isinstance(entries, dict):
                entries = [dict(entry, client=name) for name, entry in entries.items()]
            for entry in entries:
                missing = [field for field in TEACHER_MIX_RULE["required_fields"]
                           if field not in entry]
                if missing:
                    continue
                rows.append(entry)
            if len(rows) < TEACHER_MIX_RULE["minimum_clients"]:
                reasons.append("teacher_mix_table_short")
            if body.get("declared_mix") != "training":
                reasons.append("teacher_mix_table_not_the_training_mix")
            detail = detail or (f"{len(rows)} clients, max {max((row['cells'] for row in rows), default=None)}"
                                " cells")
    return {"trial": trial, "passed": not reasons, "reasons": reasons, "detail": detail,
            "table": table_path, "clients": sorted(row["client"] for row in rows)}


def _load_table(path):
    import json
    from pathlib import Path
    return json.loads(Path(path).read_text(encoding="utf-8"))


TRIALS["EXP-035"] = {
    "steps": 1024, "fit_internal_wall": 2500, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "decode",
    "decode": {
        "source_run": "runs/exp026-fit",
        "source_weights_sha256":
            "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
        "source_read": "runs/exp035-read.json",
        "own_f1": 0.656766, "stage_f1": 0.847703, "oracle_f1": 0.898894,
        "residual": 0.051191, "exact_board_bar": 1, "jump_floor": 0.02,
        "repair_cells_bar": 12,
        "arms": ["own-threshold", "own-structured", "stage-threshold", "stage-structured",
                 "oracle-threshold", "oracle-structured"],
        "decoder": ("per-column exact expected-disagreement stack-height decode over the frozen "
                    "reader's own probabilities; zero fitted parameters"),
        "null_hypothesis": (
            "at the granted lattice the reader's per-cell error (~6.3%) leaves no gravity-consistent "
            "board within reach, so a structural decoder gains 0 exact boards and the residual lives "
            "in the per-cell labels rather than in the lattice"),
        "refutation": (
            "one or more exact boards at the granted lattice under structured decoding, where "
            "thresholding produced none, puts the residual in the decoding and promotes it"),
        "seed": 20261026, "journal": "runs/exp035-read.json",
    },
    "budgets": {
        "profile": {"memory_mib": 6144, "wall_seconds": 900, "work_items": 3, "threads": 1},
        "read": {"memory_mib": 6144, "wall_seconds": 1800, "work_items": 1, "threads": 1},
    },
}

TRIALS["EXP-042"] = {
    "steps": 256, "fit_internal_wall": 1500, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "capacity",
    "capacity": {
        "source_run": "runs/exp042-fit",
        "reference_run": "runs/exp026-fit",
        "reference_f1": 0.847703,
        "replacement_bar": 0.862637, "claim_bar": 0.867703,
        "instrument_ceiling": 0.918894,
        "component_capacity": 64, "corpus": "v4m", "curriculum": "stream-v1",
        "native_capture": True, "capture_max_side": 512,
        "init_weights_from": None, "base_weights_sha256": None, "base_steps": 0,
        "claim": ("with the v4-native capture path, a component-capacity fit trained in the scored "
                  "space replaces the occupancy read iff its 0.0-crossing F1 reaches 0.862637, the head "
                  "it replaces, and claims only at 0.867703"),
        "null_hypothesis": ("the capacity lever's shortfall was the v3-to-v4b space change, so a "
                            "v4-native fit at the same budget reaches the replacement bar"),
        "refutation": ("an F1 below 0.862637 refuses the lever in its own space too, and the next object "
                       "is a declared trunk-width lever or a longer v4-native schedule, not another "
                       "space transfer"),
        "seed": 20261026, "journal": "runs/exp042-read.json",
    },
    "budgets": {
        "profile": {"memory_mib": 4096, "wall_seconds": 420, "work_items": 2, "threads": 1},
        "fit": {"memory_mib": 4096, "wall_seconds": 1600, "work_items": 256, "threads": 1},
        "read": {"memory_mib": 4096, "wall_seconds": 900, "work_items": 30, "threads": 1},
    },
}

TRIALS["EXP-043"] = {
    "steps": 256, "fit_internal_wall": 1500, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "width",
    "width": {
        "variable": "trunk_dimension",
        "values": [192, 240], "control": 192, "lever": 240,
        "arms": {"192": "runs/exp043-base", "240": "runs/exp043-d240"},
        "reference_run": "runs/exp026-fit", "reference_f1": 0.847703,
        "replacement_bar": 0.862637, "claim_bar": 0.867703,
        "instrument_ceiling": 0.918894,
        "corpus": "v4m", "curriculum": "stream-v1",
        "native_capture": True, "capture_max_side": 512,
        "init_weights_from": None, "base_weights_sha256": None, "base_steps": 0,
        "pollution": None,
        "predicted": {"verdict": "refused", "range": [0.63, 0.72], "delta": [0.0, 0.02]},
        "claim": ("at a matched fresh start in the v4-native space, the 240-wide decision path reaches "
                  "0.862637 on the same fifteen held-out boards where the 192-wide path did not"),
        "null_hypothesis": ("width does not move the read: the 240 arm stays below 0.862637 and its "
                            "difference from the control is inside one seed's paired noise"),
        "refutation": ("a read below 0.862637 rejects the lever; a pair with identical per-board F1 on "
                       "every board is inactive, and a lever above the control but below the bar is a "
                       "width effect that does not pay for the bar"),
        "seed": 20261026,
        "journal": {"192": "runs/exp043-read-base.json", "240": "runs/exp043-read-d240.json"},
    },
    "budgets": {
        "profile": {"memory_mib": 4096, "wall_seconds": 420, "work_items": 2, "threads": 1},
        "fit": {"memory_mib": 4096, "wall_seconds": 1600, "work_items": 256, "threads": 1},
        "read": {"memory_mib": 4096, "wall_seconds": 900, "work_items": 30, "threads": 1},
    },
}


TRIALS["EXP-044"] = {
    "steps": 1024, "fit_internal_wall": 2800, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "width",
    "width": {
        "variable": "trunk_dimension",
        "values": [192, 240], "control": 192, "lever": 240,
        "arms": {"192": "runs/exp044-base", "240": "runs/exp044-d240"},
        "reference_run": "runs/exp026-fit", "reference_f1": 0.847703,
        "replacement_bar": 0.862637, "claim_bar": 0.867703,
        "instrument_ceiling": 0.918894,
        "corpus": "v4m", "curriculum": "stream-v1",
        "native_capture": True, "capture_max_side": 512,
        "init_weights_from": None, "base_weights_sha256": None, "base_steps": 0,
        "width_floor": 0.020,
        "predicted": {"verdict": "refused", "range": [0.70, 0.78], "control_range": [0.68, 0.76],
                      "delta": [0.005, 0.040], "positive_boards": 9},
        "claim": ("the wider decision path separates from the control by more than the 0.020 F1 "
                  "claim floor once the budget stops being the binding term"),
        "null_hypothesis": ("the width gap stays below 0.020 and the lever stays below 0.862637, so "
                            "width does not separate at any budget this programme can price"),
        "refutation": ("a delta below 0.020 at 1,024 steps retires the width rung; a lever at or above "
                       "0.862637 replaces the head it was tested against"),
        "seed": 20261026,
        "journal": {"192": "runs/exp044-read-base.json", "240": "runs/exp044-read-d240.json"},
    },
    "budgets": {
        "profile": {"memory_mib": 4096, "wall_seconds": 420, "work_items": 2, "threads": 1},
        "fit": {"memory_mib": 4096, "wall_seconds": 3200, "work_items": 1024, "threads": 1},
        "read": {"memory_mib": 4096, "wall_seconds": 900, "work_items": 30, "threads": 1},
    },
}


TRIALS["EXP-046"] = {
    "steps": 1024, "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "head",
    # The fit was re-priced before any read from 4.482 s/step to 2.540 s/step (V-277), so the
    # internal stop is 6,800 s under the 7,200 s runner cap. The field bound must admit it.
    "fit_internal_wall": 6800,
    "head": {
        # The lever is the occupancy head itself: a 64-unit hidden layer between the cell feature
        # and the published Linear(dim, 1), fitted at the same 240/1,024 budget, seed and corpus
        # as the committed control. The control is EXP-044's stage-lattice read of that fit.
        "source_run": "runs/exp046-fit",
        "control_run": "runs/exp044-d240-fit",
        "control_read": "runs/exp044-read-d240.json",
        "control_f1": 0.756720,
        "trunk_dimension": 240, "head_hidden": 64,
        "expected_architecture": "TetrisStateNet-M3-W48x96x192x256-D240-H64",
        "conditions": ["own", "stage", "oracle"],
        "replacement_bar": 0.862637, "claim_bar": 0.867703, "jump_floor": 0.020,
        "detector": "box_search.detect_box",
        "consensus": "column_consensus.anchor_lattice",
        "expected_mean_cells": 0.329,
        # V-244: the sanity gate is a collapse guard, not a quality bar. The genuine stage
        # measures 1.695097 cells; the deliberately wrong-convention control of EXP-031 measures
        # 9.574522. Five cells separates the two and admits every genuine read.
        "sanity_ceiling_cells": 5.0,
        "sanity_control_cells": 9.574522,
        "predicted": {"verdict": "refused", "range": [0.76, 0.82], "delta": [0.000, 0.060],
                      "positive_boards_min": 8, "preference": "head-over-control"},
        "claim": ("a 64-unit hidden occupancy head at the stage lattice reads at or above 0.867703, "
                  "so the head's capacity - not its training budget or the lattice - was the binding "
                  "term, and the head becomes the standing read"),
        "null_hypothesis": ("the added hidden layer fails to clear 0.862637, the label-chosen bound of "
                            "the head it replaces, so head capacity at this budget is not the wall"),
        "refutation": ("a read below 0.862637 refuses the lever; a read at or above it replaces the "
                       "linear head, and only 0.867703 claims"),
        "seed": 20261026,
        "journal": "runs/exp046-read.json",
    },
    "budgets": {
        "profile": {"memory_mib": 4096, "wall_seconds": 420, "work_items": 2, "threads": 1},
        "fit": {"memory_mib": 4096, "wall_seconds": 3400, "work_items": 1024, "threads": 1},
        "read": {"memory_mib": 4096, "wall_seconds": 900, "work_items": 30, "threads": 1},
    },
}


TRIALS["EXP-045"] = {
    "steps": 1024, "cell_floor_px": READ_CELL_FLOOR_PX, "verdict_rule": "stage",
    "stage": {
        # The control is EXP-044's committed read, which scores the 240/1,024 checkpoint at the
        # deterministic stage's lattice. The lever is the same frozen checkpoint read at its own
        # learned lattice: which canonicalizer wins at the measured baseline.
        "source_run": "runs/exp044-d240-fit",
        "source_read": "runs/exp044-read-d240.json",
        "source_weights_sha256":
            "f2c7bbd165466c4af554857ca359c74279a2511bd0e64c6a65fdd3e13c3f9f8c",
        "reference_condition": "stage", "reference_f1": 0.756720,
        "lever_condition": "own",
        "conditions": ["own", "stage", "oracle"],
        "replacement_bar": 0.862637, "claim_bar": 0.867703, "instrument_ceiling": 0.918894,
        "jump_floor": 0.020,
        "detector": "box_search.detect_box",
        "consensus": "column_consensus.anchor_lattice",
        "expected_mean_cells": 0.329, "sanity_ceiling_cells": 1.5,
        "predicted": {"verdict": "refused", "range": [0.66, 0.76], "delta": [-0.100, 0.000],
                      "positive_boards_max": 4, "preference": "stage-over-learned",
                      "oracle_min": 0.86},
        "claim": ("the checkpoint's own learned lattice is the better canonicalizer at the 240/1,024 "
                  "baseline, so the learned stage replaces the deterministic one as the standing read"),
        "null_hypothesis": ("the deterministic stage's anchors still beat the checkpoint's own lattice, "
                            "so the learned canonicalizer is not competitive at this budget"),
        "refutation": ("a lever below 0.862637 is refused; a paired delta at or below -0.020 makes the "
                       "stage the preferred canonicalizer and prices a dedicated lattice head next"),
        "seed": 20261026,
        "journal": "runs/exp045-read.json",
    },
    "budgets": {
        "read": {"memory_mib": 4096, "wall_seconds": 900, "work_items": 45, "threads": 1},
    },
}


TRIALS["EXP-041"] = {
    "steps": 1024, "fit_internal_wall": 3200, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "capacity",
    "capacity": {
        "source_run": "runs/exp041-fit",
        "reference_run": "runs/exp026-fit",
        "reference_f1": 0.847703,
        "replacement_bar": 0.862637, "claim_bar": 0.867703,
        "instrument_ceiling": 0.918894,
        "component_capacity": 64, "corpus": "v3", "curriculum": "stream-v1",
        "init_weights_from": "runs/m3-percell-balance-r1",
        "base_weights_sha256": "9ae1fef9f649", "base_steps": 128,
        "claim": ("a component-capacity fit at the priced budget replaces the occupancy read iff its "
                  "0.0-crossing F1 reaches 0.862637, the head it replaces, and claims only at 0.867703"),
        "null_hypothesis": ("the capacity lever reaches the replacement bar, so the read's shortfall was "
                            "the head's parameter count"),
        "refutation": ("an F1 below 0.862637 refuses the lever, and the next object is a declared "
                       "trunk-width lever, which capacity 64 cannot express (V-082)"),
        "seed": 20261026, "journal": "runs/exp041-read.json",
    },
    "budgets": {
        "profile": {"memory_mib": 4096, "wall_seconds": 420, "work_items": 2, "threads": 1},
        "fit": {"memory_mib": 4096, "wall_seconds": 3400, "work_items": 1024, "threads": 1},
        "read": {"memory_mib": 4096, "wall_seconds": 900, "work_items": 30, "threads": 1},
    },
}

TRIALS["EXP-040"] = {
    "steps": 1024, "fit_internal_wall": 2500, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "occupancy",
    "occupancy": {
        "source_run": "runs/exp026-fit",
        "source_weights_sha256":
            "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
        "source_read": "runs/exp031-read.json",
        "teacher_mix_table": "docs/evidence/teacher-mix-v4.json",
        "baseline_f1": 0.847703, "jump_floor": 0.02, "oracle_bound": 0.898894,
        "claim": ("no decision rule on the checkpoint's one cell-wise occupancy head reaches 0.867703, "
                  "so the head it lacks - not the threshold it uses - is the next object to build"),
        "null_hypothesis": ("a decision threshold on the same logits reaches 0.867703, so the read's "
                            "loss is its 0.0 crossing rather than the head"),
        "refutation": ("an oracle bound at or above 0.867703 makes readout-shortfall the verdict and a "
                       "calibrated crossing the next card"),
        "seed": 20261026, "journal": "runs/exp040-read.json",
    },
    "budgets": {
        "read": {"memory_mib": 4096, "wall_seconds": 900, "work_items": 15, "threads": 1},
    },
}

TRIALS["EXP-039"] = {
    "steps": 1024, "fit_internal_wall": 2500, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "consistency",
    "consistency": {
        "source_run": "runs/exp026-fit",
        "source_weights_sha256":
            "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
        "source_read": "runs/exp031-read.json",
        "teacher_mix_table": "docs/evidence/teacher-mix-v4.json",
        "baseline_f1": 0.847703, "jump_floor": 0.02,
        "grid_half_cells": 2.0, "grid_step_cells": 0.5,
        "claim": ("a per-board shift chosen from the board's own raster by the reader's "
                  "self-consistency lifts the held-out read to 0.867703 or better"),
        "null_hypothesis": ("the self-consistency score does not select the board's true shift, so the "
                            "consistent arm stays under 0.867703"),
        "refutation": ("a consistent arm at or above 0.867703 makes the per-board self-consistency "
                       "shift the new cited read"),
        "seed": 20261026, "journal": "runs/exp039-read.json",
    },
    "budgets": {
        "read": {"memory_mib": 4096, "wall_seconds": 2400, "work_items": 1230, "threads": 1},
    },
}

TRIALS["EXP-038"] = {
    "steps": 1024, "fit_internal_wall": 2500, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "refinement",
    "refinement": {
        "source_run": "runs/exp026-fit",
        "source_weights_sha256":
            "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
        "source_read": "runs/exp031-read.json",
        "teacher_mix_table": "docs/evidence/teacher-mix-v4.json",
        "target_cells": 4.803253,
        "baseline_f1": 0.847703, "jump_floor": 0.02, "ridge": 1.0,
        "features": ["intercept", "origin_x", "origin_y", "u_x", "u_y", "v_x", "v_y",
                     "blocks", "fit_blocks", "scale_x", "scale_y"],
        "fit_split": "training",
        "claim": ("a ridge correction on label-free board features, fitted on the training mix and "
                  "applied per board, lifts the held-out read to 0.867703 or better"),
        "null_hypothesis": ("the per-board correction fitted on the mix does not transfer to the "
                            "held-out clients, so the refined arm stays under 0.867703"),
        "refutation": ("a refined held-out F1 at or above 0.867703 makes the per-board correction the "
                       "new cited read"),
        "seed": 20261026, "weights": "runs/exp038-fit.json",
        "fit_journal": "runs/exp038-fit.json", "journal": "runs/exp038-read.json",
    },
    "budgets": {
        "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 3, "threads": 1},
        "fit": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 36, "threads": 1},
        "read": {"memory_mib": 4096, "wall_seconds": 900, "work_items": 15, "threads": 1},
    },
}

TRIALS["EXP-037"] = {
    "steps": 1024, "fit_internal_wall": 2500, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "decomposition",
    "decomposition": {
        "source_run": "runs/exp026-fit",
        "source_weights_sha256":
            "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
        "source_read": "runs/exp031-read.json",
        "teacher_mix_table": "docs/evidence/teacher-mix-v4.json",
        "baseline_f1": 0.847703, "share_floor": 0.50, "offset_floor_cells": 1.0,
        "condition": "stage",
        "claim": ("the stage's per-client error is a per-client basis offset: at least half the "
                  "squared offset sits between clients and one client's mean offset is a full cell"),
        "null_hypothesis": ("the error is per-board rather than per-client, so a per-client term "
                            "cannot correct it however it is validated"),
        "refutation": ("a between-client share of 0.50 or more with a client mean offset of at least "
                       "1.0 cell makes a per-client basis correction the right shape"),
        "seed": 20261026, "journal": "runs/exp037-read.json",
    },
    "budgets": {
        "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 3, "threads": 1},
        "read": {"memory_mib": 4096, "wall_seconds": 900, "work_items": 15, "threads": 1},
    },
}

TRIALS["EXP-036"] = {
    "steps": 1024, "fit_internal_wall": 2500, "cell_floor_px": READ_CELL_FLOOR_PX,
    "verdict_rule": "coverage",
    "coverage": {
        "source_run": "runs/exp026-fit",
        "source_weights_sha256":
            "a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450",
        "source_read": "runs/exp031-read.json",
        "baseline_f1": 0.847703, "jump_floor": 0.02, "retention_floor": 0.60,
        "floors": [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0],
        "condition": "stage",
        "abstention": ("the board's own label-free occupied/empty logit gap, the same quantity "
                       "reader_lattice_read.board_record writes; no label and no fitted threshold"),
        "claim": ("a declared floor retains at least 0.60 of the held-out boards and their pooled "
                  "F1 at the 0.0 crossing reaches 0.867703 (0.847703 + 0.02)"),
        "null_hypothesis": ("no floor that retains 0.60 of the boards clears 0.867703, so the "
                            "standing read is not improvable by abstention on its own read"),
        "refutation": ("a floor at or above 0.60 retention reads 0.867703 or better, which makes the "
                       "coverage product the cited read on its retained population"),
        "seed": 20261026, "journal": "runs/exp036-read.json",
    },
    "budgets": {
        "profile": {"memory_mib": 4096, "wall_seconds": 600, "work_items": 3, "threads": 1},
        "read": {"memory_mib": 4096, "wall_seconds": 900, "work_items": 15, "threads": 1},
    },
}
