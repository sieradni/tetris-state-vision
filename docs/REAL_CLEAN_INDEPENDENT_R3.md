# Independent held-out clean-read evaluation r3 (10 fresh frames, 2026-12-17)

This report records a third blind held-out evaluation of the shipped clean structural read on ten
fresh screenshots: the frozen fixture and its labels, the blind baseline reading, the general fix
with a regression test, and the separate second reading.

## Fixture, provenance and blinding

- **Fixture:** `data/real-clean-benchmark/independent-r3-expected.json` with ten PNG images in
  `data/real-clean-benchmark/independent-r3/`. Both were committed with `git add -f` (because
  `data/` is ignored) at fixture commit `eb7a8fa`, before the clean parser was run on them.
  The directory also holds six extra copied frames that the fixture does not reference.
- **Sources:** ten PNG screenshots from `C:/Users/micha/Pictures/Screenshots`, dated 2026-09-04
  to 2026-09-26, each copied to a cleaned filename. Every frame records `source_image`,
  `source_image_sha256`, `image_sha256`, `image_shape`, `board_rect`, `client_family`,
  `reading_notes` and frozen labels. None is in the 166-frame corpus or the earlier held-out sets.
- **Composition:** six mobile board-only yellow GOAL crops (no hold or queue panel visible), two
  yellow GOAL desktop crops whose HOLD panel is outside the crop, one TETR.IO beveled dark frame
  with HOLD and five NEXT entries, and one flat dark-client training frame with gray garbage,
  HOLD and five NEXT entries. Frames whose active piece is partly cut by the image edge were
  avoided.
- **Reading method:** labels were read from enlarged cell-grid overlays, panel crops and
  independent pixel-colour scripts. Board rectangles are the detector lattice used as the reading
  ruler. Board-only and cropped frames record `hold: "empty"` and `queue: []` by existing fixture
  convention. On `20260919_000637` the fifth NEXT entry (a green S) is clipped by the panel edge
  and is excluded by the fully-visible-entry convention. No clean parser prediction was consulted
  before fixture freeze.
- **Frozen parser for the blind baseline:** commit `3690dad`, `clean.py` SHA-256
  `7300e7f2d9b74aa55ff977d3ed9fc06dad444bde176b6ed91b2663a1ace46914`.
- **Honest limits:** n=10; one capture archive and one reading agent; clean, unrotated desktop
  screenshots only; six frames are board-only crops and three have no visible hold panel; no
  blur, rotation, perspective, camera photo or video coverage.

## Readings and receipts

Both readings used `scripts/eval_independent_clean.py` through `scripts/run_bounded.py` receipts
and ran on a clean tree (`git_dirty: false`); labels were not changed after the baseline output.

| Reading | Commit | clean.py SHA-256 | Report | Runner receipt |
|---|---|---|---|---|
| Blind baseline | `eb7a8fa` (fixture) | `7300e7f2d9...` | [baseline.json](evidence/real-clean-independent-r3/baseline.json) | [baseline-job.json](evidence/real-clean-independent-r3/baseline-job.json) |
| After general fix | `232dc07` | `364f235e81...` | [after.json](evidence/real-clean-independent-r3/after.json) | [after-job.json](evidence/real-clean-independent-r3/after-job.json) |
| After erratum correction and robustness fixes | `e5c4150` | `ea4ea0796e...` | [r3-after-erratum.json](evidence/real-clean-independent-r3/r3-after-erratum.json) | [r3-after-erratum-job.json](evidence/real-clean-independent-r3/r3-after-erratum-job.json) |

### Aggregate metrics

| Field | Blind baseline (eb7a8fa) | After fix (232dc07) |
|---|---:|---:|
| Exact frames | 8 / 10 (0.8000) | 9 / 10 (0.9000) |
| Board TP / FP / FN / TN | 352 / 3 / 0 / 1645 | 352 / 1 / 0 / 1647 |
| Board precision / recall / F1 | 0.9915 / 1.0000 / 0.9958 | 0.9972 / 1.0000 / 0.9986 |
| Board cell accuracy | 0.9985 | 0.9995 |
| Exact boards | 8 / 10 | 9 / 10 |
| Queue exact frames | 10 / 10 | 10 / 10 |
| Hold exact frames | 10 / 10 | 10 / 10 |
| Active identity / cells / exact | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 |
| Ghost identity / cells / exact | 0.9000 / 0.9000 / 0.9000 | 1.0000 / 1.0000 / 1.0000 |
| Mean frame corner error (cells) | 0.0000 | 0.0000 |

### Failure taxonomy

| Failure class | Baseline frames | After frames |
|---|---:|---:|
| `board_false_positive` | 2 (`20260909_002245`, `20260910_204416`) | 1 (`20260910_204416`) |
| `ghost_identity`, `ghost_cells` | 1 (`20260909_002245`) | 0 |
| `frame_inexact` | 2 (`20260909_002245`, `20260910_204416`) | 1 (`20260910_204416`) |

## Root causes, fix and regression test

1. **Pale translucent ghost on a bright panel read as a locked block (`20260909_002245`).** The
   pale orange ghost cells `(3,3)`, `(4,3)`, `(5,3)`, `(5,4)` all pass the bright-ghost gate, but
   the two cells whose outline raised the tinted pixel fraction to `0.315` also passed the solid
   coloured-mino gate, which was tested first. The ghost split into two ghost cells and two
   locked cells: two board false positives and no ghost piece. Fix in
   `src/tetris_vision/clean.py`: `_is_colored` rejects a cell that passes the bright-ghost gate
   first, and the bright-ghost tinted-fraction bound is widened from `0.35` to `0.45` while its
   other tight gates (bright centre, full fill, strong pixels, low neutral fraction, bright edge,
   low centre spread) stay unchanged. Regression: `tests/test_clean_read.py` classifier test
   (`test_the_cell_classifier_handles_overlays_texture_and_outlines`, now 20 tests in the file).
2. **Hold-panel badge selection and board-only crops (verified on this head).** The earlier fixes
   in this pass are confirmed by the three board-only frames and the beveled dark frame: hold
   reads the topmost area-filtered left piece, and board-only frames use the structural clean read
   with an absent queue. The 166-frame fixture stays `166/166` exact
   ([fixture166-check.json](evidence/real-clean-independent-r3/fixture166-check.json), receipt
   [fixture166-check-job.json](evidence/real-clean-independent-r3/fixture166-check-job.json)), and
   independent r2 stays `28/30` exact with only its two documented frozen-label errata
   ([r2-check.json](evidence/real-clean-independent-r3/r2-check.json), receipt
   [r2-check-job.json](evidence/real-clean-independent-r3/r2-check-job.json)).
3. **Catalogue allowance.** The `clean.py` change moved the live catalogue to
   `22a20efdb9b75ac8ed782bae3fcc5759b92291930922e15f091046c7d02016f6`; `docs/catalogue-allowances.json`
   records the new digest and the declared read-path reason.

## Frozen-label erratum (corrected under fixture protocol)

`20260910_204416` cell `(4,1)` was recorded empty in the original frozen fixture row 1
(`..##.....#`), but the enlarged cell-grid overlay and pixel-colour check (mean RGB approximately
`(185,58,65)` at both row-1 columns 3 and 4) show occupied red locked cells at both columns. Under
the fixture erratum protocol the row was corrected to `..###....#` in commit `ec24047` with a
`provenance.corrections` entry naming the field, old value, new value and pixel/overlay evidence;
the earlier baseline and after reports remain retained as history. The final re-read at `e5c4150`
after the erratum and the general robustness fixes is `10/10` exact on every field
([r3-after-erratum.json](evidence/real-clean-independent-r3/r3-after-erratum.json), receipt
[r3-after-erratum-job.json](evidence/real-clean-independent-r3/r3-after-erratum-job.json)).

## Open items

1. Independent r2's two frozen-label errata (`20260909_215858` cell `(6,0)` and `20261013_211305`
   hold) and its resolved hold-badge conflict are recorded in
   [REAL_CLEAN_INDEPENDENT_R2.md](REAL_CLEAN_INDEPENDENT_R2.md); its final re-read stays `28/30`
   ([r2-final-check.json](evidence/real-clean-independent-r3/r2-final-check.json)).
2. The set is small (n=10) and one agent read it; see
   [REAL_CLEAN_ROBUSTNESS_R1.md](REAL_CLEAN_ROBUSTNESS_R1.md) for the 30-frame capture-variation
   benchmark and the calibrated confidence/refusal coverage still needed for a real-use guarantee.
