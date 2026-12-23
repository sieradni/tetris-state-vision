# The read tool: one image, one document, one review

**Status.** Release-facing tool surface, documented 2026-12-02 against the committed record. This page
states what `tetris-vision read` does, what its document contains, what its exit codes mean, and exactly
what its measurements do and do not buy. It changes no threshold, bar or frozen scope, and it makes no
real-capture claim: the owner answered the `166` captures **no** on 2026-12-02
([OWNER_ACTION_SHEET.md](OWNER_ACTION_SHEET.md) section 2). It also promises no coordinate-click
capture through an automated preview: that route is out of scope for this release
([tools/viewer/README.md](../tools/viewer/README.md)), and the console's demo button, typed paths,
uploads, the Review worklist and Export need no coordinate.

## 1. What it is

One command, one image, one checkpoint, one deterministic pass. The command cannot return an accepted
state: the reader is uncalibrated on every population this project is allowed to measure, so every document
says `needs_review` or `unsupported` and counts the slots it refuses to fill. A consumer decides whether a
partial read is worth reviewing; the tool does not decide that for them.

Every outcome names its cause. A document carries one `reason` from the table in section 4 and the process
status is that reason's, so a script branches on a stable identifier and an exit status instead of on prose:
a corrupt image, an image with no board in it, a board read without calibration and a missing checkpoint are
four different answers with four different codes, and `detail` is prose that is never parsed. Every nonzero
status the command line can produce is a registry status: two different causes never share a status, no
nonzero status is returned that the table does not own, and no path fires a bare traceback.

The document is a plain JSON object with no binary payload, so it can be stored, diffed and re-read by a
solver or bot adapter without importing this package.

## 2. Running it

From an installed wheel - no checkout needed - the command is the console script:

```powershell
tetris-vision read board.png --checkpoint example --out read.json
```

`--checkpoint example` names the artifact the wheel carries: `tetris_vision/example-checkpoint` is
deterministically fit from the committed model on the shipped synthetic generator at seed `20261202` (12
declared corpus seeds, 36 renders, 600 one-thread CPU steps at a `960` input side), so it is synthetic
by construction - no capture, no real image and no accuracy claim
([example-checkpoint-r2.json](example-checkpoint-r2.json)). The first declaration at a `480` side was
refused at corpus admission before any fit (`runs/example-checkpoint-build-r2-job.json`, exit `1`): one
declared render placed its board below the read floor. The `960` fit read all `200` cells of every one
of the `36` declared renders (`runs/example-checkpoint-r3-job.json`, exit `0`, `162.893` s, peak
`1,027.7` MiB), and the documented demo read is `needs_review` with `200` settled and `28` typed
cells.
Any other artifact is passed as a directory (`--checkpoint DIR`, its `manifest.json` and `weights.pt`);
this repository keeps its own outside the wheel under `runs/attempts/`. A wheel whose packaged data is
missing exits `6` (`checkpoint-missing`) and names the path, so a broken install never reads as an
empty document.

From the wheel, one demo you can run end to end, with no file supplied from a checkout:

```powershell
tetris-vision generate --count 3 --seed 20261202 --output runs/install-demo
tetris-vision read runs/install-demo/state-20261204-dense-diverse-clean/image.png --checkpoint example --out runs/install-read.json
```

`generate` writes three scenes with five appearances each; the documented read is the clean dense
render. It carries a board, its image-supported lattice, settled cells and the types of occupied cells,
and every slot the read refuses stays `unknown` and is listed in `review.unresolved`. The document is
still `needs_review`, never `accepted`: a substantive read is not a calibrated one.

To rebuild the packaged artifact, run its instrument through the bounded launcher on a clean tree,
writing a new directory and a new report; on the same host, torch and one CPU thread it reproduces the
packaged `weights_sha256` byte for byte:

```powershell
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 2400 --work-items 21600 --threads 1 --receipt runs\<new receipt>.json -- .venv\Scripts\python.exe -X utf8 scripts/build_example_checkpoint.py --output <new directory> --report <new report>
```

The instrument admits the artifact only if, before any fit, every one of the `36` declared renders has all
`200` canonical cells readable at the declared input side, and if the documented dense demo read carries
the board lattice, a settled cell and a typed cell; a read that is noise or an empty board refuses the
build, and the `480` declaration failed the corpus admission and was re-declared to `960` (EXP-128).

The launcher form below is the checkout's: it wraps the same read in the supervisor's memory and wall
guard and writes a receipt, which a launch that may exceed `30` s or that produces a number quoted
anywhere needs ([COMPUTE.md](COMPUTE.md) section 3). The installed command above needs no launcher.

```powershell
python scripts/run_bounded.py --memory-mib 1536 --wall-seconds 600 --work-items 2 --threads 1 `
    --unpriced "<written reason>" --receipt runs/<new-name>.json -- `
    .venv/Scripts/python.exe -m tetris_vision read board.png `
    --checkpoint runs/attempts/m20-two-path-gate/m20-two-path-control-r1/checkpoint --out read.json
```

- `--out PATH` replaces one document in a single step; without it the document goes to standard output.
- `--solver-hold available|unavailable` additionally asks whether the state could feed a solver request and
  lists every reason it cannot.
- `--threads N` declares the CPU-library thread count the read ran under; the default of `1` keeps CPU
  timings comparable ([COMPUTE.md](COMPUTE.md) section 2). It is not a formality: on the measured host `4`
  read the same `25` renders `2.34x` faster per image than `1`, and every document records the count it ran
  at under `runtime.threads` (section 7).

Every launch that may exceed 30 s or that produces a number quoted anywhere goes through
`scripts/run_bounded.py` with a receipt, as above.

## 3. Batch mode: many images, one process

`read DIR` (or `read A.png B.png ...`) reads every input in one process with one checkpoint load and
writes one document.

- **Order.** Records are sorted by their resolved input path in POSIX form; the document states it under
  `inputs.order`, and creation order, directory enumeration order and the order the arguments were given in
  never decide it.
- **Selection.** A directory that carries the generator's `manifest.jsonl` is read as exactly the renders
  that manifest names. Every other image under it - each sample's `mask-*.png` pages and the `montage.png` -
  is excluded and never opened, so the generator's real output directory yields one record per render and
  nothing else. A directory without a manifest is read as every image under it, which is how a folder of a
  user's own images is read in full. No file is selected or refused by a filename convention.
- **Exclusions are recorded, never silent.** Every excluded path appears in `inputs.excluded` with its
  `reason` (`not-a-render`) and its `detail`, and `summary.excluded` and `summary.excluded_reasons` count
  them, so no input disappears without a record saying why. A render the manifest names but that is missing
  becomes a record with exit `2`. Because excluded pages are never decoded, a corrupt mask page cannot stop
  a read.
- **Expansion.** A directory is walked recursively for every `.png`, `.jpg` and `.jpeg` under it; every path
  is deduplicated by its resolved form. An argument that does not exist becomes a record with exit `2`, not
  an abort. Files with any other suffix are not image candidates and are not recorded.
- **One checkpoint load.** The artifact is loaded once and reused for every image; the per-image record's
  `runtime` covers the read, not the load.
- **One record per input**, each with `input`, `exit`, `reason`, `detail`, and — when the image was read —
  `decision`, `abstentions`, `solver`, `runtime` and `state`, exactly as the single-image document carries
  them.
- **Summary.** `summary.by_decision` (`needs_review`, `unsupported`), `summary.by_exit` (`0`-`7`),
  `summary.by_reason` (every identifier of section 4), `summary.images`, `summary.failed` (the records
  whose reason writes no document), `summary.wall_seconds`; `runtime` carries the wall time, the peak RSS,
  the per-image median and the summed read time.
- **The batch's own exit code aggregates and does not redefine.** It is `0` only when every record is `0`;
otherwise it is the least nonzero code present, so `2` wins over `3`-`7` in one mixed request and an
`internal-failure` (`1`) record wins over everything else, because a defect must not hide behind an input
error. The per-image contract, the reason identifiers and the per-image exits are unchanged.

A batch whose inputs contain no image at all is a refused request: exit `2`, message on standard error, no
document. The single-image path is unchanged: exit `0`/`3`/`4` with a document, exit `2` with none.

## 4. Outcome reasons and exit codes

Every outcome has one stable identifier, one process exit status and one document rule. The same rows are
printed by `tetris-vision read --help`, and `tests/test_read_reasons.py` fails if the three disagree, or if a
listed reason has no path that emits it, or if a reason is emitted without being listed.

| exit | reason | document | when |
|---|---|---|---|
| `0` | `needs-review` | written | a board-like region was read, but the reader is uncalibrated on that population; no field it writes is a claim |
| `1` | `internal-failure` | none | an unexpected failure inside the command, named in `detail`: a document that could not be written, or a defect the registry cannot classify |
| `2` | `input-invalid` | none | the request is unusable before any pixel is decoded: absent, a directory, no pixels, over the declared ceiling (`34,000,000` pixels or `16,384` on a side) |
| `3` | `no-board-pixels` | written | the image decoded, but no readable pixel survived the read's own frame; the board is absent and everything else unknown |
| `4` | `solver-refused` | written | a solver conversion was requested and every reason it cannot be is listed |
| `5` | `decode-failed` | none | the input was readable, but its bytes are not a decodable image: truncated, empty, or not an image at all |
| `6` | `checkpoint-missing` | none | the checkpoint artifact, or one of its parts, is absent |
| `7` | `checkpoint-invalid` | none | the checkpoint's parts are present but unreadable, or disagree with their own config or checksums |
| `8` | `read-unavailable` | none | the read's own optional dependency is not installed, so no request can be read on this installation |
| `9` | `usage-invalid` | none | the command line itself is unusable: an unknown command, flag or choice, or a missing required argument |

`0` is a review request: no exit status and no reason means "accepted", and none means "accurate". `3`
outranks a requested solver conversion (`4`) because there is no board to convert. A batch's own status is
`0` only when every record is `0`, and otherwise the least nonzero code present, so `2` wins over `3`-`7`, and
an `internal-failure` (`1`) wins over all of them. On the other commands `input-invalid` also means an
unusable state document, corpus request or scoring manifest. A checkout without the optional `train` extras is
`read-unavailable` (`8`) before any request is parsed; it writes no document. A usage rejection raises
`SystemExit` with `usage-invalid`'s status (`9`) and names the reason, and anything the registry cannot
classify is `internal-failure` (`1`) with its exception named, so no nonzero status leaves a caller without
an identifier.

## 5. Hostile input is a documented outcome

Every row below was re-measured by `scripts/measure_read_batch.py` at `0b50e09` under the separate reasons
and is recorded in [read-tool-batch-r4.json](read-tool-batch-r4.json); the earlier measurement at `3f48097`
([read-tool-batch-r3.json](read-tool-batch-r3.json)) recorded every broken row as one `input-error` and is
retained as history. `api` is the record's own code and reason; `command` is what the single-image
invocation returns; no row printed a traceback.

| row | construct | api exit / reason | command exit | document |
|---|---|---|---|---|
| truncated image | a PNG cut to 40 bytes | `5` / `decode-failed` | `5` | none |
| zero-byte file | empty `.png` | `5` / `decode-failed` | `5` | none |
| text with an image extension | `"not an image"` in `text.png` | `5` / `decode-failed` | `5` | none |
| oversized dimensions | a PNG header claiming `6000x6000` (36 MP) | `2` / `input-invalid`, `input ceiling` | `2` | none |
| unlocatable board | a fully transparent render | `3` / `no-board-pixels` | `3` | one, `board: null` |
| unreadable path | `<file>.png/child.png` | `2` / `input-invalid` | `2` | none |
| directory where an image belongs | the tool's API given a directory | `2` / `input-invalid` | a directory is a batch root; an empty one exits `2` with none | none |
| checkpoint missing a part | artifact with `weights.pt` deleted | `6` / `checkpoint-missing`, `incomplete` | `6` | none |
| checkpoint with a wrong part | `weights.pt` replaced | `7` / `checkpoint-invalid`, `checksum` | `7` | none |
| corrupt auxiliary page | a generated directory with one `mask-*.png` replaced by junk | excluded, never opened | `0` | one, every render read |

The rows the read never reaches from its inputs - a usage rejection (`9`), an absent `train` dependency
(`8`) and an unwritable document (`1`) - are exercised the same way by `tests/test_read_reasons.py`: each is
spawned as a real `tetris-vision read` process, and the test asserts the process exit, the identifier it
printed and whether a document was written. The same test drives all ten registry rows through real processes
in one matrix and fails if two reasons share an exit status, if a nonzero status is returned that no entry owns,
if a listed reason has no process that emits it, or if an emitted reason is not listed.

In a batch the same rows become records and the run continues. The mixed measurement — one good render,
four malformed files and one unlocatable board in one directory — produced `6` records
(`by_exit {"0": 1, "2": 1, "3": 1, "5": 3}`, the others `0`), processed the good render, wrote the document
and exited `2` with no traceback, and the batch's own table reads `25` renders at a median `1,420.118` ms
(`36.536` s wall, `558,428,160` B peak).

## 6. The document

| field | contents |
|---|---|
| `tool`, `tool_version` | `tetris-state-vision`, the package version |
| `schema_version` | the document schema, `1.4` (the same on a batch; the `state` schema is `1.1`) |
| `model_id` | the checkpoint's `weights_sha256`, so a document names its artifact |
| `decision` | `needs_review` or `unsupported`; never `accepted` |
| `reason`, `detail` | one identifier from section 4, and its prose detail (null where the cause needs none); `detail` is never parsed |
| `abstentions` | `board_cells`, `unknown_board_cells`, `hidden_board_cells`, `untyped_occupied_cells`, `active_unknown`, `ghost_unknown`, `queue_visibility`, `queue_reported_slots`, `queue_unknown_slots`, `queue_untyped_slots`, `hold_status` |
| `review` | `required` with one `unresolved` row per refused slot (`abstention`, `value`, `write`, `slot`, `rule`), or `unavailable` when no board survived |
| `solver` | `not_requested`, or `refused` with every reason, or `ready` with `hold_available` |
| `runtime` | `device`, `threads`, `latency_ms`, `peak_rss_bytes` (null where the platform has no counter), `image_size` |
| `state` | the image-supported state, bottom-first, with unknown occupancy left unknown |
| `confidence` | clean-read self-assessment model `clean-confidence-r5` (calibration-r2 grouped-CV threshold `0.58`): `model`, `threshold`, `in_envelope`, `calibrated`, `verdict` (`in_envelope`, `uncertain` or `refused`), `failure_probability`, `confidence`, `reasons`, optional `gate`, and the measured `features`; explicit `envelope-gate:*` reasons refuse compression-low-sharpness (`blockiness >= 1.0 and board_sharpness < 2.0`, or `blockiness >= 1.72`), rotation ambiguity (`rotation_peak_ratio >= 40`), clipped edge (`lattice_confidence <= 0.83 and right_side_std <= 35`), perspective residual (hard `> 0.14`, or `> 0.08` with `rectilinearity < 0.55`), occlusion boundary (`offgrid_run_max_cells > 2.75 and offgrid_long_runs >= 3`, `offgrid_long_runs >= 16`, or low-sharpness `offgrid_long_runs >= 6`, `offgrid_run_max_cells >= 1.0` and `board_sharpness < 2.5`), blur support (grid support `< 0.22` and sharpness `< 2.5`), downscale grid aliasing (grid support `<= 0.17`, frame support `>= 1.0`, sharpness `>= 2.5`), missing active/queue structure, or a missing ghost not explained by the active-present no-ghost pattern (`uniform_patch_fraction <= 0.11`) before the probability; a read without a clean lattice is `refused`, and `in_envelope` is not an accuracy guarantee |

An unknown is never turned into an empty cell, a hidden cell is never filled, and a guessed active piece
never deletes a locked block.

**The queue and the hold.** Each panel slot is one of six states, and no state can pass for another:
`observed` names the piece, `untyped` says a piece is there but the read would not name it, `empty` is a
looked-at empty slot, `absent` is a panel that is not there, `cropped` is a slot cut by the frame, and
`unknown` is a slot the read could not resolve. Only `observed` carries a piece, so an `untyped` slot
cannot be read as an empty one and an empty one cannot be read as a piece. The queue keeps its own
`visibility`, its `start_observed` and `end_observed`, and the order of its items; the hold keeps
`empty` apart from `absent` and `unknown`. A model that has no queue/hold head reports an empty item
list with `visibility: unknown` and `hold_status: unknown`, which is a refusal, never an empty panel.
When an artifact carries the head, a slot is `observed` only above the head's declared confidence bar;
below it the slot is `untyped` and appears in `review` as `queue_untyped_slots`.

**What a caller can do with the unknowns.** `review` is the field that acts on `abstentions`: every
count it refuses appears there once with the state field a reviewer writes into, the place inside it and
the rule for that value, so a consumer builds its review screen from the document instead of guessing.
The read fills none of them: `required` says a person records those slots and the image is read again,
and a slot that is absent from `unresolved` is settled by the read (`0`, `False`, `observed`, `empty`,
`absent`, `visible`). `active_unknown` and `ghost_unknown` are true only where a layer is present and
unread, so an absent layer is a definite read and is not listed. A read with no board (`unsupported`)
lists nothing, because there is nothing to review and the only next step is another image. `board_cells`
and `queue_reported_slots` count the slots that exist, so no review row owns them.

## 7. The measurement

Receipt `runs/read-tool-measure-r3.json` (`passed`, exit `0`, `10.016` s job, peak job commit
`456,101,888` B under the declared `1,536` MiB, `git_dirty: false` at `fc9e93c`, launch
`launch-budget-bypassed` with a written reason) measured on this host's CPU with one thread and no declared
accelerator:

| quantity | value |
|---|---|
| image | `494x585` px, a `sparse`/`diverse`/`clean` synthetic render (seed `20261202`) |
| checkpoint | `runs/attempts/m20-two-path-gate/m20-two-path-control-r1/checkpoint`, `TetrisStateNet-M3`, digest `bf1ca813...` |
| decision | `needs_review` (exit `0`) |
| latency | `2,789.924` / `1,438.039` / `1,698.456` ms, median `1,698.456` ms |
| peak resident memory | `442,048,512` B (`421.6` MiB) |

Two earlier attempts are retained. `runs/read-tool-measure-r1.json` `failed` because the local
`runs/m2-learn16/checkpoint` artifact held only its manifest (V-343). `runs/read-tool-measure-r2.json`
`passed` with `peak_rss_bytes: null` on Windows, which is V-344.

**The declared thread count, measured.** The flag is a lever with a price, not a declaration. One artifact,
one checkpoint load and the same `25` renders read under `1`, `2` and `4` threads, interleaved over two rounds
so no arm owns a warm-up: receipt `runs/read-threads-r3-job.json` (`passed`, exit `0`, `66.867` s, peak
`789,794,816` B under the declared `2,048` MiB, `git_dirty: false` at `4e38c48`); report
[read-tool-threads-r1.json](read-tool-threads-r1.json).

| round | order | `1` thread | `2` threads | `4` threads |
|---|---|---|---|---|
| 1 | 1, 2, 4 | `644.527` ms | `402.857` ms | `274.854` ms |
| 2 | 2, 4, 1 | `646.861` ms | `384.356` ms | `276.551` ms |

The medians are `645.694`, `393.606` and `275.702` ms: `2` threads are `1.64x` and `4` are `2.34x` faster per
image than `1`, and both rounds order the arms the same way. The default stays `1` because every published
figure is quoted at it; a caller who wants the speed declares `--threads 4` and the document says so, which is
what keeps the number comparable. The `1,698.456` ms single-image median above is higher than either figure here
because it is one image in one fresh process, so it carries the checkpoint load and the warm-up, not a
second thread measurement.

**What the number is.** One measurement of one local artifact on one machine, with its thread count beside
it. The artifact is not committed (the space policy keeps weights local), so this is a measurement of that
artifact on this hardware, not a benchmark any checkout can repeat byte for byte. It is not a budget and not
a promise: product latency and memory budgets are not agreed ([COMPUTE.md](COMPUTE.md) section 2,
[CORE_GOALS.md](CORE_GOALS.md) goal 7).

## 8. The generator's directory, measured

`runs/read-tool-dir-r4.json` and its job receipt `runs/read-tool-dir-r4-job.json` (`passed`, exit `0`,
`525.570` s, peak job commit `975,228,928` B under the declared `2,048` MiB, `git_dirty: false` at
`4657252`) read the generator's real output directory in one process on this host's CPU with one thread:
`25` renders from `5` groups at seed `20261202`, the `diverse` profile.

**Selection and exclusions.** That directory holds `126` `.png` files: `25` renders and `101` auxiliary
pages (`4` mask pages per sample and the montage). The document carries `25` records, one per render, and
`summary.excluded` of `101` with `{"not-a-render": 101}`, one `inputs.excluded` entry per page. No mask page
or montage appears as a record, and no page was decoded.

**The command costs no more per image than the in-process path.** Three arms read the same `25` renders three
times each, alternating their order every round, and the per-image medians are:

| round | order | in process | fresh process | the command |
|---|---|---|---|---|
| 1 | in, fresh, command | `1,609.318` ms | `1,579.706` ms | `1,577.399` ms |
| 2 | command, fresh, in | `1,528.319` ms | `1,572.103` ms | `1,573.506` ms |
| 3 | in, fresh, command | `1,618.780` ms | `1,593.593` ms | `1,598.911` ms |

The command minus the in-process arm is `-31.919`, `+45.187` and `-19.869` ms: the sign changes between
rounds, and the medians (`1,577.399` against `1,609.318`, within `2%`) do not separate. The command against a
fresh process reading the same directory through the tool's own entry (`scripts/read_dir_api.py`) is
`-2.307` ms, `0.15%`. Peak RSS in the same run: command `540,708,864`-`540,946,432` B, in process
`544,362,496`-`552,304,640` B. The earlier `46.2` s invocation at `1,783.702` ms per image and the
`1,000`-ms-scale arm of `runs/read-tool-batch-r2.json` fall on either side of these medians; the per-image
median of this artifact moved with the host between sessions, and within one interleaved run no arm
separates from another. Inspection agrees with the measurement: the command opens each image once, loads the
checkpoint once, re-derives nothing per image and writes one document.

**Against one process per image.** In the same run, `25` separate `tetris-vision read IMAGE` invocations took
`87.095` s (`3.484` s mean, `3.500` s median per child, `478,736,384` B max child peak, `434,024,448` B median
child peak) against the command's `41.088` s median wall - `3,483.8` ms against `1,643.52` ms per image, `2.12x`,
with the command's figure carrying its one checkpoint load. Each spawn pays its interpreter start, its imports
and its own checkpoint load, which the command pays once.

**Hostile input under the selection rule.** The nine-row matrix re-ran with this rule: `2` for the unreadable
rows, `3` for the unlocatable board, every row's command exit matching its record, no traceback anywhere and
no partial document. The mixed directory again yielded `6` records (one render read, four input errors, one
unsupported board) and exit `2`. A generated directory with one `mask-*.png` replaced by junk was read as `25`
renders with `101` exclusions, exit `0`, one document and no traceback, because the corrupt page was excluded
before any decode.

**Retained, not cited.** `runs/read-tool-batch-r3.json` and `runs/read-tool-batch-r2.json` measured the batch
without the directory rule (V-347, V-348); `runs/read-tool-batch-cli-r2.json` measured one `25`-argument
invocation and `runs/read-tool-batch-cli-r1.json` a directory read that returned `126` pages; `runs/read-tool-dir-r1-job.json`
ended on a harness indexing error (V-349) and `runs/read-tool-dir-r2.json` lacks the spawn and matrix arms.

**What the number is.** One measurement of one local artifact on one machine, with its thread count beside
it, on a declared synthetic population. It is not a benchmark, not a budget and not a promise: product
latency and memory budgets are not agreed ([COMPUTE.md](COMPUTE.md) section 2, [CORE_GOALS.md](CORE_GOALS.md)
goal 7).

## 9. What it does not claim

- No real-capture read and no real-domain number: the owner answered the `166` captures **no**.
- No accuracy claim. The declared gates (95% exact on the readable population, per-cell F1, geometry, the
  release gate) are unmet, and a document that says `needs_review` is not a score.
- No product frame, no coverage product, no calibration, no acceptance and no release number.
- No corpus labels and no annotation pass over boards. A reviewer's recorded correction is
  supervision for the slot it names, through its `training_admissible: true` record and
  `scripts/review_labels.py` (EXP-126), and it is never a benchmark answer or a score.

## 10. Reproducing this page

The figures are re-derived in the pass that publishes them, from the committed script and the receipt:

```powershell
python scripts/run_bounded.py --memory-mib 1536 --wall-seconds 600 --work-items 2 --threads 1 `
    --unpriced "<written reason>" --receipt runs/<new-name>.json -- `
    .venv/Scripts/python.exe -X utf8 scripts/measure_read_tool.py `
    --checkpoint runs/attempts/m20-two-path-gate/m20-two-path-control-r1/checkpoint `
    --image <new synthetic render> --repeats 3 --threads 1
```

The batch figures and the hostile matrix are re-derived the same way:

```powershell
python scripts/run_bounded.py --memory-mib 2048 --wall-seconds 2400 --work-items 80 --threads 1 `
    --unpriced "<written reason>" --receipt runs/<new-name>.json -- `
    .venv/Scripts/python.exe -X utf8 scripts/measure_read_batch.py --checkpoint <artifact> `
    --report runs/<new-report>.json
```

The read tool's own contracts are `tests/test_read_tool.py` (a document never says `accepted`, every
abstention is counted, every refused slot names the state field a reviewer writes, the same image and
checkpoint return the same state, the solver lists every refusal, an unusable request produces no document)
and `tests/test_read_batch.py` (the order, the summary counts, the aggregate exit code and every hostile row).

## 11. The built artifact, measured

`scripts/verify_artifact.py` builds the wheel from the delivered tree, installs it into two clean
environments where the checkout is not on the import path, and follows the quickstart in section 2 verbatim
from a scratch directory: nothing is copied in and no checkpoint is supplied, so the read uses the artifact
the wheel carries (`--checkpoint example`). Receipt `runs/artifact-check-r16-job.json` (`passed`, exit
`0`, `106.629` s, peak job commit `581,902,336` B under the declared `2,048` MiB, `git_dirty: false` at
`da0683a`, the committed head); report [artifact-check-r11.json](artifact-check-r11.json). Earlier attempts are retained: `runs/artifact-check-r14-job.json` timed out at the probe, and
`runs/artifact-check-r15-job.json` completed the CLI read but the console's review write was refused
`409` because the validator counted a status-valued refusal as no slot (V-359). The console's first
health call imports torch, so the `2` s probe could see a `200` and then a reset on a cold install
(`runs/artifact-check-r17-job.json` at the clean `3be8c0d`); the probe now waits up to `10` s a try
inside a `120` s startup budget, and the console-flow failure path prints the child's own output.

| fact | value |
|---|---|
| wheel | `tetris_state_vision-0.4.0-py3-none-any.whl`, `2,625,200` B, `sha256 24e97f81a6d586a7c6b1c2de0b0f29a908ada26866eea9465cdf47f38894a4ee` |
| package data | `tetris_vision/example-checkpoint/manifest.json` and `weights.pt` - the only non-module files in the wheel |
| example artifact | `TetrisStateNet-M2`, `647,098` parameters, seed `20261202`, `trained: true`, weights `4fbe9115b3b7db6d33fa07879ce9689dc985a4188c9419de93d2fa57b395740c`, manifest `e12881799afd7e36452f7614f4c791195ea23e0ccae2f5cc85038b01478a44a7` |
| install | the wheel with `[train]`, and the wheel alone, under Python `3.14.7`; the import resolves to the install's `site-packages` |
| versions | metadata `0.4.0`, code `0.4.0`, document `tool_version` `0.4.0`, generator `0.4.0` |
| quickstart `read` | exit `0`, schema `1.4`, `needs_review`, `review` `required`, 3 rows, `200` settled cells, `28` typed cells, `model_id` the packaged manifest's digest |
| console | 3 work rows, one `hold_status` entry recorded, the exported read matches the stored bytes, the exported pair validates at exit `0`, `review_status: valid` |
| library | the same document as the CLI in `state`, `review`, `abstentions`, `reason`, `decision`, `schema_version`, `tool_version` and `model_id` |
| `validate` | exit `0`, `{"valid": true, "schema_version": "1.1", "decision": "needs_review"}` on the read's own state |
| exits | `2` `input-invalid`, `3` `no-board-pixels` and `4` `solver-refused` (both in their documents), `5` `decode-failed`, `6` `checkpoint-missing`, `9` `usage-invalid`, no traceback |
| batch | `15` renders, `61` excluded pages (`4` mask pages per sample and the montage), `by_review {"required": 15, "unavailable": 0}` |
| base install | `read` exits `8` `read-unavailable`; `generate` completes |
| missing package data | the installed `example-checkpoint/weights.pt` removed: `read` exits `6` `checkpoint-missing`, names the path, and writes no document |

**What it is.** One build, two clean environments and one host, from the committed tree, with nothing
supplied from the checkout. The packaged artifact is a deterministic synthetic fit, so a read from it is
a review request and never an accuracy claim; the wheel is a release artifact built locally, not a published
release. `tests/test_artifact_contract.py` keeps the three versions equal, the entry point callable, the
packaged data the package's only data, its manifest labelled synthetic with a matching digest, the
missing-data path a documented exit, and every fenced console-script line in README and this page parseable
by the installed parser, so a documented command that could not run from the install fails the suite.

## 12. The document, scored (EXP-154)

This page says the document makes no accuracy claim. EXP-154 measures what is behind that sentence, so a caller
can see the numbers instead of the disclaimer. Report `docs/exp154-release-read.json`; receipt
`runs/exp154-release-read-r2-job.json` (`passed`, exit `0`, `204.137` s, peak `827,826,176` B, `git_dirty: false`
at `458f515`). It reads the `120` held-out boards the read-side cards fix, at each artifact's own predicted frame,
one thread, with every refused cell counted as a failure in both directions.

| artifact | pooled per-cell F1 | board median | exact boards | cells settled | queue slots settled | holds settled | `all_three` exact |
|---|---|---|---|---|---|---|---|
| packaged `example` | `0.4556379977009091` | `0.398020` | `0` of `120` | `24,000` of `24,000` | `0` of `480` | `0` | `0` |
| `m20-two-path-control-r1` | `0.48352329038652136` | `0.467410` | `0` of `120` | `24,000` of `24,000` | `0` of `480` | `0` | `0` |

Per client, the packaged artifact reads board medians `0.440476` / `0.349613` / `0.503012`
(`fourtris` / `fourwide` / `blueprint`) and `m20` `0.431348` / `0.479065` / `0.503731`. Typed cells: `40` of
`1,004` occupied cells on the packaged artifact and `51` of `1,269` on `m20`, so the type head names a type on
about one occupied cell in four and is right on about one in twenty-five of those. The packaged figure is
EXP-135's `0.455638` to the last digit, so the document and the record's instrument arm read the same head,
threshold and frame.

**What the table is.** A refusal counted as a failure, so each F1 above is a lower bound for that artifact. The
complete-state terms are measured zeros and not omissions: the queue and hold fields carry no readout in this
artifact family, so `all_three` exact is `0` by construction and the board is the only term a document settles.
`57` boards on both artifacts show an exact hold *match*, which is the truth's own `unknown` status matched by
the read's; settlement and exactness are counted apart for that reason.

**What it does not change.** No field, schema, threshold, decision or code moves: the document still says
`needs_review`, `review.unresolved` is still the worklist, and no figure here is a release claim or a promise.
The `166` captures remain **no**, and this section is a bound on these two artifacts, not on a future head.

## 13. Can the document refuse a cell? (EXP-155, refused)

No. The document settles all `24,000` cells on the `120` held-out boards (`24,000` of `24,000` at coverage `1.00`
below), because occupancy is written as `logit > 0` and there is no third value in the release path. CORE_GOALS
goal 1 forbids exactly that - unknown must be expressible and never silently empty - and EXP-029's abstention half
was refused when the margin's AUROC for the read's own error read `0.142212`.

EXP-155 asked whether that margin can at least *rank* its own errors, read-only, on the boards EXP-154 scores. The
rule refuses the share of each board's cells whose own `|logit|` is smallest, the truth never enters the ranking,
and the same number of cells is refused at random as the control (`3` seeded draws). Bars, fixed before the run:
the rule's settled error must fall to `0.80x` the control's at `10%` refused and it must capture `1.5x` its share of
the wrong cells; a shipped default would also need a `0.020` absolute gain.

| refused | settled error | random | ratio | wrong cells captured | packaged read, `example` |
| --- | --- | --- | --- | --- | --- |
| `0%` | `0.2170` | - | - | `0.000` | the shipped document |
| `5%` | `0.2032` | - | - | `0.110` | |
| `10%` | `0.1906` | `0.2164` | `0.881x` | `0.210` | **refused** (`0.80x` bar) |
| `20%` | `0.1630` | `0.2163` | `0.815x` | `0.399` | |
| `30%` | `0.1242` | `0.2162` | `0.575x` | `0.600` | `5` of `120` boards clean |
| `50%` | `0.0434` | `0.2172` | `0.200x` | `0.900` | `62` of `120` boards clean |

The `m20` artifact reads the same shape at a worse level: `0.3474` settled error with nothing refused, `0.3274` at
`10%` (`0.943x` the control, also refused), `0.3558` at `50%` (worse than refusing nothing, because its margin does
not rank its own errors there). So the margin carries real information - `2.096x` its share of the wrong cells on
the packaged read, `1.520x` on `m20` - but not enough to clear the release bar at the coverage that matters, and
the flag does not ship. `docs/exp155-abstention.json` is the report, `runs/exp155-abstention-r2-job.json` the
receipt, and `tests/test_exp155_abstention.py` forbids a later edit from shipping the rule as if it had passed.

What the bars did, stated plainly: the `0.0258` absolute error gain at `10%` refused clears the programme's
`0.020` claim floor and misses only the card's own `0.80x` ratio, and `120` boards resolve about `0.0218` of
per-board spread (`0.084312` between clients, `142` boards would be needed for a `0.020` bar). So a `10%`
refusal buys `12%` of the error and the recorded verdict is the strictly-registered one.

What this costs a reader: a document cannot say "I am not sure about this cell". A cell the read cannot support is
written as a guess and counted against the read, which is why refusals are scored as failures in section 12 and
why `0` of `120` boards are exact. The curve says a reviewer who accepted "half the cells, at `4.34%` error" would
get a much cleaner board, and the record does not offer that trade as a product.


Clean degraded-envelope confidence r4 (2026-12-18, clean `1fb817e`): continuous grid-support lattice scoring and rotation-clipped fill masking (V-450) raise calibration-r2 exact reading to `81/151` (rotation `10/21`, up from `9/21`) without regressing downscale or the other classes. Refit `clean-confidence-r2` (threshold `0.71`, blur-support gate `grid_support < 0.22`) has grouped-CV AUC `0.6790`, Brier `0.3843`, ECE `0.4142`, accepted `29/143` (`20.3%`) all exact with 0 false-confident. Blind holdout-r2 scores `10/36` exact (pre-fix `9/36`), with `4 in_envelope` (3 exact, 1 false-confident `h2_jpeg_1_04232601`) and `32 refused`; holdout-r1 stays `19/32` with 6 accepted all exact. Rotation target and ~40% calibration coverage are not met; perspective/blur/occlusion exact rates are unchanged. See `docs/REAL_CLEAN_HOLDOUT_R2.md`. No accuracy guarantee is justified.

Clean degraded-envelope confidence r5 (2026-12-18, clean `8323768`): V-461 in-board pixel ghost hints and visible coloured active evidence, V-462 completable 1-4 cell observed `FallingPiece` footprints that omit cells outside the screenshot/valid frame but keep overlay-hidden cells, and V-463 clipped-label scorer acceptance raise calibration-r2 exact to `106/151` (clean-state `150`). Refit `clean-confidence-r5` (threshold `0.58`) has grouped-CV AUC `0.8113`, Brier `0.2816`, ECE `0.3279`, accepted `66/150` (`44.0%`) all exact, `0` false-confident, failure refusal `100%`. Explicit refusal gates: `compression-low-sharpness` (JPEG/compression low sharpness), `rotation-ambiguity`, `clipped-edge`, `perspective`, `occlusion-boundary`, `blur-support`, `downscale-grid-aliasing`, `active-missing`, `ghost-missing` and `queue-missing`. Blind holdout-r2 is `19/36` exact (pre-fix `9/36`; exposed-bug `16/36` with two false-confident at `17095fb`), with `8/36` accepted all exact and `0` false-confident, `28` refused, `0` uncertain; frozen fixtures corpus166 `166/166`, independent-r3 `10/10`, robustness-r1 `30/30`, independent-r2 `28/30`, holdout-r1 `24/32`. `in_envelope` is not an accuracy guarantee; see `docs/REAL_CLEAN_HOLDOUT_R2.md`.
