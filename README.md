# Tetris State Vision

New contributors: start with the [core goals](docs/CORE_GOALS.md) and
[contributor handoff guide](CONTRIBUTING.md). GitHub holds code/history; the
separate handoff ZIP supplies current ignored model/run artifacts.

An independent image-to-state model research project. It includes state contracts,
exact-state scoring, synthetic scenes and a scratch lattice-query model with
optional joint queue/hold heads.
**There is no released complete screenshot parser or validated model yet.** The read
path includes a structural clean read for clean, unrotated real screenshots (board,
locked piece types, queue, hold, active piece and ghost); other images use the packaged
synthetic model. Every read is a review request. The measured clean-read results and
limits are in [docs/REAL_CLEAN_INDEPENDENT_R2.md](docs/REAL_CLEAN_INDEPENDENT_R2.md);
the locked piece-type read is reported in
[docs/REAL_CLEAN_PIECE_TYPES.md](docs/REAL_CLEAN_PIECE_TYPES.md); the latest clean-read gap
pass and the video-match-r3 side-crop evaluation are in
[docs/REAL_CLEAN_GAPS_R1.md](docs/REAL_CLEAN_GAPS_R1.md) and
[docs/REAL_CLEAN_VIDEO_MATCH_R3.md](docs/REAL_CLEAN_VIDEO_MATCH_R3.md). How the read holds up
when a screenshot is resized, cropped, compressed, brightened or windowed is in
[docs/REAL_SCREENSHOT_CONDITIONS.md](docs/REAL_SCREENSHOT_CONDITIONS.md).

**Owner direction (2026-12-16): the top priority is accuracy on real screenshots.**
Real Tetris screenshots are almost always clean, perfect-quality images with no
rotation. Clean, unrotated accuracy comes before work on rotation, blur, low
resolution or heavy distortion. Core accuracy covers the locked board, including
floating cells and garbage, the queue, the hold, the active piece and the ghost.
Real screenshots may be used for testing. An agent that can view an image may read
the expected output (occupied cells, floating cells, queue, hold, active piece,
ghost) directly from the real screenshot and record that the expected output was
read from the image.

**Direction (2026-11-17):** the reader is being rebuilt as an inverse-graphics model (learned
canonicalization, dense 10x20 cell queries, a learned re-renderer) trained on a play-simulated,
multi-client synthetic corpus. Hand-designed read-outs are teachers and instruments only, never
the shipped reader. The direction ranking, numeric kill criteria and the honest real-domain
verdict are in [docs/DIRECTION_REVIEW.md](docs/DIRECTION_REVIEW.md); the 95% real-population
gate is unmeasurable without labels and is not claimed. **2026-12-02:** the owner answered the `166`
captures **no**, so the real-capture path is closed rather than deferred and the release surface is the
readable read, `tetris-vision read` ([docs/READ_TOOL.md](docs/READ_TOOL.md)). **2026-12-16:** the owner
reopened real screenshots for testing and set accuracy on clean, unrotated real
screenshots as the top priority (see the note above). **2026-12-04:** the owner's
decision makes a person's recorded correction in `tools/viewer` the only human supervision (rule 1),
admissible only through a `training_admissible: true` record bound to its read and fitted only on the
cell it names (`scripts/review_labels.py`, [EXP-126](docs/EXPERIMENT_CARDS.md)); its label-efficiency
frontier is measured at `+0.016135` F1 for `96` reviewed cells against the `0.020` floor, which it
does not reach ([REVIEW_FRONTIER_RESULT.md](docs/REVIEW_FRONTIER_RESULT.md)). **2026-12-04, the wall:**
the read admits no further accuracy card on this family - the best granted point is `0.000833333`
against the `0.000780200` admission and the frame requirement is `0.064041` cells
([EXP125_READ_WALL.md](docs/EXP125_READ_WALL.md)) - so the release deliverable is the read tool. **2026-12-09:**
the fork that left is taken on the read itself: the per-client column-`4` refit is not funded, because
EXP-037/038's rule fits it on the client it decides and a fit made on the client it decides cannot be a
held-out-client claim ([docs/DIRECTION.md](docs/DIRECTION.md) addendum eighty-one), so EXP-154 scores the tool's
own document on the `120` held-out boards instead: the packaged read reproduces the instrument's `0.455638`
exactly (`0.4556379977009091`), reads `0` exact boards with all `24,000` cells settled, and settles no queue slot
and no hold (`0` of `480`, `0` settled), so `all_three` exact is `0`
([docs/exp154-release-read.json](docs/exp154-release-read.json)). [docs/PLAN.md](docs/PLAN.md) states which step
is being worked and the measured reading that decides it. Read [docs/DIRECTION.md](docs/DIRECTION.md), then
[docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md) and
[docs/SYNTHETIC_CORPUS.md](docs/SYNTHETIC_CORPUS.md). The milestone history below is evidence,
not the current plan.

The [latest matched learning pilot](docs/LAYER_LEARNING_PILOT.md) completed two
768-update studies and a192-image disjoint-ancestry diagnostic. The optional
layer-evidence mechanism did not pass the joint learning gate and remains off
by default. Resource/recovery checks passed; real-image accuracy remains untested.
The [balanced32-image fit](docs/ALL_CLASS_FIT.md) completed1,024 updates and fails
its fit gate. Independent replay finds32/32 exact locked boards but12/56 correct
visible piece labels; positions and rotations are correct, but types collapse
to Z/J/L. The completed [order-only comparison](docs/INTERLEAVED_FIT.md) reaches
30/56 visible labels and28/32 boards and also fails the joint-fit gate.

Requires Python 3.11+ and uv.

**From the built wheel** - a user who has only the artifact needs no checkout:

```powershell
uv venv .venv
uv pip install --python .venv/Scripts/python.exe "dist/tetris_state_vision-0.5.12-py3-none-any.whl[train]"
tetris-vision generate --count 3 --seed 20261202 --output runs/install-demo
tetris-vision read runs/install-demo/state-20261204-dense-diverse-clean/image.png --checkpoint example --out runs/install-read.json
```

`uv build --wheel -o dist` builds that wheel from a checkout, and
`scripts/verify_artifact.py` re-runs the whole proof against the built artifact
([docs/artifact-check-r11.json](docs/artifact-check-r11.json)). The `[train]` extra
installs CPU-only PyTorch, which `read` needs; without it the base install still
generates, validates and evaluates, and `read` exits `8` with reason
`read-unavailable`. A successful `read` writes a schema `1.4` document that always
carries `review`: the slots a person still has to write and the state field each
one goes in, with `review.status` the one answer to what a caller can do with the
unknowns. On the documented demo the installed artifact reads a board with its
image-supported lattice, settled cells and their types; a slot the read refuses
stays `unknown` and is never filled.

`--checkpoint example` reads the artifact the wheel itself carries:
`tetris_vision/example-checkpoint` is a deterministic fit of the committed
model on the shipped synthetic generator at seed `20261202` (12 declared corpus
seeds, 36 renders, 600 one-thread CPU steps at a `960` input side), so it is synthetic by construction
- no capture, no real image and no accuracy claim
([docs/example-checkpoint-r2.json](docs/example-checkpoint-r2.json)). It is
rebuilt by `scripts/build_example_checkpoint.py`; on the same host, with the same
torch and one CPU thread, that script reproduces the packaged weights byte for
byte, and the new manifest's `weights_sha256` is the one to compare
(`runs/example-checkpoint-r3-job.json` and `runs/example-checkpoint-rebuild-r1-job.json`). A caller
with its own artifact passes `--checkpoint <dir>` instead (its `manifest.json`
and `weights.pt`); this repository's are kept outside the wheel under
`runs/attempts/` ([docs/CONTINUATION_STATE.md](docs/CONTINUATION_STATE.md)). If
the packaged data is missing, `read --checkpoint example` exits `6` with reason
`checkpoint-missing` and names the path, so a broken install never looks like an
empty read. The wheel's metadata version, `tetris_vision.__version__` and the
document's `tool_version` are the same `0.5.12`.

### Releases and updates

New to the tool? Read [docs/USER_GUIDE.md](docs/USER_GUIDE.md): it walks a
newcomer from the release folder to a read, the output document and an update.

A release is a built wheel plus its sha256, and the wheel is the artifact a user
installs. The version policy, the stable Python interface and the release steps are in
[docs/RELEASES.md](docs/RELEASES.md); every change to a user-visible surface is in
[CHANGELOG.md](CHANGELOG.md). Four identifiers move independently - the package version,
`api.API_VERSION`, and the document and state schemas - and one command prints all four:

```powershell
tetris-vision version
```

The supported Python surface needs no checkout or launcher:

```python
from tetris_vision import api

document = api.read("board.png", checkpoint="example")
rows = document["review"]["unresolved"]   # the worklist a person writes into
```

A document can go back to a picture, for a person or for a report:

```powershell
tetris-vision draw --input runs/install-read.json --out runs/install-board.png
```

It is a schematic diagram, not a copy of the source: an unknown cell is drawn as dots
and a hidden cell with a line, so a refusal never looks like an empty cell; the queue and
the hold are drawn slot by slot, an unnamed piece as a grey block with `?`
([examples/state-draw.png](examples/state-draw.png)). It needs only Pillow, so a base
install draws. Where the tool is still weak against this use - host platforms, the
undecoded queue and hold, per-cell confidence - is
[docs/IMPROVEMENT_ANALYSIS.md](docs/IMPROVEMENT_ANALYSIS.md). The queue and the hold now have
their own six slot states in the document, and the packaged model carries an admitted
panel reader: on the documented dense demo it reads four `observed` queue slots
(`T S L J`, `visibility: visible`, `start_observed` and `end_observed` true) and the
hold as `absent`. No accuracy is claimed on any population
([docs/QUEUE_HOLD_READ.md](docs/QUEUE_HOLD_READ.md)).

The `[train]` extra is what `read` needs; the base install still generates, validates and
evaluates, and it can import `api` and read the versions. From `0.5.3` the installed copy
can update itself from the same feed, with no hand copy of a file. Save the feed once and
ask for the newest release when you want it:

```powershell
tetris-vision update --feed "C:/path/to/feed" --save
tetris-vision update --check
tetris-vision update
```

Releases are attached to [GitHub Releases](https://github.com/sieradni/tetris-state-vision/releases),
which needs no web host of its own: a release serves `feed.json` and its wheels by name, so
`https://github.com/sieradni/tetris-state-vision/releases/latest/download` is the whole
channel. Install from a release by the wheel's own URL, and save that address:

```powershell
uv pip install --python .venv/Scripts/python.exe "tetris-state-vision[train] @ https://github.com/sieradni/tetris-state-vision/releases/download/v0.5.12/tetris_state_vision-0.5.12-py3-none-any.whl"
tetris-vision update --feed https://github.com/sieradni/tetris-state-vision/releases/latest/download --save
```

`--feed` also takes a folder or a `file://` URL, and the tool decides what to install from
`feed.json`, not from a file name. A caller that needs one exact version pins it, and the
`uv pip install --upgrade` line still works for an install older than `0.5.3`. Building,
proving and attaching a release are in [docs/RELEASES.md](docs/RELEASES.md) sections 5 and
9; choosing to publish, and the release notes, are reserved decisions
([AGENTS.md](AGENTS.md)).

To rebuild the artifact, run the instrument through the bounded launcher on a
clean tree, writing a new directory and a new report:

```powershell
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 2400 --work-items 21600 --threads 1 --receipt runs\<new receipt>.json -- .venv\Scripts\python.exe -X utf8 scripts/build_example_checkpoint.py --output <new directory> --report <new report>
```

## Review console (local, beside the tool)

`tools/viewer/` reads an image through the bounded launcher, keeps the read the tool wrote
as its own bytes, shows every slot it refused, and writes a person's corrections into a
separate `review.json`. It is stdlib only, binds `127.0.0.1` on port `8765`, and needs no
install beyond this project's own `[train]` extra. One command starts it, with no other
flag - the checkpoint defaults to the artifact the installation carries and is chosen in
the page, and a directory is the page's other choice:

```powershell
.venv/Scripts/python.exe tools/viewer/server.py
```

Then open <http://127.0.0.1:8765/> and choose the checkpoint there (or point it at a
checkpoint directory). `--state-dir`, `--checkpoint` and `--port` remain optional flags.
The stored read is served unchanged, the worklist comes from `review.unresolved` and the
installed `REVIEW_TARGETS`, and a review record is never a label; see
[tools/viewer/README.md](tools/viewer/README.md). There is no screen capture, no hotkey
and no capture pipeline, and the `166` captures remain the owner's **no**.

## Classifying the real captures (local, beside the viewer)

`tools/classify/` is the owner's own console for the `166` captures: one image at a time, a
group chosen by number, an explicit flag, and free-text notes. It is stdlib only, binds
`127.0.0.1` on port `8766`, keeps `runs/classify/{session,labels,groups}.json`, and
**Export groups.json** writes the `166` entries sorted with a digest over the document. The
group it records is a grouping, not a label, and `scripts/bind_real_captures.py` turns that
export plus the label boxes into each record's declared `client_family` and its **lattice**
annotation - see [docs/REAL_BOX_CONVENTION.md](docs/REAL_BOX_CONVENTION.md). A box fixes
`origin`, `u` and `v` and nothing else: every annotation keeps `200` null cells, unknown
layers and `decision: needs_review`, so the captures measure the frame and the refusals and
never become occupancy.

**Scope of this release.** Supported: the library import and analysis path (`VisionState`,
`to_solver_input`), the read tool, the plan and workflow contracts, and - in the console -
the in-page **Generate a synthetic demo image** button, typed image paths, uploads, the
reads they render, the **Review** worklist and **Export**. Out of scope:
**coordinate-click capture through an automated preview** - a board cell's popover needs a
pointer click in a browser you drive yourself, and this checkout's preview reports the click
and delivers no event to the page, so that route is not exercised, not verified and not
promised here. Real captures are out of scope as well: the `166` captures remain the
owner's **no**.

**From the checkout** - contributors, and the launcher recipes below. On Windows,
these commands install the locked dependencies and generate three ancestry groups
(15 images). Each receipt/output path must be new; an existing run is preserved.
The launcher refuses other OSes until an equivalent kernel memory guard is provided.

```powershell
python scripts/run_bounded.py --memory-mib 512 --wall-seconds 120 --work-items 1 --receipt runs/install.json -- uv sync --frozen
python scripts/run_bounded.py --memory-mib 256 --wall-seconds 60 --work-items 15 --receipt runs/demo.json -- .venv/Scripts/python.exe -m tetris_vision generate --count 3 --output runs/demo
```

Launch operations that may exceed 30 seconds with a hidden `Start-Process` and
redirected logs as recorded in docs/CONTINUATION_STATE.md. The supervisor enforces
RAM and wall limits; the child enforces finite generation count. A generic
`--work-items` declaration does not bound arbitrary child code.

Generated images, alpha masks, supported state and separate latent scene records
live beside a checksum manifest and completion sentinel. `validate state.json`
checks the contract. `evaluate --manifest manifest.jsonl --predictions answers.jsonl`
scores predictions of the form `{"sample_id":"...","state":{...}}`; missing
answers fail on readable images. Invoke those through the same bounded launcher. `read IMAGE --checkpoint DIR`
writes one document for one image, with the state, every abstention and its
measured latency; a directory or several inputs are read in one process with
one document, per-image records in a documented order and summary counts; no
document is ever an accepted state ([docs/READ_TOOL.md](docs/READ_TOOL.md)).

The CLI defaults to the diverse profile (variable source geometry and queue flow).
`--profile foundation` retains the original five-family pilot configuration.

The variable-layout preview is [examples/layout-diversity.png](examples/layout-diversity.png),
with explicit [queue layouts](examples/queue-flows.png). Its 67-check milestone
receipt is in docs/evidence/m1/layout.json. The later canonical-frame repair is
verified by 69 checks under docs/evidence/v006/ (current contract gate).

The first preview is [examples/montage.png](examples/montage.png); representative
complete and cropped states are in examples/. The state API is
`tetris_vision.state.VisionState`; strict conversion is
`tetris_vision.adapter.to_solver_input(state, hold_available=...)`.

The original foundation receipt is docs/evidence/foundation.json (f5ed97f's
sources, preserved as historical evidence). No engine
runtime, detector, downloaded weights or existing user images are dependencies.

Optional neural work uses `uv sync --frozen --extra train` through the bounded
launcher (1 GiB / 600 s / one sync). It installs CPU-only PyTorch into `.venv`;
`.venv-cuda` already carries CUDA-enabled torch for accelerator runs. Limits,
threads and launch forms are in [docs/COMPUTE.md](docs/COMPUTE.md).
`tetris_vision.model.TetrisStateNet` exposes the M2 raw heads; preprocessing is
`tetris_vision.preprocess.prepare_image`. The accuracy configuration is distinct
from `ModelConfig.pilot()`, which is for resource, numerical and bounded learning pilots.
Source/gradient/checkpoint gates: 85 checks, docs/evidence/m2-numerics/numerical.json.
Learning, queue/hold joint decoding, real-image evaluation and release gates remain
open; raw head diagnostics do not establish complete-state accuracy.

The first 16-step CPU optimizer pilot is recorded under docs/evidence/m2-learn16/
with [predicted-lattice diagnostics](examples/m2-learn16.png). Its loss decreased,
but geometry remained imprecise and development exact boards were 0/6. The weights
are retained locally at runs/m2-learn16/checkpoint/ with a checksum manifest.
See docs/M2_LEARNING_ACCEPTANCE.md before interpreting or extending this result.

The controlled 128-step study reproduces the first 16 steps exactly. Training
loss decreases, but only the empty training boards are exact and development
boards remain 0/6. [Per-cell errors](examples/m2-learn128-locked-errors.png) and
docs/evidence/m2-learn128/comparison.json record this failure to fit nonempty
boards precisely; no screenshot accuracy is established.

The subsequent time-limited study saved step511/512: all six training boards
match, but ghost pose/geometry still fail the declared fit criterion and
development remains 0/6. Its partial status and errors are retained under
docs/evidence/m2-learn512/; it is not a completed 512-step or quality gate.

The next [streaming curriculum](docs/M2_STREAMING.md) generates fresh states and
positions without caching tensors. Runs execute a verified source archive,
require matching resource admission and save resumable model/Adam/RNG state.
Twenty-nine scoped contract checks and an exact six-update versus3+resume3
native gate pass. A complete768-update study now passes the unchanged640MiB
memory gate, including its exact565-record failure prefix and2.6MiB second-half
peak growth. Development still has0/18 exact boards and1.85-cell mean geometry
error. [Evidence](docs/evidence/m2-stream-learn768-r3/analysis.json) establishes
resource/recovery progress; M2 learning and whole-state quality remain open.

The larger7.69-million-parameter candidate also passed its1GiB resource profile
and completed a128-update diagnostic using exact93+35 recovery. Its four exact
development boards all have no locked blocks; nonempty boards remain0/14 and
active/ghost layers0/36. [Recorded comparison](docs/evidence/m2-stream-accuracy128-r2/analysis.json)
does not establish convergence or real-image accuracy.

The separate fixed4096-update board-model study is complete. Its development
probes have0/18 exact boards and0/36 exact active/ghost layers, with2.01544-cell
geometry error. [Current evidence](docs/evidence/m2-stream-accuracy4096-s10/scope.json)
replays all4,096 training recipes and27 saved probe images and retains native controller/
child/curator receipts. Earlier pressure interruptions and exact optimizer/data
recovery remain recorded separately. The original source and optimizer history
are preserved; this study is not extended. Adequate learning remains open.
The [final baseline report](docs/ACCURACY4096_BASELINE.md) decomposes the independently
replayed errors, including813 invented development cells and32 misses.
The [read-only type-feature diagnostic](docs/LAYER_FEATURE_DIAGNOSTIC.md) now passes
on all three completed models,with unchanged ordinary outputs and independent
report checks. An ancestry-excluded centroid readout provides no obvious fix;
this does not prove that the features lack class information.
The [isolated linear-head fits](docs/TYPE_HEAD_FIT.md) now reach62/64 and64/64
training type labels on those saved features,while both remain0/18 on development.
Original image models are preserved; the conditional pixel replay is complete
([docs/CONDITIONAL_PIXEL_REPLAY.md](docs/CONDITIONAL_PIXEL_REPLAY.md)).

Optional joint queue/hold heads are available with `component_capacity=1..64`;
zero retains the board-only model. Shared role/index queries and masked losses
have numerical and compatibility checks, including unknown-slot and hidden-tail
cases. Pilot and larger configurations now pass bounded warm resource/reload
profiles, and continuous6 versus3+resume3 pilot training recovers exactly.
[M3 scope](docs/M3_COMPONENT_TARGETS.md) records the synthetic final-capture
policy and remaining learning/runtime work; the public inspection API still
leaves queue and hold unknown. Resource and recovery checks establish no accuracy.

The inspection API is `ImageParser.from_checkpoint(path).parse_image(image)` in
`tetris_vision.runtime`. It uses the full image, always returns needs_review (or
unsupported), and leaves queue/hold unknown pending verified component decoding.
Run the guarded CLI with
scripts/inspect_m2_checkpoint.py; its real 16-step-artifact call and seven focused
contracts are scoped in docs/evidence/m2-runtime/. The resulting JSON is there
as state.json. This path is for inspection, not automatic solver input.

The design source is archived in docs/research/Tetris_Vision_Research.md.
See docs/ROADMAP.md for milestones and docs/ANNOTATION.md for label semantics.

Local real-image preparation and audit are described in [docs/CORPUS.md](docs/CORPUS.md).
Imports stay drafts until independently reviewed and permitted. Hashes, related
image groups and externally pinned held-out snapshots protect benchmark identity;
these structural checks are not evidence of label correctness or model accuracy.
The user-approved 166-image folder is retained as an [unlabeled stress set](docs/REAL_STRESS_SET.md),
with seven local overview pages and no board answers or training admission.

## Reproduce the review frontier

The review channel's label-budget frontier has one documented command, beside
[EXP-127](docs/EXPERIMENT_CARDS.md) in [docs/REVIEW_FRONTIER_RESULT.md](docs/REVIEW_FRONTIER_RESULT.md).
Run it from the repository root on a clean tree, exactly as written:

```powershell
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 --wall-seconds 1800 --work-items 92 --threads 1 --receipt runs/exp127-frontier-r10-job.json -- "C:/Users/micha/Code/tetris-state-vision/.venv/Scripts/python.exe" -X utf8 scripts/review_frontier.py --report docs/exp127-frontier-r10.json
```

It writes `runs/exp127-frontier-r10-job.json` and `docs/exp127-frontier-r10.json`, which must reproduce the
recorded frontier: a `0.757241` baseline held-out per-cell F1, a `0.016135` ceiling at `96` reviewed cells
(`0.003865` below the `0.020` floor), and a `+0.016939` uncertainty gain over a uniform draw at `384`
cells. The reviewer is a **simulation** - the synthetic generator's own truth at a training-split board
outside the corpus draw, never a real capture - and the read's least-confident-cell selection is the
pipeline's measured default.

## The frontier as a tool

`scripts/review_frontier.py` is a standalone tool: it takes its paths from arguments, so it runs
from any directory, including outside the repository root, and writes the report exactly where
told (parent directories are created).

What a consumer supplies:

| input | meaning | default |
| --- | --- | --- |
| `--run DIR` | the frozen read's checkpoint directory | the repo's EXP-044 fit |
| `--report PATH` | where the frontier report is written | required |
| `--budget N` | reviewed cells per reviewer board, repeat it | `1,2,4,8,16,32` |
| `--seed N` | a reviewer seed, repeat it | the three declared seeds |
| `--boards N` | reviewer boards per seed, `1`-`12` | `12` |
| `--select RULE` | the selection rule (`uniform`, `uncertainty`) | `uncertainty`, the measured winner |
| `--plan` | print the resolved contract without torch | off |

The reviewer is a **simulation** - the synthetic generator's own truth at an audit-split board
outside the corpus draw - and `real_captures` is `0` in every plan and report; no real capture
is read or labelled.

The frontier needs **two distinct** `--budget` values, the counts its slope is measured over;
one budget is refused rather than silently flattened. Misuse fails fast with exit `2` and
`review_frontier: error: <reason>` on stderr, never a traceback: an unknown `--select` rule, an
unknown flag, a missing `--run` directory, a budget grid that cannot slope, or a report path
that cannot be written. `--help` prints the real flags, states that `uncertainty` is the default
selection rule and that the reviewer is a simulation with zero real captures.

## Current state (2026-11-27)

**EXP-227 (2026-12-16): a sparse diagonal-offset jitter mixture clears the clean `0.975000` and truth `0.980000` bars in every seed and beats its control, while claim `2` is refused in seed `1` on the diagonal `(1.0, 1.0)` stress condition by `0.025633` and no kill fires.** With one sixteenth of batches drawing a diagonal offset of uniform magnitude in `[0.75, 1.0]` cells on both axes (half batches `0.5` cell/`0.03` pitch scale, `0.4375` `0.75` cell/`0.05` pitch scale), the EXP-224 `171,426`-parameter wider-context reader reads learned-frame pooled F1 `0.982489`/`0.982260`/`0.983599` against the reproduced baseline `0.956647`/`0.946244`/`0.969402` (deltas `+0.025842`/`+0.036015`/`+0.014196`, bar `0.975000`) and truth-frame pooled F1 `0.984379`/`0.989986`/`0.990104` against `0.958018`/`0.960227`/`0.970327` (deltas `+0.026360`/`+0.029758`/`+0.019777`, truth bar `0.980000`), with control pooled `0.053310`/`0.056707`/`0.042886` and candidate-minus-control `+0.929179`/`+0.925553`/`+0.940712`. Claim `1` is met in all three seeds, every client median clears in every seed, the seven mild gates and four geometry variants clear in every seed, and claim `3` is met; claim `4` is met (truth false positives `128`/`73`/`72` against `317`/`229`/`244`, `gap_scoring` `0.006476`/`0.007331`/`0.006719` against `0.040253`/`0.038100`/`0.026746`). Claim `2` is refused in seed `1` only: the diagonal `(1.0, 1.0)` stress condition reads `0.655887`/`0.643923`/`0.654930` against baseline `0.663170`/`0.669556`/`0.654781` (differences `-0.007284`/`-0.025633`/`+0.000149`; seed `1` is `0.005633` below the `-0.020000` margin). All nine gates pass at clean `d278782` (receipt `runs/exp227-sparse-diagonal-mixture-job.json`, `2,350.863` s, peak `2,853,376,000` B under `5,632` MiB); `void` is `false`, attribution is `sparse-diagonal-mixture-lifts-but-ood-short`, and no kill fires because every seed clears both bars. Next: EXP-227 is the leading pipeline for the clean and truth bars, not for the full claim `2`; bracket the diagonal exposure between EXP-226 (one eighth, full claim `2` in every seed, clean short by `0.001861` and `0.000234` in seeds `1` and `2`) and EXP-227 (one sixteenth, clean and truth bars in every seed, seed-`1` diagonal stress short by `0.005633` beyond the margin) with EXP-228 at three thirty-seconds (`0.09375`) diagonal `[0.75, 1.0]`-cell exposure on the same wider reader, before any adoption.

**EXP-226 (2026-12-16): a light diagonal-offset jitter mixture clears the full client-and-sweep claim in every seed and lifts truth-frame F1, while the clean bar is still refused by at most `0.001861` in two seeds and no kill fires.** With one eighth of batches drawing a diagonal offset of uniform magnitude in `[0.75, 1.0]` cells on both axes (half batches `0.5` cell/`0.03` pitch scale, `0.375` `0.75` cell/`0.05` pitch scale), the EXP-224 `171,426`-parameter wider-context reader reads learned-frame pooled F1 `0.975663`/`0.973139`/`0.974766` against the reproduced baseline `0.956647`/`0.946244`/`0.969402` (deltas `+0.019016`/`+0.026895`/`+0.005364`, bar `0.975000`) and truth-frame pooled F1 `0.989408`/`0.986594`/`0.978251` against `0.958018`/`0.960227`/`0.970327` (deltas `+0.031389`/`+0.026367`/`+0.007923`, truth bar `0.980000`), with control pooled `0.046855`/`0.058922`/`0.045360` and candidate-minus-control `+0.928807`/`+0.914218`/`+0.929406`. The diagonal `(1.0, 1.0)` stress condition reads `0.656997`/`0.658488`/`0.662905` against baseline `0.663170`/`0.669556`/`0.654781` (differences `-0.006173`/`-0.011068`/`+0.008124`, all within the `-0.020000` margin), every client median clears in every seed, and claim `2` is met in all three seeds; claim `1` is refused in seeds `1` and `2` (shortfalls `0.001861` and `0.000234` below `0.975000`), claim `3` is met, and claim `4` is met (truth false positives `35`/`108`/`159` against `317`/`229`/`244`, `gap_scoring` `0.009727`/`0.008750`/`0.015237` against `0.040253`/`0.038100`/`0.026746`). All nine gates pass at clean `506ed4b` (receipt `runs/exp226-light-diagonal-mixture-job.json`, `2,137.752` s, peak `2,806,288,384` B under `5,632` MiB); `void` is `false`, attribution is `light-diagonal-mixture-subfloor-or-mixed`, and no kill fires because seeds `0` and `1` clear the truth `0.980000` bar (`0.989408` and `0.986594`). Next: halve the diagonal exposure again (one sixteenth of batches, magnitude `[0.75, 1.0]` cells) on the same wider reader as EXP-227 to recover the `0.975000` clean bar in every seed while keeping the diagonal stress gain.

**EXP-225 (2026-12-16): a heavy diagonal-offset jitter mixture closes the diagonal stress shortfall in every seed and clears the sweep, while the clean bar is refused in every seed and no kill fires.** A three-component mixture (half `0.5` cell/`0.03` pitch scale, a quarter `0.75` cell/`0.05` pitch scale, a quarter diagonal offset uniform in `[0.75, 1.25]` cells with independent signs and `0.05` pitch scale) on the EXP-224 `171,426`-parameter wider-context reader reads learned-frame pooled F1 `0.966795`/`0.972627`/`0.956418` against the reproduced baseline `0.956647`/`0.946244`/`0.969402` (deltas `+0.010148`/`+0.026383`/`-0.012984`, bar `0.975000`) and truth-frame pooled F1 `0.977976`/`0.983454`/`0.966061` against `0.958018`/`0.960227`/`0.970327` (deltas `+0.019957`/`+0.023227`/`-0.004266`, truth bar `0.980000`), with control pooled `0.054257`/`0.060165`/`0.046494` and candidate-minus-control `+0.912538`/`+0.912463`/`+0.909925`. The diagonal `(1.0, 1.0)` stress condition reads `0.664091`/`0.667300`/`0.666940` against baseline `0.663170`/`0.669556`/`0.654781` (differences `+0.000920`/`-0.002255`/`+0.012160`, all within the `-0.020000` margin; EXP-224's seed-1 shortfall is closed), the 13-condition sweep, the seven mild gates and the four geometry variants clear in every seed, and claim `1` is refused in all three seeds (seed `2` is also below baseline by `-0.012984`); claim `2` is refused in seed `2` only on the `fourtris` client median (`0.973913` against `1.000000`, difference `-0.026087` beyond the `0.020000` margin), claims `3` and `4` are met (truth false positives `83`/`107`/`163` against `317`/`229`/`244`, `gap_scoring` `0.021522`/`0.014375`/`0.032422` against `0.040253`/`0.038100`/`0.026746`), and no kill fires because seed `1` clears the truth `0.980000` bar (`0.983454`). All nine gates pass at clean `675b05e` (receipt `runs/exp225-diagonal-mixture-job.json`, `2,795.983` s, peak `2,818,822,144` B under `5,632` MiB); `void` is `false`, attribution is `diagonal-mixture-subfloor-or-mixed`. Next: the heavy diagonal mixture over-corrects the clean read; test a lighter diagonal mixture (one eighth of batches, magnitude `[0.75, 1.0]` cells) on the same wider reader as EXP-226 to keep the diagonal stress gain while recovering the `0.975000` clean bar and the seed-2 client median.

**EXP-224 (2026-12-16): a residual wider-context whole-board reader clears the higher clean bar, lifts truth-frame F1, and beats its matched control, with claim `2` refused on one severe diagonal-offset stress condition and no kill firing.** Adding a parallel `64 -> 64` `3 x 3` context branch with dilations `2`, `4`, `8` and a zero-initialised `1 x 1` output to the EXP-214 reader raises learned-frame pooled F1 to `0.980776`/`0.982154`/`0.986272` against the reproduced baseline `0.956647`/`0.946244`/`0.969402` (deltas `+0.024129`/`+0.035909`/`+0.016870`, bar `0.975000`) and truth-frame pooled F1 to `0.976079`/`0.991856`/`0.991514` against `0.958018`/`0.960227`/`0.970327` (truth bar `0.980000` cleared in seeds 1 and 2), with control pooled `0.056693`/`0.057779`/`0.042956` and candidate-minus-control `+0.924083`/`+0.924375`/`+0.943316`. Every client median matches or exceeds baseline (`fourtris` `0.989957`/`1.000000`/`1.000000`, `fourwide` `0.970285`/`0.987268`/`0.977734`, `blueprint` `1.000000`/`0.988877`/`1.000000`), all seven mild stress gates and all four geometry variants clear, and the truth false-positive count falls from `317`/`229`/`244` to `203`/`46`/`56` with `gap_scoring` down from `0.040253`/`0.038100`/`0.026746` to `0.006718`/`0.007322`/`0.007082`. Claim `2` is refused only in seed `1` on `offset_xy_1.0` (`0.645638` against `0.669556`, difference `-0.023918`, below `-0.020000`). All nine gates pass at clean `47ddff8` (receipt `runs/exp224-wider-context-job.json`, `2,010.257` s, peak `2,781,700,096` B under `5,632` MiB); `void` is `false`, claims `1`, `3` and `4` are met, claim `2` is refused, no kill fires and attribution is `wider-context-lifts-but-ood-short`. Next: test a diagonal-offset mixture-jitter trainer on the same wider reader to close the seed-1 stress shortfall while preserving the higher clean and truth bars; do not adopt until claim `2` clears in every seed.

**EXP-223 (2026-12-16): a learned vertical detector trained on the ten fitted clients fits those layouts and reaches no held-out board, firing the kill in every seed and closing the learned-detector cue on the fitted-layout split.** A `14,081`-parameter `RowDetector` trained from scratch on one fixed `480`-board fitted-client corpus over the prepared frame's channel-mean grayscale band `+-96` px around the EXP-187 predicted column (`48 x 160`, `160`-bin softmax expectation, Adam, `L1`, `40` epochs) reproduces the fitted layouts (IoU share `0.714286`/`0.589286`/`0.625000`, median absolute row error `0.048047`/`0.131088`/`0.207745` cells) and fitted real-match clients (`0.416667`/`0.916667`/`0.958333`; `0.212999`/`0.098147`/`0.067990` cells) but reaches held-out real-match share `0.000000` with median error `2.651376`/`2.331783`/`2.287521` cells (naming `0.200000`) and held-out layout share `0.000000` with median error `3.676548`/`4.045755`/`4.949842` cells (naming `0.166667`/`0.125000`/`0.208333`); pooled decision share is `0.000000` against the matched permuted-target control's `0.000000` (margin `0.000000`), pooled median error is `2.659734`/`2.347647`/`2.607835` cells against the `0.60` kill bar (control held-out medians `2.826730`/`2.768916`/`2.628971` and `3.605000`/`5.056008`/`2.974359`), the V-419 split is `42`/`42` of `84` boards, all nine gates pass at clean `b2e196c` (receipt `runs/exp223-learned-panel-row-job.json`, `1,937.272` s, peak `2,192,986,112` B under `5,632` MiB), `void` is `false`, the kill fires in every seed, attribution is `learned-detector-fails`, and both claims are refused. Diagnosis: the detector memorises the appearance and vertical position of the ten fitted layouts and carries no layout-invariant panel-row cue to the three never-fitted real-match clients or the two never-fitted layouts; the panel-row ground now has four closed routes on the ten fitted layouts (EXP-207, EXP-208, EXP-209, EXP-223). Next direction: a successor card must name a layout-invariant vertical cue measured on new layouts (a user decision) or move to another open state target with a held-out split. Report `docs/exp223-learned-panel-row.json`.

**EXP-222 (2026-12-16): label-free test-time rotation canonicalisation by reader confidence degrades rotated boards and fires the kill in every seed, closing the rotation-handling line on the clean frame head.** The candidate keeps the unchanged EXP-212 clean frame head and EXP-214 calibrated-mixture reader, searches the fixed 17-angle grid `(0, -1, +1, -2, +2, -3, +3, -4, +4, -5, +5, -6, +6, -7, +7, -8, +8)` degrees, maps each predicted frame back to the input with the inverse rotation affine, rectifies the prepared image and picks the angle by the unsupervised mean absolute reader logit over all `200` cells (ties keep the earlier, smaller-correction angle); baseline is the same head and reader at angle `0` reproduced exactly, and control is the same pipeline selecting the smallest score instead; the card was fixed before the run, no retraining and no router enter. Attempt 1 failed on a `Compact` attribute read as a mapping (V-432); attempt 2 was refused by launch-budget pricing because attempt 1 left no priced record, and attempt 3 passed all eight gates in all three seeds at clean `b021b81` (receipt `runs/exp222-canonical-clean-head-attempt3-job.json`, `2,339.102` s, peak `4,306,632,704` B under `5,632` MiB); `void` is `false`, the kill fires in every seed, attribution is `canonicalised-clean-head-no-rotation-gain`, claim `1` is refused, claims `2`, `4` and `5` are met and claim `3` is refused. Candidate clean pooled F1 is `0.962183`/`0.941997`/`0.970224` against baseline `0.956647`/`0.946244`/`0.969402` (differences `+0.005535`/`-0.004247`/`+0.000822`), control `0.618437`/`0.670121`/`0.665374`, candidate minus control `+0.343746`/`+0.271876`/`+0.304850`, baseline oracle `0.958018`/`0.960227`/`0.970327` and candidate oracle the same. At `client_rotate_+5` candidate pooled F1 is `0.567876`/`0.552090`/`0.608498` against baseline `0.722689`/`0.727723`/`0.731937` (gains `-0.154813`/`-0.175634`/`-0.123439`; median frame `0.905207`/`0.852307`/`0.830027` against `0.601968`/`0.665269`/`0.609275`); at `client_rotate_-5` it is `0.575820`/`0.516575`/`0.610520` against `0.676053`/`0.641478`/`0.704080` (gains `-0.100233`/`-0.124903`/`-0.093560`; frame `0.874279`/`0.874651`/`0.809428` against `0.658984`/`0.672929`/`0.641386`); the diagnostic `+8` arm is `0.439107`/`0.402306`/`0.459528` against `0.553186`/`0.565559`/`0.573238`. Geometry differences (aspect 0.92/1.08) are `-0.019822`/`-0.000994`, `-0.062717`/`-0.006331` and `-0.033204`/`-0.005813`; small-rotation differences (+2/-2) are `-0.066298`/`-0.078202`, `-0.078408`/`-0.064501` and `-0.040058`/`-0.052982`; seed 1 misses the absolute bar at `0.847453` and `0.836798`. Clean frame error median is `0.207261`/`0.236665`/`0.198772` cells against baseline `0.225122`/`0.261093`/`0.234896`, with p95 `0.310600`/`0.447440`/`0.459832` and p99 `0.321965`/`0.589715`/`0.477588`. On clean boards the search picks near identity (seed 0 angle `0` on `70` boards, `-1` on `12`, `1` on `37`, `2` on `1`; seed 1 `0` on `81`; seed 2 `0` on `84`); on rotated boards the winner is spread across wrong angles (client_rotate_+5 seed 0 `-5` on `30`, `-4` on `18`, `+3` on `18` of `120`; client_rotate_+8 `-8` on `42`/`65`/`81`). Mean selected reader score is `8.664583`/`8.681554`/`8.427981` against control `7.466339`/`7.655701`/`7.240949`: the reader stays confident on mislocated rotated crops, so reader confidence is not an orientation selector. The kill fires in every seed: seeds 0 and 2 on all four rotation clauses, and seed 1 also on `clean_f1_not_above_baseline` (`0.941997` below `0.946244`). Report `docs/exp222-canonical-clean-head.json`. Next direction: rotation handling on the single clean frame head is exhausted; the next open parser ground is the panel-row read.

**EXP-221 (2026-12-16): a clean-warm-started rotation fine-tune still loses clean and aspect precision, misses the rotation bar in two seeds and fires no kill.** The candidate copies the trained EXP-212 clean frame head and fine-tunes it for `12` epochs at `lr = 3e-4` (Adam, `weight_decay = 1e-4`, cosine) on clean truth plus rotated truth (`[-8, 8]` degrees, seed `215000 + epoch`), feeding the EXP-214 calibrated-mixture reader on its `840` fit crops; baseline is the unchanged EXP-212 clean head with the EXP-214 reader and control is the EXP-212 permuted-target head (seed `211999`) with flipped read labels; the card was fixed before the run and no router enters. All eight gates pass in all three seeds at clean `cc9e650` (receipt `runs/exp221-warm-start-rotation-job.json`, `2,318.460` s, peak `4,162,031,616` B under `5,632` MiB); `void` is `false`, the kill does not fire, attribution is `warm-started-rotation-frame-fails`, and claims `1`, `2`, `3` and `5` are refused while claim `4` is met. Candidate clean pooled F1 is `0.896860`/`0.901535`/`0.863155` against baseline `0.956647`/`0.946244`/`0.969402` (differences `-0.059788`/`-0.044709`/`-0.106247`), control `0.002597`/`0.001800`/`0.060244`, candidate minus control `+0.894263`/`+0.899735`/`+0.802912`, baseline-oracle `0.958018`/`0.960227`/`0.970327` and candidate-oracle `0.954599`/`0.953799`/`0.968183`. At `client_rotate_+5` candidate pooled F1 is `0.903008`/`0.936009`/`0.857475` against baseline `0.722689`/`0.727723`/`0.731937` (improvements `0.180318`/`0.208285`/`0.125537`; median frame `0.404999`/`0.210088`/`0.283618` against `0.601968`/`0.665269`/`0.609275`); at `client_rotate_-5` it is `0.847650`/`0.930175`/`0.799303` against `0.676053`/`0.641478`/`0.704080` (`0.171597`/`0.288697`/`0.095223`; frame `0.429706`/`0.324715`/`0.429583` against `0.658984`/`0.672929`/`0.641386`); the diagnostic `+8` arm is `0.873156`/`0.922696`/`0.877789` against `0.553186`/`0.565559`/`0.573238`. Claim `1` (`the_warm_started_rotation_frame_closes_the_rotation_gap`) is **refused**: seed 0 misses the `+5` frame bar (`0.404999` above `0.350000`) and both `-5` bars (`0.847650` below `0.850000`, frame `0.429706`), seed 2 misses the `-5` pooled and frame bars (`0.799303`, `0.429583`), and seed 1 clears both. Claim `2` (`the_clean_population_is_kept`) is **refused** in every seed on the harm margin (`-0.059788`/`-0.044709`/`-0.106247`), with `fourwide` accuracy p50 `0.930000`/`0.942500`/`0.907500` and F1 p95 `0.847280`/`0.898081`/`0.779545` below their bars. Claim `3` (`the_geometry_variants_hold`) is **refused** in every seed: aspect differences `-0.071404`/`-0.091203`, `-0.037041`/`-0.057419` and `-0.117377`/`-0.118100`; small-rotation differences `-0.035814`/`-0.034206`, `+0.009058`/`+0.050079` and `-0.068402`/`-0.094910`; seed 2 `aspect_1.08` is `0.846558` below `0.850000`. Claim `4` (`the_control_does_not_lift`) is **met** in all three seeds (`+0.894263`/`+0.899735`/`+0.802912`). Claim `5` (`the_frame_error_is_kept_on_clean_boards`) is **refused** in seeds 0 and 2: seed 0 median is `0.368271` cells above `0.350000` with p95 `0.806796` and p99 `1.019590`; seed 2 median `0.251063` clears but p95 `1.150926` and p99 `1.217991` exceed `0.600000`/`0.750000`, with `fourwide` median `1.047802` cells against baseline `0.442744`; seed 0 `fourwide` median is `0.654897` against `0.219478` and seed 1 `0.407593` against `0.180815`; seed 1 clears the claim with median `0.277652`, p95 `0.474983`, p99 `0.622846`. Clean median frame error is `0.368271`/`0.277652`/`0.251063` cells against baseline `0.225122`/`0.261093`/`0.234896`; per-client `fourwide` candidate median frame error is `0.686291`/`0.767370`/`0.575188` cells against baseline `0.219478`/`0.180815`/`0.442744`. No kill clause fires in any seed; report `docs/exp221-warm-start-rotation.json`. Diagnosis: the clean and aspect loss is not a from-scratch optimisation effect, because it persists after a 12-epoch warm start from the clean solution; the rotation objective itself moves the shared head away from the clean/aspect optimum. Next direction: test-time rotation-canonicalised inference with the unchanged EXP-212 clean frame head, to be pre-registered as EXP-222.

**EXP-220 (2026-12-16): confidence-based per-board selection between the clean and rotated specialist arms fires the kill in every seed and closes the confidence-dual line.** The candidate reproduces the EXP-212 clean frame head with the EXP-214 calibrated-mixture reader (`baseline` arm) and the EXP-215 rotation-augmented frame head with its own EXP-214 reader (`rotated` arm), each reader trained only on its own `840` fit crops, and selects one arm per board by the reader's own mean absolute logit over visible cells (rotated iff strictly greater, else baseline), with the opposite-arm selection as control; the card was fixed before the run. Attempt 1 failed on a numpy median call in the selection summary (V-431); the repaired harness at clean `2d82f82` passed all nine gates in all three seeds (receipt `runs/exp220-confidence-dual-attempt2-job.json`, `2,180.112` s, peak `4,108,206,080` B under `5,632` MiB); `void` is `false`, the kill fires in every seed, attribution is `confidence-dual-selection-fails`, and all five claims are refused. Candidate clean pooled F1 is `0.958865`/`0.897933`/`0.950152` against baseline `0.956647`/`0.946244`/`0.969402`, rotated arm `0.915730`/`0.914941`/`0.921413`, control `0.913426`/`0.961797`/`0.941831`, and per-board truth oracle selection `0.968241`/`0.969428`/`0.969992`. The median reader confidence is `8.818120`/`8.988641`/`8.766994` for baseline against `8.044048`/`8.536444`/`8.520316` for rotated (median gap `-0.890312`/`-0.424124`/`-0.462775`), and the clean rotated-selected share is `0.008333`/`0.358333`/`0.333333`. Rotated-selected shares are `0.300000`/`0.891667`/`0.866667` at `client_rotate_+5`, `0.083333`/`0.658333`/`0.700000` at `-5`, `0.041667`/`0.441667`/`0.358333` at `aspect_0.92` and `0.016667`/`0.375000`/`0.341667` at `aspect_1.08`. The rotation-gap claim is **refused** (seed 0 `+5` candidate `0.763559` and `-5` `0.706420`; seed 1 `-5` `0.840241` with frame `0.479478` cells; seed 2 meets both); the clean-population claim is **refused** in seed 1 (`0.897933` against baseline `0.946244`, shortfall `0.048311`); the geometry-variant claim is **refused** in seed 1 (`aspect_0.92` difference `-0.052488`, `aspect_1.08` `-0.040962`); the control claim is **refused** in seeds 1 and 2 (`-0.063864` and `0.008321` candidate minus control); the clean-frame-error claim is **refused** in seed 1 (median `0.399636` against baseline `0.261093`). The kill fires in every seed: seed 0 on `rotate_plus5_below` (`0.763559` below `0.800000`), seeds 1 and 2 on `control_gap_below` (`-0.063864` and `0.008321` below `0.020`). The truth oracle selector beats both arms in every seed, so the arms are complementary and the selector signal is the failure. Report `docs/exp220-confidence-dual.json`; next card EXP-221 clean-warm-started rotation fine-tune.

**EXP-219 (2026-12-16): a teacher-anchored rotation-augmented frame head keeps the rotation gain and the clean-frame-error claim but still fails the clean-population and geometry-variant claims.** The candidate trains one rotation-augmented student on rotated truth frames (rotation uniform in `[-8, 8]` degrees, seed `215000 + epoch`) plus a clean-input consistency term to the frozen EXP-212 clean teacher (`DISTILL_WEIGHT = 1.0`), feeding the EXP-214 calibrated-mixture reader, with baseline the EXP-212 clean frame head plus the same reader reproduced exactly and control the same anchored trainer with permuted frame targets and teacher outputs (seed `211999`) and flipped read labels; the card was fixed before the run. All eight gates pass in all three seeds at clean `e754e5b` (receipt `runs/exp219-teacher-anchored-rotation-job.json`, `3,108.274` s, peak `4,163,096,576` B under `5,632` MiB); `void` is `false`, the kill does not fire, and attribution is `teacher-anchored-rotation-frame-gap-closed-clean-short`. Candidate clean pooled F1 is `0.896088`/`0.916854`/`0.896939` against baseline `0.956647`/`0.946244`/`0.969402`, control pooled `0.002741`/`0.003941`/`0.002361`, candidate minus control `0.893347`/`0.912913`/`0.894579`, and truth-frame pooled baseline `0.958018`/`0.960227`/`0.970327` against candidate `0.965042`/`0.962771`/`0.954008`. The rotation-gap claim is **met** in all three seeds: at `client_rotate_+5` candidate learned pooled is `0.921977`/`0.951395`/`0.914020` against baseline `0.722689`/`0.727723`/`0.731937` (improvement `0.199288`/`0.223671`/`0.182083`), with frame error `0.214460`/`0.259561`/`0.281121` cells against baseline `0.601968`/`0.665269`/`0.609275`; at `client_rotate_-5` candidate is `0.949847`/`0.950336`/`0.880452` against `0.676053`/`0.641478`/`0.704080` (improvement `0.273795`/`0.308858`/`0.176371`), with frame error `0.258036`/`0.267101`/`0.345632` cells against `0.658984`/`0.672929`/`0.641386`; at diagnostic `client_rotate_+8` candidate is `0.936570`/`0.946185`/`0.906215` against baseline `0.553186`/`0.565559`/`0.573238`, with frame error `0.342782`/`0.357461`/`0.464114` against `1.067650`/`1.032519`/`1.055537`. The clean-population claim is **refused** in every seed (clean pooled shortfalls `0.060560`/`0.029390`/`0.072463` against the `0.020` harm margin; `fourwide` accuracy p50 `0.935000` in seeds 0/2 and p95 `0.870405` in seed 2); the geometry-variant claim is **refused** (aspect differences `-0.087628`/`-0.071305`, `-0.065654`/`-0.011322`, `-0.106106`/`-0.103714`); the control and clean-frame-error claims are **met** (clean median `0.275240`/`0.313743`/`0.237853` against baseline `0.225122`/`0.261093`/`0.234896`, p95 `0.495084`/`0.392508`/`0.587695`, p99 `0.513873`/`0.427484`/`0.622501`). The clean loss is at the student frame head: candidate truth-frame pooled is near baseline, and the clean frame error tail rises while the aspect variants lose `0.07`-`0.11`. Report `docs/exp219-teacher-anchored-rotation.json`; next card EXP-220 confidence-selected dual frame heads with separate readers.

**EXP-218 (2026-12-16): a learned small-versus-large rotation gate under-routes large rotations and fires the kill, closing the gated-dual line.** The candidate trains the unchanged EXP-212 clean frame head and the EXP-215 rotation-augmented frame head (rotation uniform in `[-8, 8]` degrees, seed `215000 + epoch`), a binary `GateNet` on balanced synthetic total orientation in `[-2, 2]` versus `[4, 8]` degrees (seed `218000 + epoch`), selects the rotated head when the gate logit is positive and the clean head otherwise with no inference resampling, and trains the calibrated reader on both heads' `1,680` paired fit crops; the card was fixed before the run. Attempt 1 failed at clean `6527459` on a gate mask shape (V-430); the repaired harness at clean `4b4c298` passed all eight gates in all three seeds (receipt `runs/exp218-gated-dual-attempt3-job.json`, `5,009.862` s, peak `4,195,078,144` B under `5,632` MiB); `void` is `false`, the kill fires, and attribution is `gated-dual-head-no-rotation-gain`. Candidate clean pooled F1 is `0.950936`/`0.971525`/`0.969920` against baseline `0.956647`/`0.946244`/`0.969402`, control pooled `0.018027`/`0.017391`/`0.007111`, candidate minus control `0.932909`/`0.954134`/`0.962809`, and truth-frame pooled baseline `0.958018`/`0.960227`/`0.970327` against candidate `0.923899`/`0.941575`/`0.967119`. The rotation-gap claim is **refused** (seed 1 meets it): at `client_rotate_+5` candidate learned pooled is `0.722898`/`0.882885`/`0.706661` against baseline `0.722689`/`0.727723`/`0.731937` (improvement `0.000209`/`0.155162`/`-0.025276`), with frame error `0.597431`/`0.282768`/`0.609275` cells against baseline `0.601968`/`0.665269`/`0.609275`; at `client_rotate_-5` candidate is `0.765227`/`0.859919`/`0.688818` against `0.676053`/`0.641478`/`0.704080` (improvement `0.089174`/`0.218441`/`-0.015263`), with frame error `0.652865`/`0.265550`/`0.639462` against `0.658984`/`0.672929`/`0.641386`; at diagnostic `client_rotate_+8` candidate is `0.760059`/`0.842468`/`0.684315` against baseline `0.553186`/`0.565559`/`0.573238`, frame error `0.438100`/`0.417495`/`1.030505` against `1.067650`/`1.032519`/`1.055537`, and truth-frame pooled stays high. The clean-population claim is **met** in all three seeds: `fourwide` p50 `0.954885`/`0.960769`/`0.931783` against banked `0.401248`/`0.404830`/`0.390751`, p95 `0.973913`/`0.980495`/`0.958998`, p99 `0.977865`/`0.993158`/`0.971727`, cell-accuracy p50 `0.985000`/`0.987500`/`0.980000`. The geometry-variant claim is **refused** in seed 0 only (`aspect_0.92` `0.943359` vs `0.961098`, difference `-0.017739`; `aspect_1.08` `0.949719` vs `0.960000`, difference `-0.010281`; `client_rotate_+2` `0.860187` vs `0.942431`, difference `-0.082244`; `client_rotate_-2` `0.877527` vs `0.933673`, difference `-0.056145`), while seeds 1 and 2 hold all four. The control claim is **met** and the frame-error claim is **met** in all three seeds: clean learned-frame median is `0.225122`/`0.261093`/`0.234896` cells, exactly baseline, with candidate p95 `0.332230`/`0.447308`/`0.466107` and p99 `0.366185`/`0.467142`/`0.473232`. The kill fires in seeds 0 and 2 on `rotate_plus5_below` (`0.722898` and `0.706661` below `0.800000`), closing the gated-dual ground. Diagnosis: the router sends 0% of clean and +/-2 boards to the rotated head and only 25%/53.333%/0% at `+5` (40.833%/53.333%/1.667% at `-5`; 54.167%/67.500%/23.333% at `+8`), with clean gate median logit `-9.2561`/`-12.3116`/`-14.7249`; in seed 1 where it routes about half of `+5` and `-5`, every rotation clause clears (frame `0.282768`/`0.265550` cells), so route coverage, not the rotated head's residual error, is the failure. The EXP-217 fit-scale issue is removed: no inference resampling, clean boards route entirely to the clean head, and clean frame medians equal baseline exactly; the remaining clean and geometry cost is the reader trained on paired head crops (seed 0 truth-frame oracle drops from `0.958018` to `0.923899`). Report `docs/exp218-gated-dual.json`; DIRECTION addendum one hundred and forty-four. Next: a teacher-anchored rotation-augmented frame head (EXP-219).

**EXP-217 (2026-12-16): a separate orientation head fails to close the rotated localisation gap and fires the kill in every seed.** The candidate trains a separate `AngleNet` on synthetic rotations in `[-8, 8]` degrees (seed `217000 + epoch`), rotates the input by the predicted correction, runs the unchanged EXP-212 frame head, and maps the prediction back; the card was fixed before the run. All eight gates pass in all three seeds at clean `a8b9bf4` (receipt `runs/exp217-orientation-frame-job.json`, `5,073.895` s, peak `4,086,263,808` B under `5,632` MiB); `void` is `false`, the kill fires, and attribution is `orientation-head-fails`. Candidate clean pooled F1 is `0.948810`/`0.911790`/`0.870023` against baseline `0.956647`/`0.946244`/`0.969402` and the `0.560030` bar over banked `0.540030`, with control pooled `0.006610`/`0.001079`/`0.003209` and candidate minus control `0.942199`/`0.910712`/`0.866815`; truth-frame pooled is baseline `0.958018`/`0.960227`/`0.970327` and candidate `0.958630`/`0.935203`/`0.942509`. The rotation-gap claim is **refused**: at `client_rotate_+5` candidate learned pooled is `0.683160`/`0.703572`/`0.678954` against baseline `0.722689`/`0.727723`/`0.731937` (improvement `-0.039529`/`-0.024151`/`-0.052983`), with frame error `0.735228`/`0.688320`/`0.720751` cells against baseline `0.601968`/`0.665269`/`0.609275`; at `client_rotate_-5` candidate is `0.682695`/`0.684517`/`0.683702` against `0.676053`/`0.641478`/`0.704080` (improvement `0.006642`/`0.043039`/`-0.020378`), with frame error `0.732097`/`0.656309`/`0.645260` against `0.658984`/`0.672929`/`0.641386`; diagnostic `client_rotate_+8` candidate is `0.484519`/`0.526724`/`0.471487` against baseline `0.553186`/`0.565559`/`0.573238`, frame error `1.295619`/`1.181437`/`1.186157` against `1.067650`/`1.032519`/`1.055537`, and truth-frame pooled `0.960876`/`0.938225`/`0.941176` against baseline `0.963075`/`0.963733`/`0.972057`. The clean-population claim is **refused** in seeds `1` and `2` (pooled `0.911790` and `0.870023` below baseline minus `0.020`, and seed 2 `fourwide` p95 `0.881859` below `0.900000`), though seed 0 meets it (`0.948810` within harm); the geometry-variant claim is **refused** in seeds `1` and `2` (`aspect_0.92` differences `-0.076263` and `-0.138012`, `aspect_1.08` `-0.032458` and `-0.089406`, `client_rotate_+2` `-0.036219` and `-0.097618`, `client_rotate_-2` `-0.037721` and `-0.089430` against the `0.030` margin) while seed 0 holds all four. The control claim is **met** and the frame-error-kept claim is **met** in all three seeds: clean learned-frame median is `0.224510`/`0.245703`/`0.244224` cells against baseline `0.225122`/`0.261093`/`0.234896`, with candidate `p95` `0.375284`/`0.368789`/`0.493364` and `p99` `0.417487`/`0.432178`/`0.551665`. The kill fires in every seed on `rotate_plus5_below`, closing the orientation-head line. Diagnosis from the angle breakdown: the head predicts the correction sign but under-corrects large rotations (clean median absolute error `0.604041`/`0.319671`/`0.813809` degrees, p95 `1.611964`/`1.969994`/`1.932746`; at `+5` predicted correction `-4.421175`/`-3.743403`/`-4.122912` degrees against `-5`, median absolute error `0.586553`/`1.256239`/`0.877443`; at `-5` `+3.135180`/`+2.381101`/`+2.542640` against `+5`, error `1.865354`/`2.618541`/`2.457715`; at `+8` `-6.138816`/`-4.813835`/`-5.593034` against `-8`, error `1.862314`/`3.190664`/`2.408096`). The correction warp also scales content by `fit` (about `0.91` at `5` degrees and `0.82` at `8`), unlike the renderer's expanded-canvas rotation, so the clean frame head sees an out-of-distribution scale/border even at small residual; at `+5` seed 0 with `0.59` degrees residual the frame error still rises to `0.735` cells against `0.602`. The rotated fit crops also degrade the reader (truth-frame pooled drops in seeds `1`/`2`). Report `docs/exp217-orientation-frame.json`; DIRECTION addendum one hundred and forty-three. Next: a learned small-versus-large rotation gate selects between the unchanged EXP-212 clean head and the EXP-215 rotation-augmented head without resampling the input.

**EXP-216 (2026-12-16): a mixture-augmented frame head keeps the rotated localisation gain but still fails the clean-population, geometry-variant and clean-frame-error claims.** The candidate trains the EXP-212 frame head with a `0.5` probability mixture of unrotated samples and samples rotated uniform in `[-8, 8]` degrees (seed `216000 + epoch`) feeding the EXP-214 calibrated-mixture reader, with the card fixed before the run. All eight gates pass in all three seeds; the 3-seed report is at clean `6aeedce` (receipt `runs/exp216-mixture-frame-job.json`, `2,934.01` s, peak `4,168,454,144` B under `5,632` MiB); `void` is `false`, the kill does not fire, and attribution is `mixture-augmented-frame-gap-closed-clean-short`. Candidate clean pooled F1 is `0.885189`/`0.904880`/`0.896139` against baseline `0.956647`/`0.946244`/`0.969402` and the `0.560030` bar over banked `0.540030`, with control pooled `0.025952`/`0.024122`/`0.010193` and candidate minus control `0.859237`/`0.880758`/`0.885947`; truth-frame pooled is baseline `0.958018`/`0.960227`/`0.970327` and candidate `0.955810`/`0.957838`/`0.959453`. The rotation-gap claim is **met**: at `client_rotate_+5` candidate learned pooled is `0.925717`/`0.940752`/`0.919052` against baseline `0.722689`/`0.727723`/`0.731937` (improvement `0.203028`/`0.213029`/`0.187115`), with frame error `0.263072`/`0.238315`/`0.245785` cells against baseline `0.601968`/`0.665269`/`0.609275`; at `client_rotate_-5` candidate is `0.929394`/`0.947153`/`0.900912` against `0.676053`/`0.641478`/`0.704080` (improvement `0.253342`/`0.305675`/`0.196832`), with frame error `0.319325`/`0.306186`/`0.349001` against `0.658984`/`0.672929`/`0.641386`; diagnostic `client_rotate_+8` candidate is `0.949201`/`0.933747`/`0.901796` against baseline `0.553186`/`0.565559`/`0.573238`, frame error `0.294675`/`0.421973`/`0.435711` against `1.067650`/`1.032519`/`1.055537`, and truth-frame pooled `0.958952`/`0.961633`/`0.965396` against baseline `0.963075`/`0.963733`/`0.972057`. The clean-population claim is **refused** in every seed: candidate pooled is more than `0.020` below baseline in all three seeds (shortfalls `0.071459`/`0.041365`/`0.073263`), all three seeds have `fourwide` cell accuracy p50 `0.935000`/`0.940000`/`0.935000` below `0.950000`, and all three have `fourwide` p95 `0.859240`/`0.887079`/`0.869318` below `0.900000`, though every client median beats its banked median and every p99 clause clears. The geometry-variant claim is **refused**: `aspect_0.92` candidate is `0.888306`/`0.886401`/`0.881652` against baseline `0.961098`/`0.944240`/`0.970456` and `aspect_1.08` candidate is `0.884919`/`0.913059`/`0.856817` against baseline `0.960000`/`0.938890`/`0.964658`, so the `0.030` no-harm margin fails on `aspect_0.92` in every seed (shortfalls `0.072792`/`0.057839`/`0.088804`) and on `aspect_1.08` in seeds `0` and `2` (shortfalls `0.075081` and `0.107841`; seed 1 shortfall `0.025831` stays within margin), while `client_rotate_+2` candidate `0.948641`/`0.957257`/`0.939762` against baseline `0.942431`/`0.925862`/`0.951971` and `client_rotate_-2` candidate `0.927384`/`0.950638`/`0.929431` against baseline `0.933673`/`0.901299`/`0.953986` hold. The control claim is **met**; the frame-error-kept claim is **refused** in seeds `0` and `2`: clean learned-frame median is `0.334088`/`0.330325`/`0.310038` cells against baseline `0.225122`/`0.261093`/`0.234896`, with candidate `p95` `0.652388`/`0.496013`/`0.680512` and `p99` `0.749042`/`0.530009`/`0.711346`. Report `docs/exp216-mixture-frame.json`; DIRECTION addendum one hundred and forty-two.

**EXP-215 (2026-12-15): a rotation-augmented frame head closes the rotated localisation gap but fails the clean-population and geometry-variant claims.** The candidate trains the EXP-212 frame head with label-preserving rotation augmentation uniform in `[-8, 8]` degrees (seed `215000 + epoch`) feeding the EXP-214 calibrated-mixture reader, with the card fixed before the run. All eight gates pass in all three seeds; the 3-seed report is at clean `d0363a4` (receipt `runs/exp215-rotation-frame-job.json`, `2,742.33` s, peak `4,140,982,272` B under `5,632` MiB); `void` is `false`, the kill does not fire, and attribution is `rotation-augmented-frame-gap-closed-clean-short`. Candidate clean pooled F1 is `0.915730`/`0.914941`/`0.921413` against baseline `0.956647`/`0.946244`/`0.969402` and the `0.560030` bar over banked `0.540030`, with control pooled `0.010820`/`0.002033`/`0.017047` and candidate minus control `0.904910`/`0.912907`/`0.904366`; truth-frame pooled is baseline `0.958018`/`0.960227`/`0.970327` and candidate `0.964733`/`0.960395`/`0.969247`. The rotation-gap claim is **met**: at `client_rotate_+5` candidate learned pooled is `0.910922`/`0.930153`/`0.957892` against baseline `0.722689`/`0.727723`/`0.731937` (improvement `0.188233`/`0.202429`/`0.225955`), with frame error `0.327427`/`0.223510`/`0.218354` cells against baseline `0.601968`/`0.665269`/`0.609275`; at `client_rotate_-5` candidate is `0.927080`/`0.953554`/`0.933218` against `0.676053`/`0.641478`/`0.704080` (improvement `0.251027`/`0.312076`/`0.229138`), with frame error `0.264952`/`0.228786`/`0.251949` against `0.658984`/`0.672929`/`0.641386`; diagnostic `client_rotate_+8` candidate is `0.919292`/`0.940152`/`0.939615` against baseline `0.553186`/`0.565559`/`0.573238`, frame error `0.403413`/`0.406048`/`0.308284` against `1.067650`/`1.032519`/`1.055537`, and truth-frame pooled `0.965974`/`0.963363`/`0.969818` against baseline `0.963075`/`0.963733`/`0.972057`. The clean-population claim is **refused** in every seed: candidate pooled is more than `0.020` below baseline in all three seeds (within-harm clause fails), seed 0's `fourwide` cell accuracy p50 `0.945000` and seed 1's `0.937500` are below `0.950000`, and seed 1's `fourwide` p95 `0.895509` is below `0.900000`, though every client median beats its banked median and every `p95`/`p99` clause clears elsewhere. The geometry-variant claim is **refused**: `aspect_0.92` candidate is `0.893490`/`0.896897`/`0.917612` against baseline `0.961098`/`0.944240`/`0.970456` and `aspect_1.08` candidate is `0.886330`/`0.915743`/`0.926239` against baseline `0.960000`/`0.938890`/`0.964658`, so the `0.030` no-harm margin fails on `aspect_0.92` in every seed (shortfalls `0.067608`/`0.047343`/`0.052844`) and on `aspect_1.08` in seeds `0` and `2` (shortfalls `0.073670` and `0.038420`; seed 1 shortfall `0.023147` stays within margin), while `client_rotate_+2` candidate `0.950251`/`0.955253`/`0.950974` against baseline `0.942431`/`0.925862`/`0.951971` and `client_rotate_-2` candidate `0.948014`/`0.946966`/`0.942924` against baseline `0.933673`/`0.901299`/`0.953986` hold. The control claim is **met** and the frame-error-kept claim is **met**: clean learned-frame median is `0.256490`/`0.324573`/`0.279792` cells against baseline `0.225122`/`0.261093`/`0.234896`, with candidate `p95` `0.365199`/`0.556155`/`0.380031` and `p99` `0.406595`/`0.584043`/`0.460736`. Report `docs/exp215-rotation-frame.json`; DIRECTION addendum one hundred and forty-one. Attempt 1 (`runs/exp215-rotation-frame-attempt1*`) measured every variant arm in the baseline frame (V-428); its report is retained and not used.

**EXP-214 (2026-12-15): a tail-calibrated mixture-jitter reader clears the p50/p95/p99 client gates and the mild frame-stress sweep, the truth residual is scoring-dominated, and large client rotation stays a localisation gap.** The candidate trains the read head half on EXP-213 jitter and half on wider `+/-0.75` cell/`+/-5%` pitch jitter at `24` epochs, with the EXP-213 frame heads, `logit > 0` inference and control unchanged. All eight gates and all five pre-registered claims are met in all three seeds, `void` is `false`, attribution `calibrated-mixture-reader-holds-ood`. Candidate pooled F1 is `0.956647`/`0.946244`/`0.969402` against the `0.560030` bar over banked `0.540030`, with control pooled `0.002597`/`0.001800`/`0.060244` and candidate minus control `0.954051`/`0.944445`/`0.909159`. Baseline reader pooled is `0.971853`/`0.959602`/`0.978930`; truth-frame pooled is baseline `0.966345`/`0.963068`/`0.959666` and candidate `0.958018`/`0.960227`/`0.970327`. Candidate client p50 is `fourtris` `0.975552`/`0.982137`/`1.000000`, `fourwide` `0.947368`/`0.946657`/`0.931783`, `blueprint` `0.954771`/`0.934293`/`0.986790`; `fourwide` p95 `0.973998`/`0.982498`/`0.961707` and p99 `0.990488`/`0.990311`/`0.967053`, with `fourtris` and `blueprint` p95/p99 `1.000000`. The truth residual decomposes as baseline `gap_total` `0.033655`/`0.036932`/`0.040334` = `gap_threshold` `0.000220`/`0.002433`/`0.000678` + `gap_scoring` `0.033435`/`0.034499`/`0.039656`, FP loss share `0.795180`/`0.687485`/`0.931321`. Mild stress candidate pooled: `offset_x_+0.75` `0.713796`/`0.718382`/`0.712416`, `offset_x_-0.75` `0.718118`/`0.718975`/`0.725767`, `scale_0.95` `0.943074`/`0.937048`/`0.950750`, `rotate_2` `0.956175`/`0.947934`/`0.965740`. Ungated severe stress candidate pooled: `offset_x_+1.0` `0.704875`/`0.713144`/`0.703753`, `offset_x_-1.0` `0.681091`/`0.681594`/`0.694554`, `scale_0.90` `0.808095`/`0.801439`/`0.818778`, `scale_1.10` `0.755120`/`0.755390`/`0.779709`, `rotate_5` `0.811996`/`0.802623`/`0.827277`. Client variants candidate learned pooled: `aspect_0.92` `0.970456`/`0.944240`/`0.961098`, `aspect_1.08` `0.964658`/`0.938890`/`0.960000`, `client_rotate_+2` `0.951971`/`0.925862`/`0.942431`, `client_rotate_-2` `0.953986`/`0.901299`/`0.933673`, and diagnostic `client_rotate_+5` `0.731937`/`0.727723`/`0.722689` with truth-frame `0.962679`/`0.964581`/`0.971375`. `src/` is untouched, `0.455638` stays deployed and `0.540030` banked. Report `docs/exp214-generalization.json`; DIRECTION addendum one hundred and forty.
**EXP-213 (2026-12-15): a frame-jittered read head removes the `fourtris` read-side loss and lifts every held-out client past its banked median.** Training the reader under sub-cell geometric jitter of each rectified crop (`+/-0.5` cell translation, `+/-0.03` pitch scale) with the EXP-212 frame head unchanged lifts pooled F1 at the `0.0` threshold to `0.971853`/`0.959602`/`0.978930` against the `0.560030` bar (`+0.431823`/`+0.419572`/`+0.438900` over banked `0.540030`), with client medians `fourtris` `1.000000`/`1.000000`/`1.000000` (banked `0.708277`/`0.702022`/`0.701795`), `fourwide` `0.958261`/`0.958325`/`0.947368` (banked `0.401248`/`0.404830`/`0.390751`), and `blueprint` `0.983103`/`0.956439`/`1.000000`; every client median change is positive (`fourtris` `+0.291723`/`+0.297978`/`+0.298205`, `fourwide` `+0.557013`/`+0.553495`/`+0.556617`, `blueprint` `+0.295810`/`+0.264318`/`+0.308392`). Truth-frame read is kept at `0.966345`/`0.963068`/`0.959666` pooled (bar `0.950000`), control pooled is `0.000915`/`0.004183`/`0.079372`, and learned-frame median error stays `0.225122`/`0.261093`/`0.234896` cells (`fourwide` `0.219478`/`0.180815`/`0.442744`, frozen `4.008605`). The calibration diagnostic shows the `0.0` threshold within `0.000644`/`0.005140`/`0.001041` of best swept F1 (`0.972497`/`0.964742`/`0.979971`), so inference and the threshold stay unchanged. Report `docs/exp213-frame-jitter.json`; attribution `frame-jitter-reader-adopts`.

**EXP-212 (2026-12-15): a palette-normalised frame head localises `fourwide` and clears the banked per-client target in every seed, and the remaining shortfall is the `fourtris` read at the learned frame.** Standardising the frame input per image per channel (`192 x 216`, mean/std plus `1e-3`, `60` epochs; everything else EXP-211) removes the `fourwide` localisation failure: median frame error is `0.225122`/`0.261093`/`0.234896` cells from frozen `4.008605`, `fourwide` `0.219478`/`0.180815`/`0.442744` cells from frozen `6.599661`, `fourwide` median F1 is `0.891813`/`0.935065`/`0.931818` against the banked `0.401248`/`0.404830`/`0.390751`, and pooled F1 is `0.833269`/`0.667787`/`0.797546` against the `0.560030` bar; control `0.003152`/`0.006506`/`0.050458`; truth-frame diagnostic `0.986493`/`0.989189`/`0.985792` (`fourwide` medians `0.960000`/`0.966275`/`0.953463`). `fourtris` is harmed in seeds `1` and `2` (`0.229391`/`0.641711` against banked `0.708277`/`0.701795`, gaps `-0.472631`/`-0.060084`) and `blueprint` reads `0.857143`/`0.748703`/`0.871381`, so claim `1` is refused overall; claims `2` and `3` are met, the kill does not close the ground, and the decomposition puts the remaining term on the `fourtris` read at the `0.0` threshold under its `0.205794`/`0.258809`/`0.191340` cells learned-frame error (truth-frame read `1.000000` pooled; `frame_component_pooled` `0.153224`/`0.321402`/`0.188246`). `src/` takes nothing: `0.455638` stays deployed and `0.540030` banked. `docs/exp212-frame-norm.json`, addendum one hundred and thirty-eight.

**EXP-211 (2026-12-15): a frame head learned from the prepared image lifts the trained reader over the banked read in every seed, and the harm is `fourwide`'s localisation; the ground stays open.** A frame head over the prepared image at `192 x 216` predicts the board lattice from the synthetic v4 roster's truth lattice (`840` boards a seed, `30` epochs), and the EXP-210 read head is fitted on crops rectified at that learned frame (`16` epochs). The learned-frame reader reads pooled F1 `0.773867`/`0.777451`/`0.712728` against the `0.560030` bar (banked `0.540030`), with client medians `fourtris` `0.957672`/`0.974611`/`0.820856`, `fourwide` `0.207304`/`0.131466`/`0.386558` and `blueprint` `1.000000`/`1.000000`/`0.963225`; `fourwide` AUROC `0.708706`/`0.671762`/`0.761373`. The permuted-frame control reads `0.121868`/`0.068197`/`0.066864`. Median frame error falls from the frozen lattice's `4.008605` cells to `0.249493`/`0.103525`/`0.569321` (`fourwide` `3.679502`/`4.359236`/`2.899232`). At the renderer's truth lattice the same read head reads `0.985325`/`0.990483`/`0.983928` pooled (`fourwide` median `0.952381`/`0.972973`/`0.946657`), `0.290036`-`0.387914` above EXP-210's granted diagnostic. Claim `2` (frame error) and claim `3` (control) are met, claim `1` is refused because `fourwide` is harmed, and the kill does not close the ground: its measured cause is the frame head's transfer to `fourwide`. `src/` takes nothing: `0.455638` stays deployed and `0.540030` banked. `docs/exp211-learned-frame.json`, addendum one hundred and thirty-seven.

**EXP-210 (2026-12-15): a trained whole-board reader fails at the shipped frame, and the granted-frame diagnostic shows the cause; the kill fires.** A `3 -> 16 -> 32 -> 64 -> 64` stride-2 convolutional reader over `160 x 320` crops resampled at the frozen checkpoint's predicted lattice, trained from scratch on `14` v4 training clients x `60` boards a seed (three seeds), reads pooled F1 `0.429892`/`0.420970`/`0.434490` (bar `0.560030`, banked `0.540030`), with client medians `fourtris` `0.532722`/`0.537712`/`0.516402`, `fourwide` `0.160028`/`0.290000`/`0.268468` and `blueprint` `0.523864`/`0.524027`/`0.549323`; the board median (`0.413025`/`0.423660`/`0.453079`) is above the base's `0.398020` and `fourwide` AUROC (`0.704789`/`0.713418`/`0.687199`) is above `0.520`. The row-reversed-label control reads `0.002810`/`0.004376`/`0.003309`, so claim `2` is met; claim `1` and `fourwide`'s banked-median gap (`0.241220`/`0.114830`/`0.122283`) refuse it, the numeric kill clauses hold, and the stay-open clause applies (`fourwide` stays above chance). At the renderer's own lattice the same reader reads `0.695289`/`0.629808`/`0.596014` pooled. `src/` takes nothing: `0.455638` stays deployed and `0.540030` banked. `docs/exp210-trained-reader.json`, addendum one hundred and thirty-six; V-427.

**EXP-209 (2026-12-15): the box-geometry row finds other rectangles, not the panel's rectangle; the kill fires.** A label-free flat-line box detector in EXP-187's determined column band, with the slot at `top + alpha * (bottom - top)` (`alpha` the median over ten fitted layouts' `80` boards), returns a box on `152` of `164` boards and anchors both arms on `72` of the `84` decision boards, with `alpha` `-0.181384`/`1.027745`/`0.065803`; held-out IoU share is `0.066667`/`0.000000`/`0.000000` on the held-out real-match group and `0.000000` on the held-out layout group, median absolute row error `1.174888`/`2.926774`/`1.293155` cells and `1.220553`/`3.682147`/`1.723787` cells on the twelve anchored never-fitted-layout boards, naming `0.116667`/`0.216667`/`0.100000` and `0.000000`/`0.125000`/`0.125000` against `0.50`, a pooled share margin to the runner-up-box control of `0.000000` against `+0.20`, and a pooled median abs dy over the anchored boards of `1.193247`/`2.995333`/`1.436897` cells. Both claims are refused and the kill fires (`36`/`36` median split), closing the box-geometry vertical read on the ten fitted layouts. `src/` takes nothing: `0.455638` stays deployed and `0.540030` banked.

**EXP-208 (2026-12-15): the caption-anchored row finds the slot content, not the caption; the kill fires.** A label-free text-run detector in EXP-187's determined column band, with the slot at `caption_top + k * caption_height` (`k` the median over ten fitted layouts' `80` boards), reads `k` negative (`-0.755473`/`-0.679926`/`-0.679926`), a text run on `60` of `164` boards and an anchor on `20` of the `84` decision boards; held-out IoU share is `0.000000` on both decision groups, median absolute row error `0.104029`/`0.075798`/`0.075798` cells on the six anchored held-out real-match boards and `6.409275`/`6.424763`/`6.424763` on the fourteen anchored never-fitted-layout boards, naming `0.100000`/`0.125000` against `0.50`, a pooled share margin to the next-run control of `0.000000` against `+0.20`, and a pooled median abs dy over the anchored boards of `3.012393`/`2.978586`/`2.978586` cells. Both claims are refused and the kill fires (`10`/`10` median split), closing the caption-anchored vertical read on the ten fitted layouts; the panel-row obstacle stays open for a box-derived anchor. `src/` takes nothing: `0.455638` stays deployed and `0.540030` banked.

**EXP-207 (2026-12-15): a fitted pixel read of the hold panel's row fits its ten layouts and transfers none; the kill fires.** A ridge read of the determined column band (`24 x 160` features around EXP-187's predicted column, fitted on ten fitted layouts' `80` boards) reads `0.000` IoU share on all `84` held-out boards in all three seeds, held-out median abs dy `2.383601`/`2.488879`/`2.497192` cells against EXP-187's `4.668` and a `0.60`-cell tolerance, naming `0.167`-`0.250` against `0.50`, and a pooled share margin to its permuted-target control of `-0.047619`/`-0.023810`/`-0.059524`; both claims are refused and the kill fires (`42`/`42` median split), closing this fitted linear pixel-read family on ten fitted layouts. The panel-row obstacle stays open for a caption or box mechanism without a fitted-layout row label. `src/` takes nothing: `0.455638` stays deployed and `0.540030` banked.

**EXP-206 (2026-12-14): input stability is noise and the kill fires; the abstention ground closes.** The read's mean absolute probability change under a fixed `1.02` gain settles `0.190000` at `0.75` against the margin control's `0.182833` (`1.039198` pooled, `1.041026` balanced) and `0.171917` at `0.50` (`0.792091` pooled, `0.987305` balanced); AUROC `0.480000` against the margin's `0.558056`. Both claims are refused, the kill fires on every clause, and `src/` takes nothing: `tetris-vision read` still settles every cell. V-423 (density arm definition) was repaired.

**EXP-205 (2026-12-14): the pooled target collapses to the margin rule.** The same three label-free features fitted to
the board's pooled per-cell error rate settle `0.180611`/`0.181167`/`0.182833` at `0.75` against the margin control's `0.182833` (pooled ratios
`0.987846`/`0.990884`/`1.000000`, balanced `0.999279`/`1.001746`/`1.000000`), clear the pooled `0.80x` bar at `0.50` (`0.696487`/`0.696487`/`0.681129`) and fail the balanced
one (`1.003637`/`1.003637`/`0.950765`); `fourwide` improves by `0.022625`-`0.042625`. Both claims are refused, the AUROC `0.521389`/`0.521944`/`0.556111` keeps the kill
unfired, and `src/` takes nothing: the deployed read settles every cell.

**EXP-204 (2026-12-14): a fitted risk score ranks the balanced currency and loses the pooled one.** Three features of
the read's own output - softmax density, mean `|logit|` margin, three-view disagreement - were fitted on the fit boards'
correctness to the balanced-error median and ranked the held-out boards against the margin rule. The score ranks the
median split at AUROC `0.863611`/`0.853889`/`0.863889` and lifts the balanced error to `0.959430`-`0.969269` of the control, but the pooled ratio is
`1.041629`-`1.178669` against a `0.80` bar and `fourwide` is harmed by `0.025701`-`0.037161`. Both claims are refused; the kill does not fire;
`src/` takes nothing and the deployed read settles every cell.

**EXP-203 (2026-12-14): board density buys the pooled currency and loses the balanced one.** The read's own predicted
occupancy share, inverted, ranks the settled boards at `0.732194` of the population's pooled error at coverage `0.50` and
`1.073939` of its balanced error, because a sparse board is mostly empty cells. At `0.75` it loses to the margin rule the
record already refused (`0.195111` against `0.182833`, ratio `1.067153`), and its AUROC for the median split is `0.325833` against the margin's
`0.558056`. Both claims are refused, the kill fires on every clause, and the density-confidence ground closes. No label-free
confidence remains; the abstention ground keeps one object, a per-board risk fitted on the fit boards. `src/` takes
nothing.

**EXP-202 (2026-12-14): three-view agreement ranks the read's errors backwards.** The abstention ground's second
object was measured: a board's confidence is the share of its visible cells on which three label-free views agree (the
shipped read, EXP-193's featurisation, a `0.9` resample). Agreement is high on dense boards, where errors concentrate,
so at coverage `0.75` the settled risk is `0.221056` against the control's `0.231222`/`0.224222`/`0.219611` (bar `0.80x`) and at `0.50` it is
`0.226167` against the population's `0.217042`. Both claims are refused and the ground is closed; the card's AUROC half of its kill
is inexpressible because no board is clean at `0.455638` (V-419). The abstention ground keeps one object: a per-board
risk fitted on the fit boards, which must clear `0.80x` where the read's own margin scored `0.881x`. `src/` takes
nothing.

**EXP-201 (2026-12-14): three routed experts carry information and the capacity ground closes.** The read clusters its
own `540` fit boards into three groups with no client label, fits one expert per group, and routes each held-out board by
its own descriptor: `0.509645`/`0.539523`/`0.514599` against `0.489135`/`0.441354`/`0.488980` for the identical experts under a random route. The route
carries real information (`+0.020510`-`+0.098169`) and the read still loses the banked `0.540030`/`0.534399`/`0.532207`;
`fourwide`'s granted AUROC `0.373372`/`0.476789`/`0.371585` is below `0.520` in all three seeds, so the card's kill fires and the read's
capacity ground closes with five independent mechanisms. The next ground is coverage and abstention, not accuracy on this
read family. `src/` takes nothing.

**EXP-200 (2026-12-14): a pooled calibration is one boundary, and the shift is relative.** Capacity fitted first and frozen, then one four-parameter pooled calibration second: `0.492021`/`0.492853`/`0.494026`, a lift of `0.000298`/`0.002554`/`0.000191` over the frozen capacity read and `0.048010`/`0.041546`/`0.038181` below the banked `0.540030`/`0.534399`/`0.532207`. The identically calibrated permuted control reads `0.531950`/`0.536621`/`0.519921`. Band `2`'s call rate still moves `0.025473` in seed 0 against the `0.020` gate, and the map's third interval slope is `-0.272437`, so it is not monotone. `fourwide` pays `-0.071061`-`-0.055056`; its AUROC `0.499110`/`0.522466`/`0.470256` is above `0.520` in seed 1, so the kill does not fire. `src/` takes nothing.

**EXP-199 (2026-12-14): one intercept is not one calibration.** Slopes conditioned on the read's own predicted neighbourhood structure, over a single intercept, read `0.491723`/`0.490300`/`0.493835` against the banked `0.540030`/`0.534399`/`0.532207`; the same-size permuted control reads `0.532957`/`0.535732`/`0.520343`. The card declared that no band's call rate would move more than `0.10`; band `0` moves from `0.017949` to `0.228991`, so the account is falsified. `fourwide` pays `-0.067362`-`-0.064393`; its AUROC is `0.502332`/`0.532742`/`0.473886`, above `0.520` in seed 1, so the kill does not fire. `src/` takes nothing.

**EXP-198 (2026-12-14): conditional capacity loses to its own permutation.** Four maps, one for each declared band of the read's own predicted neighbourhood structure, read `0.501685`/`0.493460`/`0.500684` against the banked `0.540030`/`0.534399`/`0.532207`; a permuted partition of the same four maps on the same rows reads `0.537128`/`0.531346`/`0.536816`. The band maps lift the two sparse bands and band `2` in every seed while band `3` falls `0.008495` in seed `1`, so the loss is calibration, not capacity, and `fourwide` pays `0.044909`-`0.054426`. `fourwide`'s AUROC holds `0.527892`/`0.551991`/`0.492737`, so the kill does not fire. `src/` takes nothing.

**EXP-197 (2026-12-14): a declared quadratic read buys one client and charges two.** Appending the `120` pairwise products of the `16` highest-variance features to the linear read reads `0.529275`/`0.540923`/`0.542948` against the banked `0.540030`/`0.534399`/`0.532207`, at most `+0.010741` and `0.017082` short of the `0.560030` bar, while `fourtris` loses `0.024693`-`0.031194` and `blueprint` `0.020626`-`0.028487` of their medians. The size-matched scrambled-pair control is not reliably behind it, so the gain is not the structure; `fourwide`'s AUROC holds `0.5304`-`0.5441`, so the kill does not fire. `src/` takes nothing.

**EXP-196 (2026-12-14): the fit's board population is not the lever either, and the kill fires.** Selecting `180` boards a training client from `360` candidates so each hole-count tercile contributes `60` reads `0.526283`/`0.525620`/`0.526734` against the banked `0.540030`/`0.534399`/`0.532207`, below the banked read in every seed and `0.034410` short of the `0.560030` bar in the worst, while the scrambled-tercile control sits level (`-0.009166`/`-0.010408`/`+0.001718`) and `fourwide`'s granted-frame AUROC falls to `0.4063`-`0.4613`. Both claims are refused and the kill fires; `src/` takes nothing.

**EXP-195 (2026-12-14): depth reweighting of the same fit cells is not a lever.** The identical `540` boards' cells, weighted so the surface band, the mid band, the deep band and empty columns each hold `1/4` of the fit, read `0.536099`/`0.535341`/`0.543115` against the banked `0.540030`/`0.534399`/`0.532207`, `0.024689` short of the `0.560030` bar in the worst seed, while the transposed-bucket control sits within `0.007294` of the candidate and above it in seed `0`. Seed `0` also costs `fourtris` `0.025551` of its median. Both claims are refused; `fourwide`'s granted-frame AUROC still holds at `0.5657`-`0.5921`, so the ground is not closed and the next card must change which boards the fit is drawn from. `src/` takes nothing.

**EXP-194 (2026-12-14): appearance diversity in the fit population lifts the pooled read and destroys the direction.** A photometric-jittered copy of every fit board, fit images only, reads `0.547846`/`0.537023`/`0.537753` against the banked `0.540030`/`0.534399`/`0.532207` (`+0.0026` to `+0.0078`, below the `0.020` floor) with the board median `0.613856`-`0.618037` and no client harmed beyond the trade, while `fourwide`'s granted-frame AUROC falls `0.5797` -> `0.4229`-`0.4740`. The mis-scoped control collapses to `0.186`-`0.208`, so the rows are not dead: they teach the map to ignore the appearance that carries that client's direction. `src/` takes nothing and the corpus-appearance ground is closed.

**EXP-193 (2026-12-14): the contrast that protects a client loses the direction, and the receptive-field axis closes.** The
mirror of EXP-192 - a low-frequency pass plus a gain-limited high-pass, so a flat region keeps its own level, then the same
quarter-scale context - restores `blueprint` (`+0.013`-`+0.031` of its median) and drops `fourwide` from `0.401`-class to
`0.311`-`0.364` with its AUROC `0.5797` -> `0.458`-`0.489`, below chance, while the row-reversed control reads higher than
the candidate in every seed. With EXP-191 and EXP-192 this closes the architecture/receptive-field line: the term that
carries the direction is the term that destroys a client's contrast. `src/` takes nothing, and the per-client trade is the
owner's to set.

**EXP-192 (2026-12-14): the pixels a cell receives carry the cross-client direction, and the trade refuses them.** One
transform on the input image - a quarter-scale copy blended at `0.5`, then a local contrast normalisation - with no
parameter added and nothing trained moves the read from the banked `0.540030` to
`0.606689`/`0.602261`/`0.595558` and the unsolved client's AUROC from `0.5797` to `0.90` in all three seeds, while the
row-reversed control gains `0.0207`-`0.0225` less. `src/` takes nothing: `blueprint` loses `0.0206`-`0.0355` of its
median, past the `0.020` trade, so the first mechanism that works is refused on its price.

**EXP-191 (2026-12-14): a wider field of view buys a better fit inside a client and no transfer across clients.**
Each cell's feature vector gained the means of its one-cell and two-cell neighbours, mapped back to `64` dimensions by
a learned block, against a column-major control at the same pixels and cost. The read is
`0.491655`/`0.494227`/`0.513775` pooled against `0.455638` shipped and `0.540030` banked, the board median rises
`0.398020` -> `0.571429`-`0.617216`, and the candidate loses to its wrong-layout control in two of three seeds. The
correct neighbourhood and the column-major one fit the training rows within `0.004` BCE, so the neighbours are
redundant and the client difference is not local geometry. No adoption: `src/` untouched, `0.455638` deployed,
`0.540030` banked ([docs/exp191-cell-context.json](docs/exp191-cell-context.json)).

**EXP-190 (2026-12-14): the trunk's features are already client-invariant, and its objective carries no
direction.** Fine-tuning the trunk with a paired-render consistency term - the same board in two clients' styles must
expose the same per-cell numbers, against a wrong-pairing control at the same cost - reads
`0.473278`/`0.491511`/`0.462503` pooled against `0.455638` shipped and `0.540030` banked, loses to its control by
`0.024`-`0.027`, and collapses the one unsolved client `0.401248` -> `0.014337` while the board median rises to
`0.836932`. The features already agree across clients at cosine `0.9959`, so the term had nothing to move. No
adoption: `src/` untouched, `0.455638` deployed, `0.540030` banked
([docs/exp190-trunk-objective.json](docs/exp190-trunk-objective.json)).

**EXP-189 (2026-12-14): the client's own manifold carries real information and not the direction, so the label-free line
is closed.** Fitting the read's map in a self-tuned nearest-neighbour graph of each held-out client's own unlabelled cells
beats its wrong-structure control by `+0.048`-`+0.050` and still reads `0.285642`/`0.273936`/`0.283881` pooled against
`0.455638` shipped and `0.540030` banked; composed with the banked map it reads `0.371222`/`0.369644`/`0.360716`, so it
displaces the answer instead of completing it. The inverted client's granted-frame AUROC moves `0.186`-class ->
`0.329`-class and never crosses chance, against a `0.955133` bound, so the direction belongs to the frozen trunk. No
adoption: `src/` untouched, `0.455638` deployed, `0.540030` banked
([docs/exp189-graph-map.json](docs/exp189-graph-map.json)).

**EXP-188 (2026-12-14): the cross-client inversion is not a feature-moment shift.** A label-free second-order alignment
of a held-out client's own unlabelled cell features raises the deployed read from `0.455638` to
`0.512253`/`0.516568`/`0.515912` pooled at the shipped frame, with a `0.073`-`0.082` separation from a wrong-statistics
control arm and no client harmed; it takes the inverted client's granted-frame AUROC only from `0.186`-class to
`0.305`-class, so the mechanism claim is refused and the direction is not a first- or second-order shift of the feature
distribution ([docs/exp188-feature-alignment.json](docs/exp188-feature-alignment.json)). A first-order shift cannot move
an AUROC, and it does not: it reads the price of calibration instead (`+0.16` pooled at a granted placement). `src/` is
untouched, `0.455638` stays deployed and `0.540030` banked.

The measured wall is the **read-out**, and it has moved. The committed thirty statistics - the same
`3x3` interior means the record has measured since M48 - read **`356`-`380` of `446` held-out boards
exactly** (`79.8%`-`85.2%`, mean `371`) at `0.1984%`-`0.2724%` per-cell error across three declared seeds,
and **`14` of `15`** of the standing deciding boards at `0.1333%` - the same count on the same four cells
at every seed - once the read-out is a `1024`-unit network instead of a logistic regression
([docs/EXP088_CAPACITY.md](docs/EXP088_CAPACITY.md), [docs/EXP089_SEEDS.md](docs/EXP089_SEEDS.md)). The
`24`-board seed spread sits in the two weak clients, so the read is quoted at its floor, not its best
draw. The identical statistic under the committed
logistic reads `34` of `446` at `2.4865%`; under the richer per-cell statistic EXP-083 proposed it reads
`301` of `446` at `0.3845%` ([docs/EXP083_PIXEL_CHANNEL.md](docs/EXP083_PIXEL_CHANNEL.md),
[docs/EXP086_ATTRIBUTION.md](docs/EXP086_ATTRIBUTION.md)). **`0.54%` was a read-out artefact, not an
information ceiling**: these pixels were always enough to read most boards exactly, and what they were
not enough for was the linear read the record used to measure them.

Geometry is now the binding term and it is priced: `95%` of the boards a read can reach become exact only
within **`0.064` cells** of the true lattice, while the deterministic stage's median displacement is
`0.160` and its mean `1.954` ([docs/EXP085_FRAME_REQUIREMENT.md](docs/EXP085_FRAME_REQUIREMENT.md)). The
lattice term itself was measured long ago and is unchanged: a three-cell misregistration costs `0.242128`
F1, taking the oracle-lattice read from `0.898894` to `0.656766`, and the exactness arithmetic that turns
a per-cell rate into a board rate is in [docs/EXACTNESS_ARITHMETIC.md](docs/EXACTNESS_ARITHMETIC.md).

The frame's error is decomposed rather than summarised (EXP-090, `coupled`, control exact to `1e-6`): a
perfect origin with the stage's basis recovers `98` of `446` exact boards (`0.2397` of the `267`-board gap
to `301`) and a perfect basis with the stage's origin `88` (`0.2022`), so the frame is a joint per-board
estimation problem, not a translation to trim. Because a pitch ratio `r` displaces a board by `10r` cells
on average, `0.064` cells is a `~0.64%` **pitch** requirement; the stage's near population sits at `0.65%`
at the median, and the `195` boards beyond `0.25` cells are a second regime - `50.8%` of them on a grid
`5%`-`99%` wrong, `145` of the `195` readable at the truth lattice
([docs/EXP090_FRAME_DECOMPOSITION.md](docs/EXP090_FRAME_DECOMPOSITION.md)).

That joint estimate was then built as one feed-forward affine regression and refused (EXP-095,
`joint-refused`, control exact): `0` of `446` exact boards at `16.458035` cells against the stage's `34`
and `1.954009`, worse than its own prior on `386` boards, after its answer bound was widened to hold
`94%` of its fit targets - so the refusal is not EXP-092's clip
([docs/EXP095_FRAME_REGRESSION.md](docs/EXP095_FRAME_REGRESSION.md)). Its predicted basis drifted to a
median `10.9188` in one `10 (X - I)` coordinate rather than deciding a grid, which leaves a discrete grid
decision, not another pooled map, as the frame's open form.

That discrete form was then measured and refused (EXP-096, `grid-refused`, control exact): a `64`-class
selector over a declared lattice alphabet read `34` of `446` at
`2.538938` cells with exactly the stage's exact set, while the
alphabets were not the limit - under a truth-chosen class they read
`34`, `67`, `49`, `195` of `446`, up to
`195` at the full `1536`-class population alphabet
([docs/EXP096_GRID_FRAME.md](docs/EXP096_GRID_FRAME.md)). Two ways of ranking those candidates were then
measured and both refused: the reader's margin, at eight candidates (EXP-097, `55`), the `64` medoids
(EXP-098, `55`) and all `1536` rows (EXP-099, `3` - below the stage, because an off-board lattice predicts
an empty grid confidently), and the content of the predicted row against a training-split prior (EXP-100,
`0` - `34` boards below the stage, because a thresholded prediction is binary and the mean-absolute
optimum against a prior is its bare binarisation, fill `0.069821` against the boards'
`0.207960`). Reach was never the limit - the alphabet carries `283` exact-candidate boards
with the nearest row at `195` ([docs/EXP099_ROWSET_MARGIN.md](docs/EXP099_ROWSET_MARGIN.md),
[docs/EXP100_PRIOR_CONTENT.md](docs/EXP100_PRIOR_CONTENT.md)). That closed output-ranked selection. EXP-101 then judged each candidate's predicted row against evidence it
does not contain - the board's own pixels at that candidate's own cells - and read `2` of `446`
at `8.840716` cells (`-32` against the stage), with the statistic visibly reading the image
(chosen agreement `10.153415` against the stage's `6.202085`) yet still unable to pick the
tail out of `1536` near-duplicate rows ([docs/EXP101_CELL_AGREEMENT.md](docs/EXP101_CELL_AGREEMENT.md)).
Reach is not the limit at any step, so ranking the alphabet is closed. Two read-side levers were then
measured on the same census: EXP-102/EXP-102b decoded the granted-lattice margins under the support invariant
(`read-partial`, `315` of `444` against the thresholded `300`), and EXP-103/EXP-103b fitted the same reader on
eight times the training population - `1,535` procedural training-split boards instead of
`192` ([docs/EXP103_ENLARGED_FIT.md](docs/EXP103_ENLARGED_FIT.md)). It measured `398` of `444` at `0.000968` against the committed decode's
`0.003502` (`+83`), but that pass itself is
**`read103b-unadmitted`** ([docs/EXP103_ADJUDICATION.md](docs/EXP103_ADJUDICATION.md)): the mandate required
the stage control `34/446`, the arm read `42`, and the replacement control was chosen after the
number was known. The finding that stands is arithmetic - the stage arm is the scored read, so it is
read-dependent. `2026-11-29` settled the control (a frozen-read refit needs no approval) and the size (a card
parameter under the decision rights, [docs/RULING_REQUEST_STAGE_CONTROL.md](docs/RULING_REQUEST_STAGE_CONTROL.md),
and **EXP-111** then ran the enlargement at `1,024` groups against a frozen-read control that reproduced
`34/446` stage and `301/446` granted: `404` of `444` at `0.000833333`, clustered interval
`[0.000564330, 0.001131243]` over `200` states, which **covers** the `0.000870657` requirement instead of
lying below it - so the enlargement is **not admitted** (`exp111-indeterminate`,
[docs/EXP111_ADMISSION.md](docs/EXP111_ADMISSION.md)). **EXP-112** then measured the term EXP-111 named as binding. Scored from the same on-disk model with no refit, over the whole held-out pool (`1,728` states, `5,184` rows), the point is `0.000953568`, the clustered interval `[0.000849379, 0.001061330]` covers the requirement again, the half-width falls to `0.000106` (`0.3745x` EXP-111's), and the read is **`exp112-unresolved`**: separating the `0.000083` gap would need `2,824` states and only `1,728` exist ([docs/EXP112_VARIANCE.md](docs/EXP112_VARIANCE.md)). **EXP-113** then settled the one claim that had been reasoned rather than run: the exact decoder's frontier is bounded (`34,507` profiles, terminated on `12/12` real boards), the `1,348` excluded rows carry **no** labelled cell (`34,507` co-optimal boards, `0/0` cells to score) and are undecodable with that reason, all `5,184` rows are classified with zero unexplained, and the interval re-runs unchanged at `[0.000849379, 0.001061330]`; the decoder is now recorded as validated on full-mask boards, and on partial masks defined over the labelled cells ([docs/EXP113_BOUNDARY.md](docs/EXP113_BOUNDARY.md)). **EXP-115** then measured what decision the corpus can support: the declared non-training block is `2,304` states (development `1,728` + audit `576`), the whole of it gives `[0.000865123, 0.001046037]` at the same bootstrap and seed (still covering the requirement, by `5.5e-6`), and the shortfall is `395`-`520` states (`n* = 2,699` measured, `2,824` by `1/sqrt(n)`) - **`exp115-corpus-cannot-decide`**, so the states route now carries a measured corpus bound rather than an arithmetic one ([docs/EXP115_CEILING.md](docs/EXP115_CEILING.md)). **EXP-116** then closed the states route by arithmetic rather than by purchase: because the rule reads the interval's **upper** bound, admission at any `n` needs `point <= 0.000870657 - half_width(n)`, which is `0.000764682` at `1,728` and `0.000816370` at `6,737` - a read `19.8%` better at development's `1,728` states and `18.2%` at the declared `2,304` (`8.7%` at any corpus) - so `admits_at` is empty at every size, the added states would have to read `0.000622`-`0.000842` to bring the combined point to the bar, and the measured interval at `n* = 2,699` still covers by `1.5e-6`, making `n*` a lower bound on the deciding size rather than that size - **`exp116-corpus-cannot-admit`** ([docs/EXP116_ADMISSION_REACH.md](docs/EXP116_ADMISSION_REACH.md)). **EXP-117** then gave that gap its units and its address: on `762,400` scored cells (`3,812` boards x `200`) the requirement admits `663` wrong cells, so the `727` the read gets wrong leave a gap of **`64` cells** (`8.8%` of its errors), and a census of those cells finds them local rather than diffuse - the five floor rows (`0`-`4`) hold `446` (`61.3%`), the five middle columns (`3`-`7`) hold `593` (`81.6%`), column `4` alone `196` (`27.0%`), `405` of `3,812` boards carry the residual at `1.795` cells each, and `97.66%` of the errors sit in the lowest `|margin|` quartile - **`exp117-residual-local`** ([docs/EXP117_CELL_RESIDUAL.md](docs/EXP117_CELL_RESIDUAL.md)). **EXP-118** then conditioned the same errors on their truth class and found the `64`-cell address is not the floor's density but the read's: under the population's two measured class rates the floor keeps an excess of `184.42` cells (`2.882x` the gap) and column `4` alone `126.22` (`1.972x`), with the floor's class rates equal (`0.002340` on both), no row reaching the gap (`52.02` at the largest) and `184` of column `4`'s `196` errors on **empty** cells - **`exp118-residual-read`** ([docs/EXP118_TRUTH_CONDITIONED.md](docs/EXP118_TRUTH_CONDITIONED.md)). **EXP-119** then asked whether that address is one client's own and, dividing each client's calibration out, found the phantom preference in **both** carrying clients (`4.3555` `[4.0267, 4.6963]` and `3.6994` `[2.4835, 4.7994]`, both above `1`, on identical column support `3`-`6`) while their ratio `1.1774` `[0.9016, 1.7659]` spans the declared `[0.6667, 1.5000]` band - **`exp119-cannot-separate`**, with `mobile_dark_v4`'s column-`4` phantom count needing `27` instead of `15` under a labelled `1/sqrt(n)` model ([docs/EXP119_PHANTOM_SHARED.md](docs/EXP119_PHANTOM_SHARED.md)). The read moves when its inputs or its output rule change, not when
a candidate is chosen.

Every read here is scored at the granted lattice, and that frame is label-derived. The learned reader's
own ceiling (`2.300%` union per-cell, `26.417x` the support requirement,
[docs/EXP075_WALL_RECEIPT.md](docs/EXP075_WALL_RECEIPT.md)) is unchanged for the weights it binds, and
the certified `0` of `2,986` read is a granted-frame instrument, never a product number. The product
frame was decided on 2026-11-29: the deterministic stage may ship as a product inference component at its
measured cross-domain `1.695097` cells
([docs/FRAME_ADMISSIBILITY.md](docs/FRAME_ADMISSIBILITY.md),
[docs/OWNER_ACTION_SHEET.md](docs/OWNER_ACTION_SHEET.md)), while its number is still a measured null - the
read at that frame is `0.756720` at `11.7667%` and its abstention instrument is `coverage-null`. **EXP-125** states the read wall in the gate's currency: admission at the declared `2,304`-state corpus needs a point at most `0.000780200` (`0.8961x` the requirement), the best measured granted-lattice read `0.000833333` (`404` of `444`) is `1.0681x` it and the census read is `1.2222x`, no corpus size to `6,737` admits, and the frame requirement is `0.064041` cells against the stage's `0.159682` median ([docs/EXP125_READ_WALL.md](docs/EXP125_READ_WALL.md)); the only measured target that would admit is the column-`4` residual repair (`0.000696485`), which is a per-client fit and refused as a claim (addendum eighty-one). [docs/PLAN.md](docs/PLAN.md) states the current step.

**2026-12-05, the frame as an input.** The read now takes a granted lattice
([docs/CONTINUATION_STATE.md](docs/CONTINUATION_STATE.md)): at EXP-132's six declared
real-match clients the same frozen read reads `0.371085` per-cell F1 at its own frame, `0.506048` at
EXP-131B's four-number correction fitted on the owner's captures, and `0.520356` at the renderer's
exact frame over `240` boards (`0.388668` / `0.488673` / `0.438463` on the `120` held-out-client
boards), with `0` exact boards in every arm and the opposite correction at `0.356968`. The exact
frame is *not* the best frame for this read - it collapses `realmatch_fourwide` to `0.066866` while
the correction keeps it at `0.374777` - and the read's own margin cannot supervise refusal (AUROC of
`|logit|` for its error `0.142212`, inverted), which refuses the abstention half of the same card
([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-134; report
`docs/exp134-lattice-input.json`).

**2026-12-05, the head at that frame, against its ceiling.** The frozen occupancy head reads
`0.455638` pooled F1 on the `120` held-out boards at its own frame, `0.542272` at EXP-131B's
correction (`+0.086634`, a `help` verdict at the `0.020` floor) and `0.522488` at the exact frame,
reproducing EXP-132's per-board figure at `0.0`. Against its recorded ceiling `0.862637` its
label-chosen bound at the corrected frame is `0.555290`, `0.307347` short, and no crossing of any
arm reaches the `5%` per-cell error that ceiling assumes. The head's per-cell error moves only
`21.7042%` -> `21.2500%` while zero-F1 boards fall `13` -> `8`, so framing changes which boards fail
rather than how often; the exact frame's best median board F1 (`0.577352`) beside a mean dragged by
`realmatch_fourwide` (`0.066923` against `0.318111`) is the open mechanism
([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-135; report
`docs/exp135-head-at-frame.json`).

**2026-12-05, the frame contradiction, resolved and refused.** EXP-136 measured what each frame puts
under a cell on the same `120` held-out boards. The exact frame is the best arm on `65` of them
(`79` by label-chosen bound) with the best median `0.577352`, and its mean `0.438463` is dragged by
the `40` `realmatch_fourwide` boards, whose median is `0.061072`: at that true pitch a fourwide
cell's interior holds `0.64` grey levels of spread when occupied against `1.03` when empty, because
it draws flat pieces with no grid over a `0.94`-shade well, where `realmatch_fourtris` and
`realmatch_blueprint` hold `12.50x` and `9.22x` the structure. The head's ranking follows the pixels
(`0.598` logit AUROC on fourwide at the exact frame against `0.936`/`0.941`), so a geometrically
exact frame is the best frame for this read on two clients and the worst on the third and no
cross-frame monotonicity is claimed ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-136;
report `docs/exp136-fourwide-mechanism.json`).

**2026-12-05, the refusal signal, refused.** EXP-137 ran the interior-structure signal EXP-136 named
against a bar committed with the instrument. On the shipped frame it scores pooled AUROC `0.5412` for
the read's per-cell error (bar `0.520`), median per board `0.4760` (bar `0.520`, below chance) and
trails the shipped margin by `0.2755` (bar `+0.020`), so it is refused as an uncertainty head; its
heading also flips between frames, tracking boundary straddle rather than uncertainty. The record's
"the margin anti-ranks its own errors (`0.142212`)" is that statistic's complement: median per-board
AUROC of `-|logit|` for error is `0.8578` at the exact frame and `0.8371` at the shipped frame, so the
read does rank its errors and the open object is the refusal *rule*, not the signal
([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-137; report
`docs/exp137-refusal-head.json`).

**2026-12-06, the refusal rule, refused, and the constraint is the thing.** EXP-138 asked what a
refused cell does to a board's answer, against five bars committed with the instrument before the run.
Deciding the refused decile from each column's surface and scoring the whole board gains `+0.020101`
pooled F1 (bar `0.020`, by `0.000101`) but only `+0.010173` at the board median, `+0.006872` at the
exact frame, and it trails the same constraint applied to every cell by `0.028650`, so it is refused
on three of five. The refused cells do carry information (`1,308` -> `1,536` of `2,400` right), but
the information is the board's surface: the monotone column fit on every cell reads `0.504390` against
`0.455638` with no refusal at all, and it is a deterministic teacher rather than a shipped path
([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-138; report
`docs/exp138-refusal-rule.json`).

**2026-12-06, the learned read-out, refused.** EXP-139 asked whether EXP-138's `0.504390` is
information a shippable read-out could extract, by refitting the checkpoint's own `Linear(64, 1)`
occupancy head on the three training clients against the projection's decisions - surface family at fit
time only, plain `logit > 0` at inference. All four gates reproduced at `1e-12`; the refit then read
`0.403824` pooled against the teacher's `0.504390` and the shipped head's `0.455638`, with median board
`-0.097569`, every client negative and the exact frame `-0.059130`, so it is refused on five of five.
The control says why: the plain truth-target refit reaches `0.716810` on its `180` fit boards and
`0.295807` on the held-out clients, so the loss is cross-client transfer, not the surface targets - and
the projection stays a teacher rather than a route ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md),
EXP-139; report `docs/exp139-surface-distillation.json`).

**2026-12-06, the ladder: imitation capped, transfer moving, both claims refused.** EXP-140 ran
EXP-139's refit over `180`/`540`/`1,260` fit boards and changed nothing else. Imitation of the teacher
stayed at `0.685569`/`0.684346`/`0.685966` (`+0.000397`, not monotone) while held-out pooled F1 moved
`0.403824`/`0.470887`/`0.468747`, so a per-cell linear head cannot carry a whole-column constraint at
any budget and extra boards buy only transfer efficiency, saturating by `540`. Both claims are refused -
including the one predicting transfer would not move, since the larger refits clear the shipped
`0.455638` - and neither yields a claimable gain: `+0.015249`/`+0.013109` over the shipped head, still
`0.035643` below the projection ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-140; report
`docs/exp140-fit-ladder.json`).

**2026-12-06, EXP-141 and the correction: the `0.685` cap was a harness defect, column context is
refused, and the truth-target refit is a claimable gain.** The card's admission gate refused its own first
execution; the cause was two shared defects - a feature capture that sliced a `20 x 10` board on a
`13`-wide stride and a refit installed without un-standardising its weights - now fixed and pinned, with
EXP-139 and EXP-140 re-run on their unchanged bars. Corrected, imitation of the teacher is `0.939651` at
`540` boards, not `0.684346`; the cell-only truth-target refit reads `0.540030`, `+0.084392` over the
shipped `0.455638`; and the structural-target refit is still refused at `0.481143`. Giving the same head
its column's mean as a learned per-column offset lifts imitation only `+0.014107` and costs `0.046856` of
held-out F1 (`0.439268` pooled), so both claims are refused and the offset is worse than the read-out it
was added to ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-141; report
**2026-12-06, EXP-142: the truth-target refit passes the shipped-head bar and fails the projection's on
one client.** With the corrected instrument and six gates held (shipped `0.455638`/`0.522488`, projection
`0.504390`/`0.556205` at `1e-12`, both refits at `0.540030`/`0.486124` at `1e-6`), the claim-bearing truth
refit reads `0.540030` pooled against a `0.475638` bar, board median `0.616516` against `0.418020`, and
every client's median clears the shipped median by more than `0.020` - so claim 1 is met and this is the
record's first deployable gain over the shipped read. Claim 2 is refused: `fourwide`'s median `0.401248`
is `0.003571` below the projection's `0.404819` where `0.020` was required. At the exact frame the truth
refit reads `0.470291` against the shipped `0.522488` while the structural refit reads `0.534769`, so the
gain is frame-specific and the two arms trade places ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md),
EXP-142; report `docs/exp142-truth-refit.json`).

**2026-12-06, EXP-143: three paired draws bank the truth refit at the shipped frame and confirm its
exact-frame loss.** With the worst seed deciding and every gate reproduced per seed (shipped `0.455638`,
`0.522488`, projection `0.504390`/`0.556205` at `1e-12`, seed `0` at EXP-142's `0.540030`/`0.486124`), the
refit clears the shipped head on pooled F1, the board median and every client's median in all three draws -
`0.540030`/`0.534399`/`0.532207` against a `0.475638` bar, spread `0.007824` against an effect of
`+0.076569`..`+0.084392`. At the exact frame it reads `0.470291`/`0.455766`/`0.455776` against `0.542488`
and loses to the shipped head, and the projection margin is refused in every draw on `fourwide`
(`0.401248`/`0.404830`/`0.390751` against `0.424819`). The frame split is measured, not a limitation note
([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-143; report `docs/exp143-seed-block.json`).

**2026-12-06, EXP-144: the frame split is a two-part mechanism, and the install convention is excluded.**
Four arms, three paired draws, both frames, every gate reproduced per seed. A raw-coefficient fit with no
standardisation anywhere reads exactly the incumbent's numbers (`0.540030`/`0.534399`/`0.532207` shipped,
`0.470291`/`0.455724`/`0.455776` exact), closing the standardised-fit/V-365 candidate. Fitting across both
pixel placements recovers the pooled exact frame (`0.536250`/`0.546696`/`0.538257` against `0.470`-class;
board median `0.8353`/`0.8473`/`0.8235`) and reads `fourwide` at `0.0` there in all three seeds, paying
`0.023912`/`0.022942`/`0.015902` of shipped-frame gain - so no head holds both frames and the exact frame
stays a diagnostic ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-144; report
`docs/exp144-frame-calibration.json`).

**2026-12-06, EXP-145: `fourwide`'s exact-frame zero is a fit limit, and its direction is inverted.** The
frozen trunk's `64` dimensions carry the signal: head logit AUROC `0.5797` at the granted placement against a
`0.520` bar (per-board `0.598`, reproducing EXP-136) and `1.124` SD class separation, and a linear map fitted
on the client's own exact-placement rows reads `0.955133` pooled / `0.964071` board median against `0.9402`/
`0.9711` for the two clients the cross-client map reads at `0.90`/`0.87`. That map's logit is *anti-ranked*
for `fourwide` there (`0.186050`/`0.175564`/`0.173580`), so the zero is a cross-client transfer failure - and no deployable repair
exists: the margin-restricted fit recovers `0.183234`/`0.276779`/`0.212177` of the client's exact-frame F1 for
`0.120830`/`0.067434`/`0.099194` of shipped-frame F1
([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-145; report `docs/exp145-fourwide-limit.json`).

**2026-12-09, the open read terms: both are transfer, and both are already bounded.** The record left the read two
terms - the exact frame's gap and `fourwide`'s projection margin - and both resolve to one client's orientation at
one placement. That client reads `0.401248` against the projection's `0.404819` and the `0.424819` bar, `0.003571`
short, while a map fitted on its own rows reads `0.642857` at the board median and `0.651107` pooled at the shipping
frame: `0.218038` above the bar, so the shortfall is the cross-client fit. The exact frame's arm reads
`0.536250`/`0.546696`/`0.538257` against a `0.542488` bar - two draws short by `0.006238` and `0.004231`, inside its
own `0.010447` range, with that client at `0.0` in every draw. No card on either is admitted: the mechanisms that
move transfer are spent, and `0.540030` stays the deployable read ([docs/DIRECTION.md](docs/DIRECTION.md) addendum
eighty; reports `docs/exp145-fourwide-limit.json`, `docs/exp143-seed-block.json`, `docs/exp144-frame-calibration.json`).

**2026-12-09, EXP-153: the labels-free line closes on one signal.** EXP-138's contiguous-column constraint
applied to EXP-147's selector map reads `0.545244`/`0.544633`/`0.550816` pooled at the shipping frame against
the selector's own `0.526658`/`0.523095`/`0.531066` - increments `+0.018586`/`+0.021538`/`+0.019751` - so it
clears the `0.020` floor in one seed of three while every client median holds, and the verdict is
`same-information`: the constraint duplicates the orientation the map already carries. The line is retired in
[docs/DIRECTION.md](docs/DIRECTION.md) section 4, no arm in it ships anything, and `0.540030` stays the
deployable read ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-153; report
`docs/exp153-composition.json`).

**2026-12-07, EXP-152: the labels-free route stalls at the cluster geometry.** Entropy minimisation of EXP-146's
cluster discriminant at fixed norm under a balanced prior accepts no step at all for `fourwide` at the granted
placement in any seed (entropy `0.034873` -> `0.034873`, rotation `0.000°`) and `0.10°` at the shipping frame, and the
intercept it imposes costs `0.022` pooled (`0.495264` -> `0.473225`) with every client down; the three pre-registered
claims are refused and the verdict is `refinement-stalls`. With the partition and the read already excluded, three
independent label-free criteria now fail on the same cells, so the next card composes the two label-free terms the
record holds
([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-152; report `docs/exp152-entropy-refinement.json`).

**2026-12-06, EXP-151: `fourwide`'s gap is the fit population, not the feature or the read.** A declared
three-width nonlinear read on the same frozen `64` features, fitted on the client's own held-out labels and scored
out-of-fold, reads `0.954907`/`0.953799`/`0.954115` against EXP-145's `0.955133` bound - below it, and never above
the 5-fold linear read's `0.957051` - so capacity buys less than the `0.020` floor and the bound is what the features
carry. With the partition already excluded, the term that separates `0.494`-class from `0.955`-class on the same
features is where the map is fitted; the next card attacks that, and nothing here ships a read
([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-151; report `docs/exp151-oracle-read.json`).

**2026-12-06, EXP-150: the remaining `fourwide` gap is not the partition.** A two-component soft-EM mixture
replacing the cluster arm's hard assignment - responsibilities from the client's own unlabelled cells, oriented
by the fit corpus's class means, scored by the responsibility-weighted centroids - reads `fourwide` at
`0.499601` pooled and `0.527906` median at the granted placement, `+0.005618` where the committed bar was `0.020`,
while rotating its discriminant by `39%` of its norm. The lift claim is refused; the specialised clients, the
`0.020` trade and every selector commitment hold, and the granted-placement read rises `0.003697` to
`0.722227`-class ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-150; report
`docs/exp150-soft-partition.json`).

**2026-12-06, EXP-149: the label-free per-client choice holds both ends.** Committing each client on the
correlation between the source map's logits and its own cluster discriminant - unlabelled cells, fixed `0.5`
cut - keeps `fourtris`/`blueprint` at `0.638`/`0.657` at the shipped frame (pooled `0.526658`-class, losses
`0.013372`-class) and reorients `fourwide` at the granted placement to `0.493983`-class pooled / `0.519566`
median / AUROC `0.850461`-class, where the arm reads `0.718530`-class pooled overall. All three claims met in
all three seeds with stable commitments, and EXP-148's implied-class statistic is refuted in its deployable
form ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-149; report
`docs/exp149-contrast-choice.json`).

**2026-12-06, EXP-148: the label-free choice never fires.** A per-client selector committing on the sign of
the cosine between the source direction and the client's own unlabelled cluster direction returns all `18`
cosines positive, so every client takes EXP-147's soft map: `0.526658`/`0.523095`/`0.531066` shipped with
`fourtris`/`blueprint` at `0.638`/`0.657` (claims 1 and 3 met) and `fourwide` still `0.002099`/`0.001105`/
`0.001088` pooled, `0.000000` median, AUROC `0.194816`-class at the granted placement (claim 2 refused). The
two full directions share most of their norm, so the sign is uninformative; the contrast-normalised statistic
reads `0.194816`-class against `0.997`-class ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-148;
report `docs/exp148-rule-choice.json`).

**2026-12-06, EXP-147: the soft rule keeps the clients and cannot reorient.** KL-anchored self-training
on each client's unlabelled boards holds the shipped frame to `0.526658`/`0.523095`/`0.531066`
(`0.013372`/`0.011304`/`0.001141` below the truth refit, inside the `0.020` trade) and restores `fourtris`
`0.638287`-class and `blueprint` `0.656930`-class, but reads `fourwide` at `0.002099`/`0.001105`/`0.001088`
pooled and `0.000000` at the board median at the granted placement (AUROC `0.194816`-class, unadapted). Cost
claim met, both mechanism claims refused, and the best pooled exact figure in this line (`0.561123`-class) on
the clients it keeps ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-147; report
`docs/exp147-soft-adaptation.json`).

**2026-12-06, EXP-146: the inverted orientation is recoverable without labels, and the recovery costs more
than the trade.** Two-cluster self-labelling oriented by the source class means, on each client's own
unlabelled boards, takes `fourwide`'s granted-placement AUROC from `0.186050`/`0.175564`/`0.173580` to
`0.850461`/`0.850061`/`0.851143` and its read from `0.0` to `0.493983`/`0.494081`/`0.493983` pooled and
`0.519566` at the board median (bar `0.081072`, own-label bound `0.955133`). At the shipped frame the adapted
map reads `0.495264`/`0.495297`/`0.495363` - above the shipped head's `0.475638` bar but
`0.044767`/`0.039102`/`0.036844` below the truth refit - so the cost claim is refused and the truth refit
stays the standing read ([docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md), EXP-146; report
`docs/exp146-unlabelled-adaptation.json`).


`docs/exp141-column-context.json`; defectsX `V-365`, `V-366` in [docs/BUG_LOG.md](docs/BUG_LOG.md)).
