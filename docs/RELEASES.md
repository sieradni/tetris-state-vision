# Releases and updates

Status: **release engineering, 2026-12-12.** This page states what a release is, which
version means what, how a user updates, and the steps that cut a release. It makes no
accuracy claim and changes no measurement.

## 1. What a release is

A release is a built wheel plus its sha256. The wheel carries the package, the one
console script `tetris-vision`, and the synthetic example checkpoint that lets a clean
install read a board with no external artifact ([READ_TOOL.md](READ_TOOL.md) sections 2
and 11).

A release is a **review tool**. Every read says `needs_review` or `unsupported`, and no
document is an accepted state. The project has no validated complete screenshot parser
and no real-capture claim. A release changes what a user can run and integrate; it does
not change what the program claims about accuracy.

## 2. The four versions

| identifier | where it is | changes when |
|---|---|---|
| `tool_version` | package metadata, `tetris_vision.__version__`, `tetris-vision version` | any release |
| `api_version` | `tetris_vision.api.version_info()` (`1.0`) | a Python function is removed, renamed or changes meaning |
| `document_schema` | every document's `schema_version` (`1.4`) | a document field is removed, renamed or changes meaning |
| `state_schema` | the `state` object's `schema_version` (`1.1`) | a state field is removed, renamed or changes meaning |

Adding a field or a function does not change `api_version` or a schema. Removing or
renaming one does, and needs a new major version with the changelog entry that states
it. A consumer that needs to survive an update pins the tool version and checks
`api_version` and `document_schema` before it reads a document.

`tetris-vision version` prints all four as one JSON object.

## 3. The stable interface

The supported Python surface is `tetris_vision.api`, importable without the optional
`train` extra:

```python
from tetris_vision import api

info = api.version_info()
document = api.read("board.png", checkpoint="example")
if document["decision"] == "needs_review":
    worklist = document["review"]["unresolved"]
```

| function | what it does |
|---|---|
| `api.read(image, *, checkpoint, solver_hold, threads)` | one path or PIL image in, one document out |
| `api.read_many(inputs, ...)` | images or directories in one process, one batch document |
| `api.load(checkpoint)` | the parser handle, for repeated reads |
| `api.version_info()` | the four identifiers above |
| `api.EXIT_CODES` | reason -> process status, the same table the command line uses |

`api.ReadError` carries `reason` and `detail`. A bad request raises it before any
document exists; use the reason and `api.EXIT_CODES[reason]` exactly as a script would
use the command line ([READ_TOOL.md](READ_TOOL.md) section 4). No call returns an
accepted state.

The JSON document is the integration format. It carries no binary payload, so a solver,
bot or store can keep it without importing this package. Its fields are the table in
[READ_TOOL.md](READ_TOOL.md) section 6; `review` is the worklist a person writes into.

## 4. Install and update from the local feed

A release reaches a user through a wheel feed: a local folder, a static host or a
GitHub release (section 9). `scripts/release.py feed` writes
`dist/feed/` from the wheels in `dist/`: the wheels themselves at the feed root (which is
what `--find-links` reads), a PEP 503 `simple/` tree that links to them, `index.html` and
`feed.json` with every digest. It lists every wheel in `dist`, so an
older version stays available, and it refuses to write a feed without the current version.

Regenerate the feed from a clean checkout (only `uv` and the checkout are needed; `dist/`
is generated, not tracked):

```powershell
uv build --wheel -o dist
.venv/Scripts/python.exe scripts/release.py feed
```

Install the feed's current wheel into a new environment. The checkout does not need to be
on the import path; only the feed path is given:

```powershell
uv venv .venv
uv pip install --python .venv/Scripts/python.exe --find-links "C:/path/to/dist/feed" "tetris-state-vision[train]"
```

The feed also carries a PEP 503 `simple/` index. Use it as an **extra** index, so that
Pillow and PyTorch still resolve from PyPI:

```powershell
uv pip install --python .venv/Scripts/python.exe --extra-index-url "file:///C:/path/to/dist/feed/simple" "tetris-state-vision[train]"
```

The `file:///` form needs the full path with forward slashes. Do **not** give the simple
tree as the only index (`--index-url`): it lists this package alone, so resolution fails
with `No solution found when resolving dependencies` and `pillow was not found in the
package registry` (observed 2026-12-12).

Upgrade that same environment to a newer wheel in the same feed:

```powershell
uv pip install --upgrade --python .venv/Scripts/python.exe --find-links "C:/path/to/dist/feed" "tetris-state-vision[train]"
```

Roll back to the previous wheel in the same feed:

```powershell
uv pip install --python .venv/Scripts/python.exe --find-links "C:/path/to/dist/feed" "tetris-state-vision[train]==0.5.0"
```

Then check what is installed:

```powershell
.venv/Scripts/tetris-vision.exe version
```

### Update with the tool itself

A wheel from `0.5.2` on can find and apply a newer release with no shell command and no
hand copy. Point it at the feed once, and it remembers:

```powershell
tetris-vision update --feed "C:/path/to/feed" --save
```

`--save` writes the feed into the per-user configuration
(`%APPDATA%/tetris-vision/config.json` on Windows,
`$XDG_CONFIG_HOME/tetris-vision/config.json` elsewhere, overridable with
`TETRIS_VISION_CONFIG`) and keeps every other key that file already holds.
`TETRIS_VISION_FEED` supplies a feed for one run. `--feed` takes a folder, a `file://` URL
or an `http(s)://` URL, so the same command reads a folder on this machine and a web host
([section 9](#9-hosting-the-update-channel)). After the feed is saved, two commands are
the whole update:

```powershell
tetris-vision update --check    # what does the feed offer? changes nothing
tetris-vision update            # install it into this environment
```

`--check` prints the running version, the newest version the feed lists, and that wheel's
name, size and sha256. `update` runs this environment's own installer (`uv` when it is on
the path, otherwise `pip` from the running interpreter) against the feed with `--upgrade`,
then starts a fresh interpreter and prints the version the environment holds now. It
refuses to report an update unless that interpreter answers with the version it asked for.
The newest wheel is chosen by version, not by its place in the feed. Exit `2` means the
feed or the request is unusable and nothing was applied; exit `1` means the installer
failed, and its own message is printed.

An update does not touch the saved configuration, the user's images or a document already
written: only the package files inside the environment change. `[train]` is kept if the
install has it, and is never added to an install that does not.

Windows does not let a running program replace its own launcher, and
`Scripts/tetris-vision.exe` is that launcher. When the command that asks for the update is
the launcher itself, the tool starts a small helper (`python -m tetris_vision.update
apply`) that begins the moment the command exits and installs the wheel, retrying only
while the launcher is still locked. The command then prints `status: scheduled` with the
path of the record it will write - `last-update.json`, beside the configuration - and the
next command reports the new version. Every other case, including the same update run on
Linux or macOS, installs in place and prints `status: updated` straight away. The helper
records `status: failed` with the installer's own message instead of leaving a half
install, and `update --check` prints that record as `last_update` when it is there.

The base wheel reads and validates without `train`; `[train]` adds CPU-only torch and is
needed by `read`. A caller that needs one exact version appends `==0.5.1` to the package
name; a rollback installs the older wheel from the same feed the same way. Stored review
records name the `tool_version` that wrote them, and an install refuses a record written
by a different version, so keep the wheel that wrote a record with the record.

Before believing a copied digest, run `scripts/release.py manifest` against the wheel
you received and compare `sha256`; the manifest is generated from the bytes, not typed.

## 5. Cutting a release

Run from a clean tree. [COMPUTE.md](COMPUTE.md) section 4 says which tier each step
costs; a version bump and a docs edit are local changes, while the artifact proof is an
evidence run and carries a receipt.

1. **Add the changelog entry** under `## [Unreleased]` in [CHANGELOG.md](../CHANGELOG.md).
   Say what changed for a user, and say when a version or schema moved.
2. **Bump** the version in every file that carries it:

   ```powershell
   .venv/Scripts/python.exe scripts/release.py bump 0.5.0 --date 2026-12-12
   ```

   It updates `pyproject.toml`, `tetris_vision.__version__`, the README wheel name and
   version line, the changelog heading and the version-pinned test fixtures. Historical
   pages keep the version they recorded; it never rewrites evidence.
3. **Check** that the tree agrees with itself:

   ```powershell
   .venv/Scripts/python.exe scripts/release.py check
   ```

   The same check runs in `tests/test_release_contract.py`.
4. **Run the tests** the change needs ([COMPUTE.md](COMPUTE.md) section 4). A release
   that moves shared machinery takes the full suite; a docs-only release does not.
5. **Build the wheel** into a new directory:

   ```powershell
   uv build --wheel -o dist
   ```

6. **Prove the artifact** through the bounded launcher, with its ceiling stated in the
   transcript first, writing a new report and receipt:

   ```powershell
   .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 2048 --wall-seconds 900 --work-items 60 --threads 1 --receipt runs/artifact-check-r<new>-job.json -- .venv/Scripts/python.exe -X utf8 scripts/verify_artifact.py --report docs/artifact-check-r<new>.json
   ```

   The report records the wheel name, size and digest, both clean-environment installs,
   the quickstart, the base install and the missing-data exit.
7. **Write the manifest** beside the wheel:

   ```powershell
   .venv/Scripts/python.exe scripts/release.py manifest
   ```

   `dist/release.json` carries the versions, the artifact names, their byte sizes and
   their sha256.
8. **Serve it from the local feed.** Rebuild `dist/feed` from the wheels in `dist/`, then
   upgrade one existing environment with the documented command and check the version:

   ```powershell
   .venv/Scripts/python.exe scripts/release.py feed
   uv pip install --upgrade --python <env>/Scripts/python.exe --find-links "<feed>" "tetris-state-vision[train]"
   <env>/Scripts/tetris-vision.exe version
   ```

   `scripts/verify_feed.py` runs the install and the upgrade against one environment and
   writes a report for each.
9. **Record and hand over.** Add the wheel name and digest to the release note. Upload,
   publishing and any public text are outside this repository's commands; where a
   release goes is not decided here.

## 6. What an update may not do

- It may not change a bar, threshold, gate or frozen scope. Those are research records,
  not release parameters.
- It may not drop a document field or a stated reason without a schema change and a
  changelog entry that names the break.
- It may not turn an unknown into an empty cell, a hidden cell, a guessed piece or an
  accepted state.
- It may not publish a claim. Product claims and public text are reserved decisions
  ([AGENTS.md](../AGENTS.md)).
- It may not delete older wheels, reports or receipts. A release is additive history.

## 7. The 0.5.0 artifact, proven

Receipt `runs/artifact-check-r21-job.json` (`passed`, exit `0`, `148.707` s, peak job commit
`582,025,216` B under the declared `2,048` MiB, `git_dirty: false` at `0b2b70b`) and report
[artifact-check-r12.json](artifact-check-r12.json). The instrument builds the wheel from the
committed tree, installs it into two clean environments where the checkout is not on the
import path, and follows the quickstart verbatim with no file supplied from the checkout.

| fact | value |
|---|---|
| wheel | `tetris_state_vision-0.5.0-py3-none-any.whl`, `2,637,718` B, `sha256 70b3ac36715e2dc93154efc5ce62edebbf602e18eef2a4e7d6e21970fff0bf3d` |
| package data | `example-checkpoint/manifest.json` and `weights.pt` - the only non-module files |
| versions | metadata, code, document and generator all `0.5.0`, under Python `3.14.7` |
| quickstart `read` | exit `0`, schema `1.4`, `needs_review`, review `required` with 3 rows, `model_id` the packaged digest |
| console | 3 work rows, one hold recorded, the exported pair validates, `review_status: valid` |
| library | the same document as the CLI in state, review, abstentions, reason, decision and versions |
| exits | `2`, `3`, `4`, `5`, `6`, `9`, no traceback |
| base install | `read` exits `8` `read-unavailable`; `generate` completes |
| missing package data | `read` exits `6` `checkpoint-missing` |

The digest is the one `dist/release.json` records for the locally built wheel, so the shipped
digest and the proven artifact name the same bytes. This is one build on one host of the
synthetic example artifact: it establishes that the release installs and runs, not an
accuracy claim and not a public release.

### The 0.5.4 artifact, proven

Receipt `runs/artifact-check-r25-job.json` (`passed`, exit `0`, `230.763` s, peak job commit
`830,943,232` B under the declared `2,048` MiB, `git_dirty: false` at `b114235`) and report
[artifact-check-r13.json](artifact-check-r13.json). The instrument was updated to expect the
packaged `panel-reader/` files and to record the worklist row the demo read reports
(`untyped_occupied_cells`); the earlier failed attempts are retained as receipts `r22` and
`r24`.

| fact | value |
|---|---|
| wheel | `tetris_state_vision-0.5.4-py3-none-any.whl`, `3,364,865` B, `sha256 2bb9bb29edcf441e5f0073dd906cd3887da99122489e283c6dc6d2d241f6ea87` |
| package data | `example-checkpoint/{manifest.json,weights.pt}` and `example-checkpoint/panel-reader/{manifest.json,weights.pt}` |
| versions | metadata, code, document and generator all `0.5.4`, under Python `3.14.7` |
| quickstart `read` | exit `0`, schema `1.4`, `needs_review`, review `required` with 1 row, `model_id` the packaged digest |
| console | 1 work row, one cell type recorded, the exported pair validates, `review_status: valid` |
| library | the same document as the CLI in state, review, abstentions, reason, decision and versions |
| exits | `2`, `3`, `4`, `5`, `6`, `9`, no traceback |
| release-local `read` | exit `0`, `needs_review`, `required` with 1 row, 200 settled cells, 28 typed cells |
| base install | `read` exits `8` `read-unavailable`; `generate` completes |
| missing package data | `read` exits `6` `checkpoint-missing` |

### The 0.5.5 artifact, proven

Receipt `runs/artifact-check-r28-job.json` (`passed`, exit `0`, `279.456` s, peak job commit
`864,923,648` B under the declared `1,024` MiB, `git_dirty: false` at `3c4ad08`) and report
[artifact-check-r14.json](artifact-check-r14.json). Attempts `r26` (failed before launch on a
relative child path, V-030) and `r27` (refused admission by the system pressure guard on
host commit reservation) are retained.

| fact | value |
|---|---|
| wheel | `tetris_state_vision-0.5.5-py3-none-any.whl`, `3,388,311` B, `sha256 09565ede91bc8d134567aee8bd2a007dd49c463b2cc70ed9ff572742cab73b91` |
| package data | `example-checkpoint/{manifest.json,weights.pt}` and `example-checkpoint/panel-reader/{manifest.json,weights.pt}` |
| versions | metadata, code, document and generator all `0.5.5`, under Python `3.14.7` |
| quickstart `read` | exit `0`, schema `1.4`, `needs_review`, review `required` with 1 row, `model_id` the packaged digest |
| console | 1 work row, one cell type recorded, the exported pair validates, `review_status: valid` |
| library | the same document as the CLI in state, review, abstentions, reason, decision and versions |
| exits | `2`, `3`, `4`, `5`, `6`, `9`, no traceback |
| release-local `read` | exit `0`, `needs_review`, `required` with 1 row, 200 settled cells, 28 typed cells |
| base install | `read` exits `8` `read-unavailable`; `generate` completes |
| missing package data | `read` exits `6` `checkpoint-missing` |

The digest is the one `dist/release.json` records for the locally built wheel, so the shipped
digest and the proven artifact name the same bytes. This is one build on one host of the
synthetic example artifact: it establishes that the release installs and runs, not an
accuracy claim and not a public release.

### The 0.5.6 artifact, proven

Receipt `runs/artifact-check-r29-job.json` (`passed`, exit `0`, `283.203` s, peak job commit
`864,612,352` B under the declared `1,024` MiB, `git_dirty: false` at `8e06146`) and report
[artifact-check-r15.json](artifact-check-r15.json).

| fact | value |
|---|---|
| wheel | `tetris_state_vision-0.5.6-py3-none-any.whl`, `3,391,999` B, `sha256 b14e6cb56e42abfca7b12be1cd8593ab3f89cc62c1c6458f0e5649bbebbb5e79` |
| package data | `example-checkpoint/{manifest.json,weights.pt}` and `example-checkpoint/panel-reader/{manifest.json,weights.pt}` |
| versions | metadata, code, document and generator all `0.5.6`, under Python `3.14.7` |
| quickstart `read` | exit `0`, schema `1.4`, `needs_review`, review `required` with 1 row, `model_id` the packaged digest |
| console | 1 work row, one cell type recorded, the exported pair validates, `review_status: valid` |
| library | the same document as the CLI in state, review, abstentions, reason, decision and versions |
| exits | `2`, `3`, `4`, `5`, `6`, `9`, no traceback |
| base install | `read` exits `8` `read-unavailable`; `generate` completes |
| missing package data | `read` exits `6` `checkpoint-missing` |

The wheel digest matches the one `dist/release.json` records. This is one build on one host
of the synthetic example artifact: it establishes that the release installs and runs, not an
accuracy claim and not a public release.

### The 0.5.7 artifact, proven

Receipt `runs/artifact-check-r30-job.json` (`passed`, exit `0`, `273.659` s, peak job commit
`853,372,928` B under the declared `2,048` MiB, `git_dirty: false` at `4ea917e`) and report
[artifact-check-r16.json](artifact-check-r16.json).

| fact | value |
|---|---|
| wheel | `tetris_state_vision-0.5.7-py3-none-any.whl`, `3,397,427` B, `sha256 65a6b03aa900b3afe830b4770404d4882c7ceaa6686d02dfcf7968755937c253` |
| package data | `example-checkpoint/{manifest.json,weights.pt}` and `example-checkpoint/panel-reader/{manifest.json,weights.pt}` |
| versions | metadata, code, document and generator all `0.5.7`, under Python `3.14.7` |
| quickstart `read` | exit `0`, schema `1.4`, `needs_review`, review `required` with 1 row, `model_id` the packaged digest |
| console | 1 work row, one cell type recorded, the exported pair validates, `review_status: valid` |
| library | the same document as the CLI in state, review, abstentions, reason, decision and versions |
| exits | `2`, `3`, `4`, `5`, `6`, `9`, no traceback |
| base install | `read` exits `8` `read-unavailable`; `generate` completes |
| missing package data | `read` exits `6` `checkpoint-missing` |

The wheel digest matches the one `dist/release.json` records. This is one build on one host
of the synthetic example artifact: it establishes that the release installs and runs, not an
accuracy claim and not a public release.

## 8. The local feed, verified

`scripts/verify_feed.py` is the instrument that proves the two documented commands. It
installs from the feed into one environment, checks that the import resolves inside
`site-packages`, and then uses the installed tool: `tetris-vision version`, a synthetic
`generate`, a CLI `read`, and the review console's read -> record -> export -> validate
round trip. `--action upgrade` repeats the same checks on the same environment after a
newer wheel is in the feed.

```powershell
.venv/Scripts/python.exe scripts/verify_feed.py --action install --feed dist/feed --venv C:/tmp/feed-env --expect-version 0.5.0 --report docs/feed-install-r1.json
.venv/Scripts/python.exe scripts/verify_feed.py --action upgrade --feed dist/feed --venv C:/tmp/feed-env --expect-version 0.5.1 --report docs/feed-upgrade-r1.json
```

Run each through `scripts/run_bounded.py` with a receipt when it may exceed 30 s. The two
halves were run that way against one environment at two clean heads:

| step | receipt | head | wall | peak job commit | installed |
|---|---|---|---|---|---|
| install | `runs/feed-install-r2-job.json` | `92f9485` | `76.179` s | `553,828,352` B | `0.5.0` |
| upgrade | `runs/feed-upgrade-r1-job.json` | `013fbf0` | `15.315` s | `553,209,856` B | `0.5.1` |

Both receipts are `passed`, exit `0`, `git_dirty: false`, under the declared `2,048` MiB.
The reports [feed-install-r1.json](feed-install-r1.json) and
[feed-upgrade-r1.json](feed-upgrade-r1.json) carry the facts:

| fact | install | upgrade |
|---|---|---|
| wheel | `tetris_state_vision-0.5.0-py3-none-any.whl`, `sha256 70b3ac...f0bf3d` | `tetris_state_vision-0.5.1-py3-none-any.whl`, `sha256 aec01f...30e826` |
| command | `uv pip install --find-links <feed> "tetris-state-vision[train]"` | the same with `--upgrade` |
| installed | metadata `0.5.0`, code `0.5.0` | metadata `0.5.1`, code `0.5.1` |
| API and schema | `api 1.0`, document `1.4`, state `1.1` | `api 1.0`, document `1.4`, state `1.1` |
| import | the install's `site-packages`, not the checkout | the same install, upgraded in place |
| CLI read | exit `0`, `needs_review`, `required`, 3 rows, 200 settled cells | exit `0`, `needs_review`, `required`, 3 rows, 200 settled cells |
| console | 3 work rows, one recorded, exported pair `valid`, export equals the stored read | the same on `0.5.1` |

What this establishes: a user with only the feed installs the current wheel, uses it, and
upgrades the same environment to the next wheel with the documented command, and the tool
reports the new version and the unchanged schema. What it does not establish: any accuracy
claim, or a public release. The feed is a file path on this machine; a public destination is
still not chosen, so publishing is the one step that waits for the owner.

### The 0.5.5 feed, verified

Receipt `runs/feed-install-r5-job.json` (`passed`, exit `0`, `56.912` s, peak job commit
`835,375,104` B under the declared `2,048` MiB, `git_dirty: false` at `8797ef9`) and report
[feed-install-r3.json](feed-install-r3.json): the wheel
`tetris_state_vision-0.5.5-py3-none-any.whl` (`sha256 09565ede...73b91`) installs from
`dist/feed` into `C:/tmp/feed-env-055`, imports from `site-packages`, reports `0.5.5`, and
completes the CLI read (`needs_review`) and the console review round trip (`valid`).

Receipt `runs/feed-upgrade-r2-job.json` (`passed`, exit `0`, `37.090` s, peak job commit
`836,075,520` B under the declared `2,048` MiB, `git_dirty: false` at `2e4ca28`) and report
[feed-upgrade-r2.json](feed-upgrade-r2.json): the same environment rolled back to `0.5.4`
with the documented command (`tetris-vision version` reported `0.5.4`), then
`verify_feed.py --action upgrade` installed `0.5.5` from `dist/feed`, reported `0.5.5` and
repeated the CLI read and console round trip.

### The 0.5.6 feed, verified

Receipt `runs/feed-install-r6-job.json` (`passed`, exit `0`, `85.475` s, peak job commit
`838,012,928` B under the declared `2,048` MiB, `git_dirty: false` at `8055d8f`) and report
[feed-install-r4.json](feed-install-r4.json): the wheel
`tetris_state_vision-0.5.6-py3-none-any.whl` (`sha256 b14e6cb5...bb5e79`) installs from
`dist/feed` into `C:/tmp/feed-env-056-r1`, imports from `site-packages`, reports `0.5.6`, and
completes the CLI read (`needs_review`) and the console review round trip (`valid`).

Receipt `runs/feed-upgrade-r3-job.json` (`passed`, exit `0`, `44.394` s, peak job commit
`823,144,448` B under the declared `2,048` MiB, `git_dirty: false` at `3480049`) and report
[feed-upgrade-r3.json](feed-upgrade-r3.json): the same environment rolled back to `0.5.5`
(`tetris-vision` imported as `0.5.5`), then `verify_feed.py --action upgrade` installed
`0.5.6` from `dist/feed`, reported `0.5.6` and repeated the CLI read and console round trip.

### The 0.5.7 feed, verified

Receipt `runs/feed-install-r7-job.json` (`passed`, exit `0`, `66.640` s, peak job commit
`826,462,208` B under the declared `2,048` MiB, `git_dirty: false` at `c0315d0`) and report
[feed-install-r5.json](feed-install-r5.json): the wheel
`tetris_state_vision-0.5.7-py3-none-any.whl` (`sha256 65a6b03a...5937c253`) installs from
`dist/feed` into `C:/tmp/feed-env-057`, imports from `site-packages`, reports `0.5.7`, and
completes the CLI read (`needs_review`) and the console review round trip (`valid`).

Receipt `runs/feed-upgrade-r4-job.json` (`passed`, exit `0`, `44.068` s, peak job commit
`840,335,360` B under the declared `2,048` MiB, `git_dirty: false` at `c0315d0`) and report
[feed-upgrade-r4.json](feed-upgrade-r4.json): the same environment rolled back to `0.5.6`
(`tetris-vision` imported as `0.5.6`), then `verify_feed.py --action upgrade` installed
`0.5.7` from `dist/feed`, reported `0.5.7` and repeated the CLI read and console round trip.

### The 0.5.8 artifact, proven

Receipt `runs/artifact-check-r32-job.json` (`passed`, exit `0`, `295.377` s, peak job commit
`854,450,176` B under the declared `2,048` MiB, `git_dirty: false` at `40c5999`) and report
[artifact-check-r18.json](artifact-check-r18.json). This is the rebuilt wheel after the
panel follow-up `5853e34`; the earlier build at `899575e` passed as
`runs/artifact-check-r31-job.json` ([artifact-check-r17.json](artifact-check-r17.json),
`3,399,436` B, `sha256 f7733d69...74a390`) and is retained as history.

| fact | value |
|---|---|
| wheel | `tetris_state_vision-0.5.8-py3-none-any.whl`, `3,399,610` B, `sha256 b4d52cb6e8bbe963cdc1ee14f3ef5a8468179190932b64b21e19527a411f8960` |
| package data | `example-checkpoint/{manifest.json,weights.pt}` and `example-checkpoint/panel-reader/{manifest.json,weights.pt}` |
| versions | metadata, code, document and generator all `0.5.8`, under Python `3.14.7` |
| quickstart `read` | exit `0`, schema `1.4`, `needs_review`, review `required` with 1 row, `model_id` the packaged digest |
| console | 1 work row, one cell type recorded, the exported pair validates, `review_status: valid` |
| library | the same document as the CLI in state, review, abstentions, reason, decision and versions |
| exits | `2`, `3`, `4`, `5`, `6`, `9`, no traceback |
| base install | `read` exits `8` `read-unavailable`; `generate` completes |
| missing package data | `read` exits `6` `checkpoint-missing` |

The wheel digest matches the one `dist/release.json` records. This is one build on one host
of the synthetic example artifact: it establishes that the release installs and runs, not an
accuracy claim and not a public release.

### The 0.5.8 feed, verified

Receipt `runs/feed-install-r9-job.json` (`passed`, exit `0`, `85.834` s, peak job commit
`824,455,168` B under the declared `2,048` MiB, `git_dirty: false` at `917ae16`) and report
[feed-install-r7.json](feed-install-r7.json): the rebuilt wheel
`tetris_state_vision-0.5.8-py3-none-any.whl` (`sha256 b4d52cb6...41f8960`) installs from
`dist/feed` into `C:/tmp/feed-env-058b`, imports from `site-packages`, reports `0.5.8`, and
completes the CLI read (`needs_review`) and the console review round trip (`valid`).

Receipt `runs/feed-upgrade-r7-job.json` (`passed`, exit `0`, `50.246` s, peak job commit
`825,331,712` B under the declared `2,048` MiB, `git_dirty: false` at `e87a8c9`) and report
[feed-upgrade-r7.json](feed-upgrade-r7.json): the same environment rolled back to `0.5.7`
(`tetris-vision` reported `0.5.7`), then `verify_feed.py --action upgrade` installed
`0.5.8` from `dist/feed`, reported `0.5.8` and repeated the CLI read and console round trip.
The earlier build's feed proofs `runs/feed-install-r8-job.json`
([feed-install-r6.json](feed-install-r6.json)) and `runs/feed-upgrade-r6-job.json`
([feed-upgrade-r6.json](feed-upgrade-r6.json)) covered the superseded wheel
`sha256 f7733d69...74a390` and are retained as history; the still earlier
`runs/feed-upgrade-r5-dirty-job.json` attempt recorded `git_dirty: true` and is also
retained.

### The 0.5.9 artifact, proven

Receipt `runs/artifact-check-r33-job.json` (`passed`, exit `0`, `244.267` s, peak job
commit `879,591,424` B under the declared `2,048` MiB, `git_dirty: false` at `ef1d124`)
and report [artifact-check-r19.json](artifact-check-r19.json):

| fact | value |
|---|---|
| wheel | `tetris_state_vision-0.5.9-py3-none-any.whl`, `3,403,125` B, `sha256 4a8234665a374629849891559cd99d890e74d40929ce75004c8ab3a8372a50c0` |
| package data | `example-checkpoint/{manifest.json,weights.pt}` and `example-checkpoint/panel-reader/{manifest.json,weights.pt}` |
| versions | metadata, code, document and generator all `0.5.9`, under Python `3.14.7` |
| quickstart `read` | exit `0`, schema `1.4`, `needs_review`, review `required` with 1 row, `model_id` the packaged digest |
| console | 1 work row, one cell type recorded, the exported pair validates, `review_status: valid` |
| library | the same document as the CLI in state, review, abstentions, reason, decision and versions |
| exits | `2`, `3`, `4`, `5`, `6`, `9`, no traceback |
| base install | `read` exits `8` `read-unavailable`; `generate` completes |
| missing package data | `read` exits `6` `checkpoint-missing` |

The wheel digest matches the one `dist/release.json` records. This is one build on one host
of the synthetic example artifact: it establishes that the release installs and runs, not an
accuracy claim and not a public release.

### The 0.5.9 feed, verified

Receipt `runs/feed-install-r10-job.json` (`passed`, exit `0`, `66.290` s, peak job commit
`838,696,960` B under the declared `2,048` MiB, `git_dirty: false` at `dc597af`) and report
[feed-install-r8.json](feed-install-r8.json): the wheel
`tetris_state_vision-0.5.9-py3-none-any.whl` (`sha256 4a823466...72a50c0`) installs from
`dist/feed` into `C:/tmp/feed-env-059`, imports from `site-packages`, reports `0.5.9`, and
completes the CLI read (`needs_review`) and the console review round trip (`valid`).

Receipt `runs/feed-upgrade-r9-job.json` (`passed`, exit `0`, `39.071` s, peak job commit
`840,810,496` B under the declared `2,048` MiB, `git_dirty: false` at `0b9b50a`) and report
[feed-upgrade-r9.json](feed-upgrade-r9.json): the same environment was rolled back to
`0.5.8` (`tetris-vision` imported as `0.5.8`), then `verify_feed.py --action upgrade`
installed `0.5.9` from `dist/feed`, reported `0.5.9` and repeated the CLI read and console
round trip. The earlier dirty attempt `runs/feed-upgrade-r8-job.json` is retained under
`runs/feed-upgrade-r8-dirty-proof.json` as history.

### The 0.5.10 artifact, proven

Receipt `runs/artifact-check-r34-job.json` (`passed`, exit `0`, `275.057` s, peak job
commit `864,133,120` B under the declared `2,048` MiB, `git_dirty: false` at `d63bdf7`)
and report [artifact-check-r20.json](artifact-check-r20.json):

| fact | value |
|---|---|
| wheel | `tetris_state_vision-0.5.10-py3-none-any.whl`, `3,408,386` B, `sha256 d882f5c0a39c1a8ddc1eecc76e1091d82c2cb044e920ca69c176d449691d8d56` |
| package data | `example-checkpoint/{manifest.json,weights.pt}` and `example-checkpoint/panel-reader/{manifest.json,weights.pt}` |
| versions | metadata, code, document and generator all `0.5.10`, under Python `3.14.7` |
| quickstart `read` | exit `0`, schema `1.4`, `needs_review`, review `required` with 1 row, `model_id` the packaged digest |
| console | 1 work row, one cell type recorded, the exported pair validates, `review_status: valid` |
| library | the same document as the CLI in state, review, abstentions, reason, decision and versions |
| exits | `2`, `3`, `4`, `5`, `6`, `9`, no traceback |
| base install | `read` exits `8` `read-unavailable`; `generate` completes |
| missing package data | `read` exits `6` `checkpoint-missing` |

The wheel digest matches the one `dist/release.json` records. This is one build on one host
of the synthetic example artifact: it establishes that the release installs and runs, not an
accuracy claim and not a public release.

### The 0.5.10 feed, verified

Receipt `runs/feed-install-r11-job.json` (`passed`, exit `0`, `91.850` s, peak job commit
`822,710,272` B under the declared `2,048` MiB, `git_dirty: false` at `3f69030`) and report
[feed-install-r9.json](feed-install-r9.json): the wheel
`tetris_state_vision-0.5.10-py3-none-any.whl` (`sha256 d882f5c0...91d8d56`) installs from
`dist/feed` into `C:/tmp/feed-env-0510`, imports from `site-packages`, reports `0.5.10`, and
completes the CLI read (`needs_review`) and the console review round trip (`valid`).

Receipt `runs/feed-upgrade-r10-job.json` (`passed`, exit `0`, `42.631` s, peak job commit
`836,481,024` B under the declared `2,048` MiB, `git_dirty: false` at `1d9dd56`) and report
[feed-upgrade-r10.json](feed-upgrade-r10.json): the same environment was rolled back to
`0.5.9` (`tetris-vision` reported `0.5.9`), then `verify_feed.py --action upgrade`
installed `0.5.10` from `dist/feed`, reported `0.5.10` and repeated the CLI read and console
round trip.

### The 0.5.12 artifact and feed, proven

All three runs passed with exit `0` and `git_dirty: false` under `2,048` MiB. The wheel is
`tetris_state_vision-0.5.12-py3-none-any.whl`, `3,454,283` B,
`sha256 0c23e1396b4b469ded371c99eaaa79bcd9afc401d45976b134630780c647dee9`.

| proof | receipt | head | report |
|---|---|---|---|
| wheel, quickstart, exits and base install (`216.861` s) | `runs/artifact-check-r41-job.json` | `93c49a2` | [artifact-check-r22.json](artifact-check-r22.json) |
| install from `dist/feed` (`80.730` s) | `runs/feed-install-r14-job.json` | `69a454b` | [feed-install-r11.json](feed-install-r11.json) |
| upgrade from `0.5.11` (`62.479` s) | `runs/feed-upgrade-r12-job.json` | `8de344b` | [feed-upgrade-r12.json](feed-upgrade-r12.json) |

The parser was proven by the full suite at `d8ff79c` (`runs/suite-checkpoint-r273-job.json`, `4,482` tests) and
no packaged file changed after it. The release head carries its own gate receipt
([CONTINUATION_STATE.md](CONTINUATION_STATE.md)). This establishes that the release installs and
runs; it is not an accuracy claim.

### The 0.5.11 artifact and feed, proven

All three runs passed with exit `0` and `git_dirty: false` under `2,048` MiB. The wheel is
`tetris_state_vision-0.5.11-py3-none-any.whl`, `3,412,941` B,
`sha256 2c0d5c54b3affc76d22acc976d46cc058fa0ab1ead106497e8dd72380c29b982`.

| proof | receipt | head | report |
|---|---|---|---|
| wheel, quickstart, exits and base install (`350.374` s) | `runs/artifact-check-r35-job.json` | `189d242` | [artifact-check-r21.json](artifact-check-r21.json) |
| install from `dist/feed` (`92.441` s) | `runs/feed-install-r12-job.json` | `5380c6d` | [feed-install-r10.json](feed-install-r10.json) |
| upgrade from `0.5.10` (`43.465` s) | `runs/feed-upgrade-r11-job.json` | `21c18b5` | [feed-upgrade-r11.json](feed-upgrade-r11.json) |

The full suite passed at `189d242` (`runs/suite-checkpoint-r255-job.json`, `4,397` tests). This
establishes that the release installs and runs; it is not an accuracy claim.

### The install, upgrade and roll-back cycle, re-run 2026-12-12

One temporary folder and one new environment, on Windows with Python `3.13.5`, using only
`dist/feed`. Each version was followed by the same round trip: `generate --count 3 --seed
20261202 --output runs/<tag>`, then `read
runs/<tag>/state-20261204-dense-diverse-clean/image.png --checkpoint example --out
runs/<tag>-read.json`. This is a documentation check, not a receipted evidence run; the
receipted halves are the two reports above.

| step | command | installed | `version` | round trip |
|---|---|---|---|---|
| install the simple index as an extra index | `uv pip install --extra-index-url "file:///<feed>/simple" "tetris-state-vision[train]"` | `0.5.1` | exit `0`, `tool_version 0.5.1` | not run at this step |
| install the previous wheel | `uv pip install --find-links <feed> "tetris-state-vision[train]==0.5.0"` | `0.5.0` | exit `0`, `tool_version 0.5.0` | `generate` exit `0`, `read` exit `0`, document `tool_version 0.5.0`, `needs_review`, `3` rows |
| upgrade | `uv pip install --upgrade --find-links <feed> "tetris-state-vision[train]"` | `0.5.1` | exit `0`, `tool_version 0.5.1` | `generate` exit `0`, `read` exit `0`, document `tool_version 0.5.1`, `needs_review`, `3` rows |
| roll back | `uv pip install --find-links <feed> "tetris-state-vision[train]==0.5.0"` | `0.5.0` | exit `0`, `tool_version 0.5.0` | `generate` exit `0`, `read` exit `0`, document `tool_version 0.5.0`, `needs_review`, `3` rows |

The extra-index install printed no warning. The only failure in the run was the same
command with `--index-url` instead of `--extra-index-url`: exit `1`, no package installed,
`No solution found when resolving dependencies` naming `pillow`. The two wheels carry
`generator_source_sha256` `411926a8...e0c286` (`0.5.0`) and `8903e3bd...164b87` (`0.5.1`),
and each `generate` printed the digest of the version that ran it.

## 9. Hosting the update channel

The channel is the feed, and nothing else. A feed is `feed.json` (every wheel, its size
and its sha256) with the wheels beside it. `scripts/release.py feed` writes one from the
wheels in `dist/`. The tool takes the feed as a URL and installs by the wheel's own URL,
so a folder, a static host and a GitHub release are the same channel to the same code.

**GitHub Releases needs no web host.** The repository is public, and a release serves
every attached file by name at a stable address:

| address | what it is |
|---|---|
| `https://github.com/sieradni/tetris-state-vision/releases/download/v0.5.3/<wheel>` | one tagged release's file |
| `https://github.com/sieradni/tetris-state-vision/releases/latest/download/feed.json` | the newest release's feed document |
| `https://github.com/sieradni/tetris-state-vision/releases/latest/download/<wheel>` | the newest release's file |

`.../releases/latest/download` is the value `--feed` takes, and
`.../latest/download/<wheel>` is where the tool installs from. Upload both, and the
release is the update channel.

**Publish a release.** The feed is built and checked first, then attached to a tag:

```powershell
uv build --wheel -o dist
.venv/Scripts/python.exe scripts/release.py feed
.venv/Scripts/python.exe scripts/github_release.py --notes-file <notes.md>           # plan only
.venv/Scripts/python.exe scripts/github_release.py --notes-file <notes.md> --publish
```

`scripts/github_release.py` reads `dist/feed/feed.json`, checks every wheel's size and
digest against it, and runs `gh release create` with `feed.json` and every listed wheel
as assets, so an older version stays downloadable for a rollback. Without `--publish` it
prints the plan and uploads nothing. Publishing needs the owner's release notes: public
text is a reserved decision ([AGENTS.md](../AGENTS.md)).

**Install from a release.** The wheel's name is on the release page:

```powershell
uv venv .venv
uv pip install --python .venv/Scripts/python.exe "tetris-state-vision[train] @ https://github.com/sieradni/tetris-state-vision/releases/download/v0.5.3/tetris_state_vision-0.5.3-py3-none-any.whl"
tetris-vision update --feed https://github.com/sieradni/tetris-state-vision/releases/latest/download --save
tetris-vision update --check
tetris-vision update
```

The requirement is spelled `name[extra] @ URL` because a bare URL cannot carry the
`[train]` extra, and `read` needs torch.

**Trust needs no setup for a public release.** GitHub serves a certificate from a public
authority. The feed fetch uses the standard library's TLS and the system trust store,
and the installer verifies the same certificate, so there is no certificate to install
and no verification switch to turn off. A **private** CA or self-signed host is the other
case, and both halves must trust it:

| half | what to set |
|---|---|
| the tool's own fetch (`urllib`) | `SSL_CERT_FILE=<bundle>` or the certificate in the system store |
| the installer (uv, or pip from the interpreter) | the same `SSL_CERT_FILE`; uv reads it and verifies against it |
| Python that resolves dependencies from PyPI | the bundle must hold the **public roots as well as** your CA, because `SSL_CERT_FILE` replaces the default set |

That last row was measured: with only the test CA in `SSL_CERT_FILE`, `uv` fetched the
wheel and then failed on `https://pypi.org/simple/pillow/` with
`invalid peer certificate: UnknownIssuer`, and a bundle of the public roots plus the CA
installed cleanly.

**Why a release page is not read with `--find-links`.** `--find-links <url>` needs the
host to list the folder, which a release page does not do, so an `http(s)` feed is
installed by naming the wheel's URL. A folder and a `file://` URL keep `--find-links`.

**One install may need a hand.** `0.5.2` and older build `--find-links <feed>`, so they
cannot update from a release page. Install `0.5.3` once with the command above; after
that the tool installs the named wheel and the cycle needs no hand copy.

**A private repository does not work without a token.** The command sends the URL and
nothing else: a private host must accept a URL that carries a token, or sit behind a
network the user is already on. A username and password prompt is not implemented.

**What stays the owner's decision.** This repository builds, proves and documents the
channel; it does not publish it ([AGENTS.md](../AGENTS.md), reserved decisions). The
owner supplies the decision to publish, the release notes, and - for anything other than
the public GitHub releases - the URL and its certificate.

What the channel does and does not check, stated plainly: the tool picks the wheel the
feed lists with the highest version, reports that wheel's size and sha256, and hands the
feed to the installer, which verifies the hash the `simple/` index states for a file it
downloads. It does not re-hash the installed files afterwards, and it does not sign
anything. `scripts/release.py manifest` is how a builder produces the digest list, and
`feed.json` is generated from the bytes rather than typed.

**Serve a feed locally, to see the same code path.** A static host is the alternative when
a repository is private. In the folder that holds the feed:

```powershell
python -m http.server 8000 --directory <feed>
```

then, in another terminal, `tetris-vision update --feed http://127.0.0.1:8000 --check`.
That URL exercises the `http(s)://` branch of `tetris_vision.update`, which is the branch
a web host reaches.

**Publish and prove.** Publish by rebuilding the feed and putting the folder where the
URL points:

```powershell
uv build --wheel -o dist
.venv/Scripts/python.exe scripts/release.py feed
```

### The whole cycle, proven on a real install

`scripts/verify_update.py` runs the cycle a user lives through, with no step read from
this checkout. Receipt `runs/update-proof-r1-job.json` (`passed`, exit `0`, `39.335` s,
peak job commit `608,894,976` B under the declared `4,096` MiB, `git_dirty: false` at
`c2116a1`) and report [update-proof-r1.json](update-proof-r1.json):

| step | what ran | result |
|---|---|---|
| publish | `release.feed` from a folder holding only the current wheel | feed names `0.5.2` |
| install | `uv pip install --python <venv> --find-links <feed> "tetris-state-vision[train]"` | exit `0`, `0.5.2` installed, console script present |
| save and use | `update --feed <feed> --save --config <config> --check`, `version`, `generate`, `read`, `draw` | exit `0`, feed saved, document `tool_version 0.5.2`, `needs_review`, `review.required` |
| publish a newer wheel | a `0.5.3` wheel built from a copy of the tree with only the version changed, then `release.feed` | feed lists both wheels |
| untouched install | `version` after publishing | still `0.5.2`: publishing does not change an install |
| discover | `update --check` (no `--feed`: the saved one) | `update-available`, `0.5.3`, sha256 `1dd54a94...e19932` |
| apply | `tetris-vision update` | `status: scheduled`, helper record `status: updated`, `installed 0.5.3`, installer exit `0` |
| after | `version`, `read` of the same image, `draw`, `update --check` | `tool_version 0.5.3`, `needs_review`, `required`, `up-to-date` |
| kept bytes | `config.json`, the earlier read document, its drawing, the source image | identical sha256 before and after the update |

| wheel | bytes | sha256 |
|---|---|---|
| `tetris_state_vision-0.5.2-py3-none-any.whl` | `3,326,147` | `4cf990a2546036f5946de70aa63f63c8456255b3352b6edceee7f79f74133c1d` |
| `tetris_state_vision-0.5.3-py3-none-any.whl` | `3,326,145` | `1dd54a9439d69fd2f7f3286aba5140ac34b3f6ecdb39c143f251ff674fe19932` |

The `0.5.3` wheel is a **test artifact**: `scripts/make_successor_wheel.py` builds it from
a copy of the tree with `pyproject.toml` and `tetris_vision.__init__` moved from `0.5.2` to
`0.5.3` and nothing else changed, and the report records that change. It exists so the
channel has a second release to carry; it is not published and it claims nothing.

What this establishes: an install built from this tree, installed by the documented
command, discovers a newer release in the feed, applies it with one command, reports the
new version, and keeps its settings and its files. What it does not establish: a public
release, a real host, or a wheel that differs in code. The successor differs in its version
string only, so this proves the channel and not a code update.

### The https cycle, on a real TLS server, with a release whose code changes

`scripts/verify_update_url.py` runs the release-page cycle with verification left on. It
serves a folder as `https://127.0.0.1:<port>/releases/...` from a leaf certificate signed
by a test CA, sets `SSL_CERT_FILE` to a bundle of the public roots plus that CA, installs
the baseline **by its tagged wheel URL**, saves `.../releases/latest/download` as the
feed, publishes a successor to the same address, and then updates. The successor is a
test artifact (`scripts/make_successor_wheel.py --add-about-command`) that carries one
user-visible change on top of its version: a new `about` command, so the update can be
told apart from a no-op by running it.

The certificate is a test CA and a leaf, made with `openssl`; no key or certificate is
stored in the repository:

```bash
openssl req -x509 -newkey rsa:2048 -keyout ca-key.pem -out ca.pem -days 30 -nodes \
  -subj "/CN=tetris-vision test CA" -addext "basicConstraints=critical,CA:TRUE"
openssl req -newkey rsa:2048 -keyout key.pem -out leaf.csr -nodes -subj "/CN=localhost"
printf 'basicConstraints=critical,CA:FALSE\nsubjectAltName=DNS:localhost,IP:127.0.0.1\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n' > leaf.ext
openssl x509 -req -in leaf.csr -CA ca.pem -CAkey ca-key.pem -CAcreateserial -out cert.pem -days 30 -extfile leaf.ext
cat <a public root bundle> ca.pem > bundle.pem
```

`bundle.pem` holds the public roots as well as the test CA, for the reason in the trust
table above.

Receipt `runs/update-url-proof-r1-job.json` (`passed`, exit `0`, `43.030` s, peak job
commit `610,828,288` B under the declared `4,096` MiB, `git_dirty: false` at `478db2a`)
and report
[update-url-proof-r1.json](update-url-proof-r1.json):

| step | what ran | result |
|---|---|---|
| serve | a `ThreadingHTTPServer` wrapped in `ssl.SSLContext(PROTOCOL_TLS_SERVER)`, leaf signed by the test CA | certificate verified, not disabled |
| install | `uv pip install --python <venv> "tetris-state-vision[train] @ https://.../releases/download/v0.5.3/<wheel>"` | exit `0`, `0.5.3` installed, console script present |
| use | `update --feed <https> --save --check`, `version`, `generate`, `read`, `draw` | exit `0`, feed saved, document `needs_review`, `0.5.3` |
| the old behaviour | `tetris-vision about` | exit `9` `usage-invalid`: the command does not exist yet |
| publish a newer wheel | `release.feed` over `0.5.3` and `0.5.4` at `.../latest/download` | both wheels listed |
| untouched install | `version` after publishing | still `0.5.3` |
| discover | `update --check` (the saved https feed) | `update-available`, `0.5.4`, sha256 `f6705c94...ab45ab` |
| apply | `tetris-vision update` | `status: scheduled`, helper record `status: updated`, `installed 0.5.4` |
| the new behaviour | `tetris-vision about` | exit `0`, `{"version": "0.5.4", "feed": "https://.../releases/latest/download"}` |
| after | `version`, `read` of the same image, `update --check` | `0.5.4`, `needs_review`, `up-to-date` |
| kept bytes | `config.json`, the earlier read document, its drawing, the source image | identical sha256 before and after |

| wheel | bytes | sha256 |
|---|---|---|
| `tetris_state_vision-0.5.3-py3-none-any.whl` | `3,326,591` | `96a991e3c6e10501d3f9089ea43e6b679eb71c6e3234cb7cdc9ec8bf6b85afd6` |
| `tetris_state_vision-0.5.4-py3-none-any.whl` (test artifact) | `3,326,672` | `f6705c94fab20198589be7e6791468178e80d7c79c8da113ccb6c33038ab45ab` |

The `0.5.4` wheel is not published and claims nothing: `scripts/make_successor_wheel.py`
builds it from a copy of the tree with the two version strings moved and the `about`
command added, and the report records that change. What this establishes: an install
that came from a release URL discovers and applies a newer release that changes
behaviour, over a verified TLS connection, and keeps its configuration and files. What
it does not establish: a GitHub-hosted run, or a release the owner has chosen to publish.
The server is local, and the certificate is a test CA.

### The published release, checked from the real address

`v0.5.12` was published 2026-12-24 at
<https://github.com/sieradni/tetris-state-vision/releases/tag/v0.5.12> (tag from commit
`01658ca`; `feed.json` and wheels `0.5.0` to `0.5.12` attached) and checked from the public
address: feed, install, update check and read. Receipt `runs/release-feed-check-r7-job.json`
(`passed`, exit `0`, `23.229` s, `git_dirty: false` at `01658ca`) and report
[release-feed-check-r7.json](release-feed-check-r7.json).

`v0.5.11` was published 2026-12-23 at
<https://github.com/sieradni/tetris-state-vision/releases/tag/v0.5.11> (tag from commit
`2fa4a1e`; `feed.json` and wheels `0.5.0` to `0.5.11` attached) and checked from the public
address: feed, install, update check and read. Receipt `runs/release-feed-check-r6-job.json`
(`passed`, exit `0`, `30.516` s, `git_dirty: false` at `2fa4a1e`) and report
[release-feed-check-r6.json](release-feed-check-r6.json).

`v0.5.10` was published 2026-12-22 at
<https://github.com/sieradni/tetris-state-vision/releases/tag/v0.5.10> (tag from commit
`9eb6041`; `feed.json` and wheels `0.5.0` to `0.5.10` attached) after `main` was pushed to
`origin` and checked from the public address. Receipt `runs/release-feed-check-r5-job.json`
(`passed`, exit `0`, `31.245` s, peak job commit `644,448,256` B under the declared
`4,096` MiB, `git_dirty: false` at `9eb6041`) and report
[release-feed-check-r5.json](release-feed-check-r5.json):

| fact | value |
|---|---|
| feed | `.../releases/latest/download/feed.json`, format `tetris-vision-feed`, lists `0.5.0` to `0.5.10` |
| wheel served | `tetris_state_vision-0.5.10-py3-none-any.whl`, `3,408,386` B, `sha256 d882f5c0...91d8d56`, the digest `feed.json` names |
| install | `uv pip install "tetris-state-vision[train] @ https://.../releases/download/v0.5.10/..."`, exit `0` |
| update | `update --feed <the https URL> --save --check`, exit `0`, `available 0.5.10`, `status up-to-date` |
| versions | `tool_version 0.5.10`, `api 1.0`, `document 1.4`, `state 1.1` |
| read | exit `0`, `needs_review`, run from the install |

`v0.5.6` was published 2026-12-20 at
<https://github.com/sieradni/tetris-state-vision/releases/tag/v0.5.6> (tag from commit
`c269b19`; `feed.json` and wheels `0.5.0` to `0.5.6` attached) and checked from the public
address. Receipt `runs/release-feed-check-r3-job.json` (`passed`, exit `0`, `38.639` s, peak
job commit `644,579,328` B under the declared `4,096` MiB, `git_dirty: false` at `c269b19`)
and report [release-feed-check-r3.json](release-feed-check-r3.json):

| fact | value |
|---|---|
| feed | `.../releases/latest/download/feed.json`, format `tetris-vision-feed`, lists `0.5.0` to `0.5.6` |
| wheel served | `tetris_state_vision-0.5.6-py3-none-any.whl`, `3,391,999` B, `sha256 b14e6cb5...bb5e79`, the digest `feed.json` names |
| install | `uv pip install "tetris-state-vision[train] @ https://.../releases/download/v0.5.6/..."`, exit `0` |
| update | `update --feed <the https URL> --save --check`, exit `0`, `available 0.5.6`, `status up-to-date` |
| versions | `tool_version 0.5.6`, `api 1.0`, `document 1.4`, `state 1.1` |
| read | exit `0`, `needs_review`, run from the install |

`v0.5.5` was published 2026-12-18 at
<https://github.com/sieradni/tetris-state-vision/releases/tag/v0.5.5> (tag from commit
`dfbf491`; `feed.json` and wheels `0.5.0` to `0.5.5` attached) and checked from the public
address. Receipt `runs/release-feed-check-r2-job.json` (`passed`, exit `0`, `33.363` s, peak
job commit `645,398,528` B under the declared `4,096` MiB, `git_dirty: false` at `dfbf491`)
and report [release-feed-check-r2.json](release-feed-check-r2.json):

| fact | value |
|---|---|
| feed | `.../releases/latest/download/feed.json`, format `tetris-vision-feed`, lists `0.5.0` to `0.5.5` |
| wheel served | `tetris_state_vision-0.5.5-py3-none-any.whl`, `3,388,311` B, `sha256 09565ede...73b91`, the digest `feed.json` names |
| install | `uv pip install "tetris-state-vision[train] @ https://.../releases/download/v0.5.5/..."`, exit `0` |
| update | `update --feed <the https URL> --save --check`, exit `0`, `available 0.5.5`, `status up-to-date` |
| versions | `tool_version 0.5.5`, `api 1.0`, `document 1.4`, `state 1.1` |
| read | exit `0`, `needs_review`, run from the install |

`v0.5.4` was published 2026-12-17 at
<https://github.com/sieradni/tetris-state-vision/releases/tag/v0.5.4> (tag commit
`2512315`; `feed.json` and wheels `0.5.0` to `0.5.4` attached), after the local feed
install proof at `b2ce65f` ([feed-install-r2.json](feed-install-r2.json), receipt
`runs/feed-install-r4-job.json`).

The first release checked from the real address was `v0.5.3` at
<https://github.com/sieradni/tetris-state-vision/releases/tag/v0.5.3>.
`scripts/verify_release_feed.py` reads it the way a user does: the public certificate with no
trust override, the feed at `.../latest/download/feed.json`, the wheel at its tagged URL, the
documented install, and the tool's own `update --check`.

Receipt `runs/release-feed-check-r1-job.json` (`passed`, exit `0`, `31.539` s, peak job
commit `602,697,728` B under the declared `4,096` MiB, `git_dirty: false` at `6d469db`) and
report [release-feed-check-r1.json](release-feed-check-r1.json):

| fact | value |
|---|---|
| feed | `.../releases/latest/download/feed.json`, format `tetris-vision-feed`, lists `0.5.0` to `0.5.3` |
| wheel served | `tetris_state_vision-0.5.3-py3-none-any.whl`, `3,326,591` B, `sha256 96a991e3...b85afd6`, the digest `feed.json` names |
| install | `uv pip install "tetris-state-vision[train] @ https://.../releases/download/v0.5.3/..."`, exit `0` |
| update | `update --feed <the https URL> --save --check`, exit `0`, `available 0.5.3`, `status up-to-date` |
| versions | `tool_version 0.5.3`, `api 1.0`, `document 1.4`, `state 1.1` |
| read | exit `0`, `needs_review`, run from the install |

What this establishes: the published address serves the feed and the wheel with a certificate the
standard library trusts, the digest the feed states is the digest of the bytes served, and the two
documented commands give a working install that reports `up-to-date`. It does not exercise the
*apply* step on the public host, which needs a newer published release; the local TLS proof above
covers that step.

## 10. Reproducing this page

The release check, the manifest and the version command are code, not prose:

```powershell
.venv/Scripts/python.exe scripts/release.py check
.venv/Scripts/python.exe scripts/release.py manifest
.venv/Scripts/python.exe -m tetris_vision version
```

Their contracts are `tests/test_release_contract.py` (versions agree, the API imports
without torch, the version command matches, the changelog and this page state the
current identifiers, the release check passes, the manifest hashes what it names) and
`tests/test_artifact_contract.py` (the wheel is the artifact, the entry point resolves,
the documented commands parse).
