# User guide: install, run and update the read tool

Status: **0.5.1, checked 2026-12-12.** This page is for a person who has never
seen this project. It says what the tool is, what it can and cannot do, how to
install it, how to run it, how to read its output, and how to update it.

It is not a research page and it makes no accuracy claim. The measurements it
quotes are in [READ_TOOL.md](READ_TOOL.md) section 12 and the release record is
in [RELEASES.md](RELEASES.md).

## 1. What this is

`tetris-state-vision` is a Python package. It installs one command,
`tetris-vision`, and one importable module, `tetris_vision`.

You give the command a picture of a Tetris board. It gives you back a JSON
document that says:

- what it could read from the picture,
- the places where it could not decide,
- and a worklist of those places for a person to check.

**Every read is a review request.** The document says `needs_review` or
`unsupported`. It never says `accepted`. The model behind the read is not
validated, so the tool does not claim that a read is correct.

This is the tool you can try today. It is not a finished screenshot parser.

## 2. What it can do

| command | what it does |
|---|---|
| `tetris-vision generate` | writes synthetic board pictures, so you need no screenshot to start |
| `tetris-vision read` | reads one image, or a folder of images, into one JSON document |
| `tetris-vision validate` | checks that a state JSON file follows the contract |
| `tetris-vision evaluate` | scores a file of predictions against a manifest |
| `tetris-vision version` | prints the four version numbers |
| `tetris_vision.api` | the stable Python interface for your own program |

## 3. What it cannot do

- It does not read the **queue** or the **hold**. Those stay `unknown`.
- It cannot refuse a single board cell. It writes a value for every cell, so a
  wrong cell looks like a read cell.
- It does not read **real screenshots** from this project. The owner did not
  approve that image set. The packaged model is trained on synthetic images
  only.
- It does not claim accuracy. On the held-out test boards the packaged model
  gets `0` of `120` boards exactly right, with a per-cell F1 of
  `0.455638` and `0` of `480` queue slots and `0` holds settled
  ([READ_TOOL.md](READ_TOOL.md) section 12).
- It is not published. There is no PyPI page and no public download. The wheel
  is built and proven locally, and the guide tells you how to install it from a
  local folder.

## 4. What you need

- **Windows or Linux.** Windows is the tested system. Other systems are not
  tested.
- **Python 3.11 or newer.**
- **`uv`**, the installer tool: <https://docs.astral.sh/uv/getting-started/installation/>
- **The release folder.** Ask the project owner for a copy of `dist/feed/`.
  It holds the wheel files, a `simple/` tree and `feed.json`. It is a plain
  folder, so you can copy it with a USB stick or a network share.

### Check that you have the right file

The current release is `0.5.1`. Its wheel is:

| fact | value |
|---|---|
| file | `tetris_state_vision-0.5.1-py3-none-any.whl` |
| size | `2,637,718` bytes |
| sha256 | `aec01f7277f9c08988c8605a5f5ca009da17211a876d933dfd12e55b5430e826` |

To compute the digest on Windows:

```powershell
Get-FileHash tetris_state_vision-0.5.1-py3-none-any.whl -Algorithm SHA256
```

The feed also carries `0.5.0`, so you can go back to it later (section 10).

## 5. Install

Open a terminal in an empty folder. Keep the `feed` folder inside it, or write
its full path in the commands below.

```bash
uv venv .venv
uv pip install --python .venv/Scripts/python.exe --find-links "C:/path/to/feed" "tetris-state-vision[train]"
```

Use `--find-links` with the folder that holds the `.whl` files. On Linux the
Python path is `.venv/bin/python` instead of `.venv/Scripts/python.exe`.

`[train]` installs PyTorch, which `read` needs. The environment took `627` MB on
disk in the clean check for this page, and the first download can take several
minutes. Without `[train]`, the base install
still generates, validates, evaluates and reports versions, but `read` exits `8`
with reason `read-unavailable`.

To install one exact version, add it to the package name:

```bash
uv pip install --python .venv/Scripts/python.exe --find-links "C:/path/to/feed" "tetris-state-vision[train]==0.5.1"
```

### Check the install

```bash
.venv/Scripts/tetris-vision.exe version
```

Expected output:

```json
{"tool": "tetris-state-vision", "tool_version": "0.5.1", "api_version": "1.0", "document_schema": "1.4", "state_schema": "1.1"}
```

The four numbers move for different reasons: the tool version changes at every
release, and the other three change only when the interface or the document
format breaks. The policy is in [RELEASES.md](RELEASES.md) section 2.

## 6. First run

Two commands. The first writes synthetic pictures. The second reads one of
them.

```bash
.venv/Scripts/tetris-vision.exe generate --count 3 --seed 20261202 --output runs/demo
.venv/Scripts/tetris-vision.exe read runs/demo/state-20261204-dense-diverse-clean/image.png --checkpoint example --out runs/read.json
```

- `generate` writes 3 groups of 5 pictures: 15 images in all. Each group is one
  board under 5 appearances. It prints a JSON summary.
- `read` reads one picture and writes `runs/read.json`.
- `--checkpoint example` uses the small model the wheel itself carries. You do
  not need a separate model file.
- `--out` writes the document to a file. Without `--out`, the document goes to
  the terminal.
- `--threads 4` reads faster. The default of `1` keeps timings comparable with
  the published figures. On one measured host, 4 threads read the same pictures
  `2.34x` faster per image ([READ_TOOL.md](READ_TOOL.md) section 7).
- Most of the time goes to starting Python and loading PyTorch. On the test
  machine one read in a fresh process reported `9,159.7` ms, and a read of `15`
  images in one call took `9.8` s in total, of which `3.4` s was reading. Peak
  memory was about `330` MB. Your machine will differ.

### Read a whole folder

Give `read` a folder, or several files:

```bash
.venv/Scripts/tetris-vision.exe read runs/demo --checkpoint example --out runs/batch.json
```

One document. One record per image. Records are sorted by path. If the folder
came from `generate`, it also holds mask pages and a montage; those are listed
under `inputs.excluded` with a reason and are never opened. On the demo folder
the document holds `15` records, `summary.excluded` of `61`, and exit `0`.
The batch document has `records`, `summary`, `inputs` and `runtime` at the top
level; each record has the same fields as a single-image document.

## 7. Read the output document

The document is plain JSON. It has no image data inside, so you can store it
and read it later without this package.

| field | meaning |
|---|---|
| `tool`, `tool_version` | the program and its version |
| `schema_version` | the document format, `1.4` |
| `model_id` | the digest of the model that read the image |
| `decision` | `needs_review` or `unsupported`; never `accepted` |
| `reason`, `detail` | one stable word for the outcome, and prose |
| `state` | the board the read found, bottom row first, unknowns left unknown |
| `abstentions` | counts of what the read refused |
| `review` | `required` with one row per refused slot, or `unavailable` |
| `solver` | `not_requested`, or `refused` with every reason, or `ready` |
| `runtime` | device, thread count, latency, peak memory, image size |

Each row in `review.unresolved` names four things: `slot` (the state field),
`write` (where in it), `rule` (what value is allowed) and `abstention` (why the
read refused). Build your review screen from this list. Do not guess it.

A slot that is absent from `unresolved` is settled by the read.

### Work on one part of the document

The `state` block is itself a state document. `tetris-vision validate` reads
a state, not the whole read document, so write the block out first:

```bash
.venv/Scripts/python.exe -c "import json; d=json.load(open('runs/read.json')); json.dump(d['state'], open('runs/state.json', 'w'))"
.venv/Scripts/tetris-vision.exe validate runs/state.json
```

Expected output:

```json
{"valid": true, "schema_version": "1.1", "decision": "needs_review"}
```

On the demo image the read document holds `schema_version` `1.4`, `state`
`schema_version` `1.1`, `model_id`
`4fbe9115b3b7db6d33fa07879ce9689dc985a4188c9419de93d2fa57b395740c`, and `3`
rows in `review.unresolved`.

## 8. Use it from Python

```python
from tetris_vision import api

info = api.version_info()
document = api.read("board.png", checkpoint="example")
for row in document["review"]["unresolved"]:
    print(row["slot"], row["write"], row["rule"])
```

| function | what it does |
|---|---|
| `api.read(image, *, checkpoint, solver_hold, threads)` | one path or PIL image in, one document out |
| `api.read_many(inputs, ...)` | images or folders in one process, one batch document |
| `api.load(checkpoint)` | the parser handle, for repeated reads |
| `api.version_info()` | the four version numbers |
| `api.EXIT_CODES` | reason -> exit status, the same table the command uses |
| `api.ReadError` | raised for a bad request; carries `.reason` and `.detail` |

Importing `tetris_vision.api` does not load PyTorch, so a base install can read
the versions first. `read` needs `[train]`; without it the call raises
`api.ReadError` with reason `read-unavailable`.

There is a small runnable program in `examples/integration/read_board.py` in the
source repository.

## 9. Exit codes

A script should branch on the number, not on the text. `0` means "here is a
document to review". It does not mean "correct".

| exit | reason | meaning |
|---|---|---|
| `0` | `needs-review` | a board was read; the document needs review |
| `1` | `internal-failure` | an unexpected failure inside the command |
| `2` | `input-invalid` | the request is unusable: missing file, folder where an image belongs, too large |
| `3` | `no-board-pixels` | the image decoded, but no board was found in it |
| `4` | `solver-refused` | `--solver-hold` was given and the state cannot feed a solver; every reason is listed |
| `5` | `decode-failed` | the file is not a usable image: damaged, empty or not an image |
| `6` | `checkpoint-missing` | the model file is missing |
| `7` | `checkpoint-invalid` | the model file is damaged or its checksum does not match |
| `8` | `read-unavailable` | PyTorch is not installed, so no read can run |
| `9` | `usage-invalid` | the command line is wrong: unknown command, flag or value |

`3` outranks `4`: with no board there is nothing to convert. A batch exits `0`
only when every record is `0`; otherwise it exits with the least nonzero code,
and `1` wins over all others. The full table with examples of each cause is in
[READ_TOOL.md](READ_TOOL.md) section 4.

## 10. Upgrade and roll back

Put the new wheel in the same feed folder. Then upgrade the same environment:

```bash
uv pip install --upgrade --python .venv/Scripts/python.exe --find-links "C:/path/to/feed" "tetris-state-vision[train]"
.venv/Scripts/tetris-vision.exe version
```

Your program keeps working when `api_version` and `document_schema` stay the
same. An update that removes a function or a document field must change those
numbers, and [CHANGELOG.md](../CHANGELOG.md) says what changed.

To roll back, install the older wheel from the same feed:

```bash
uv pip install --python .venv/Scripts/python.exe --find-links "C:/path/to/feed" "tetris-state-vision[train]==0.5.0"
```

Keep the wheel that wrote a stored review record with the record. An older
install refuses a record written by a newer one.

This upgrade path is proven. One clean environment installed `0.5.0`, then
upgraded to `0.5.1`, and read a board and ran the review console round trip at
both versions: [feed-install-r1.json](feed-install-r1.json) and
[feed-upgrade-r1.json](feed-upgrade-r1.json). The steps that cut a release are
in [RELEASES.md](RELEASES.md) section 5.

## 11. Troubleshooting

| what you see | what to do |
|---|---|
| `read` exits `8` | install with `[train]`; PyTorch is missing |
| `read` exits `6` or `7` | the packaged model is missing or damaged; reinstall with `--force-reinstall` |
| `read` exits `2` | give a real image path; a folder is a batch root, and an empty folder has no image |
| `read` exits `3` | the picture has no board in it; try another image |
| `read` exits `5` | the file is not a usable image; check that it opens in a viewer |
| `read` exits `9` | check the flags; `read` needs `--checkpoint` |
| `validate` exits `2` on a read document | write out the `state` block first; `validate` reads a state (section 7) |
| `No solution found when resolving dependencies` | the feed path does not hold the `.whl` files; point `--find-links` at the folder with `feed.json` |
| `tetris-vision` is not found | use the full path `.venv/Scripts/tetris-vision.exe` |
| a read is slow | add `--threads 4`, or read a folder in one call instead of one process per image |
| the review console does not start | it lives in the source repository (`tools/viewer/`), not in the wheel |

`tetris-vision read --help` prints every flag and the exit-code table.

## 12. Honest limits

- **No accuracy promise.** The packaged model is a deterministic fit on
  synthetic images. It is not trained on real screenshots.
- **The measured numbers are low.** On `120` held-out synthetic boards: `0`
  exact boards, per-cell F1 `0.455638`, a piece type named on `40` of `1,004`
  occupied cells, and no queue slot or hold settled
  ([READ_TOOL.md](READ_TOOL.md) section 12).
- **The queue and hold stay unknown.** A read never guesses them.
- **No cell-level refusal.** A cell the read is unsure about is written as a
  value. The refusal worklist covers layers and slots, not single cells.
- **One host, one model.** The speed figures come from one machine and one
  local model. They are not a budget and not a promise.
- **No publishing.** Distribution, public text and product claims are the
  owner's decision. This guide ships with the repository, not with a release
  channel.

If you find a difference between this page and what the tool does, the tool is
right: report the page.
