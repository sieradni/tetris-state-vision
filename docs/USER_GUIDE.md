# User guide: install, run and update the read tool

Status: **0.5.2, checked 2026-12-13.** The update path was checked end to end at
`0.5.2` in [update-proof-r1.json](update-proof-r1.json); the rest of this page was
checked at `0.5.1` on 2026-12-12 and is unchanged by that. This page is for a person who has never
seen this project. It says what the tool is, what it can and cannot do, how to
install it, how to run it, how to read its output, and how to update it.

It is not a research page and it makes no accuracy claim. The measurements it
quotes are in [READ_TOOL.md](READ_TOOL.md) section 12 and the release record is
in [RELEASES.md](RELEASES.md).

**What was checked for this page.** A new empty folder was made on **Windows**,
a new environment was installed from the feed in section 4 with the `0.5.1`
wheel, and every command below was run there with Python `3.13.5`. Section 13
lists the commands and what they printed. The **Linux** paths were not run, and
**macOS** was not tested; the text says so where it matters. A figure that comes
from the project's record instead of that run is marked as such.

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
| `tetris-vision generate` | writes synthetic board pictures, so you need no screenshot to start. Flags: `--output`, `--count`, `--seed`, `--profile`. |
| `tetris-vision read` | reads one image, or a folder of images, into one JSON document (section 6). |
| `tetris-vision draw` | draws a read document, or its state, as a PNG picture for a person (section 7). |
| `tetris-vision validate` | checks that a state JSON file follows the contract (section 7). |
| `tetris-vision evaluate` | scores predictions against a manifest. Flags: `--manifest` and `--predictions`, both required. Not run for this page. |
| `tetris-vision version` | prints the four version numbers (section 5). |
| `tetris-vision update` | finds a newer release in the feed and installs it into this environment; `--check` only reports (section 10). |
| `tetris_vision.api` | the stable Python interface for your own program (section 8). |

`tetris-vision --help` lists the commands, and `tetris-vision <command> --help`
lists that command's flags.

## 3. What it cannot do

- It reads the **queue** and the **hold** with the packaged model's admitted panel
  reader. The document marks each slot `observed`, `untyped`, `empty`, `absent`,
  `cropped` or `unknown`; a slot the read cannot name stays untyped or unknown, never
  an empty panel. On the documented dense demo it reads four `observed` queue slots
  (`T S L J`, `visibility: visible`, `start_observed` and `end_observed` true) and the
  hold as `absent`. No accuracy is claimed on any population
  ([QUEUE_HOLD_READ.md](QUEUE_HOLD_READ.md)).
- It cannot refuse a single board cell. It writes a value for every cell, so a
  wrong cell looks like a read cell.
- It reads **clean, unrotated screenshots** with a structural clean read: the
  board frame, locked cells (including floating cells and garbage), queue, hold,
  active piece and ghost. Rotated, blurred, low-resolution, cropped or heavily
  occluded images fall back to the packaged learned model, which is trained on
  synthetic images only. Clean-read results and limits are in
  [REAL_CLEAN_ACCURACY.md](REAL_CLEAN_ACCURACY.md) and
  [REAL_CLEAN_INDEPENDENT_R2.md](REAL_CLEAN_INDEPENDENT_R2.md).
- It does not claim accuracy. On `120` held-out synthetic boards the packaged
  learned model reads `0` exact boards, a per-cell F1 of `0.455638`, `0` of
  `480` queue slots and `0` holds settled
  ([READ_TOOL.md](READ_TOOL.md) section 12). Those are record figures, not
  re-measured for this page.
- It is not on PyPI, and its public text makes no claim. The wheel is built and
  proven locally and attached to
  [GitHub Releases](https://github.com/sieradni/tetris-state-vision/releases) when
  the owner publishes a release. You can install from that page (section 5) or
  from a copy of the feed folder.

## 4. What you need

- **Windows.** Tested. Every command in this page was run there.
- **Linux.** The same commands are expected to work. The `.venv/bin/python`
  lines in this page were **not run for this page**, so treat them as
  unverified.
- **macOS.** Not tested. No command in this page was run there.
- **Python 3.11 or newer.** The check for this page used Python `3.13.5`.
- **`uv`**, the installer tool: <https://docs.astral.sh/uv/getting-started/installation/>
- **The release.** The public GitHub Releases page, or a copy of `dist/feed/`
  from the owner. The page lists the wheel files and needs no other setup. The
  folder also holds `feed.json` and a `simple/` tree, and copies with a USB stick
  or a network share.

### Check that you have the right file

The current release is `0.5.2`. Its wheel is:

| fact | value |
|---|---|
| file | `tetris_state_vision-0.5.2-py3-none-any.whl` |
| size | `3,326,147` bytes |
| sha256 | `4cf990a2546036f5946de70aa63f63c8456255b3352b6edceee7f79f74133c1d` |

That size and digest belong to the wheel the update proof installed
([update-proof-r1.json](update-proof-r1.json)); a wheel you build yourself carries its own
build time, so compare the name and the version, and use the digest your feed states.

To compute the digest on Windows PowerShell:

```powershell
Get-FileHash tetris_state_vision-0.5.1-py3-none-any.whl -Algorithm SHA256
```

In Git Bash or on Linux:

```bash
sha256sum tetris_state_vision-0.5.1-py3-none-any.whl
```

The feed also carries `0.5.0`, so you can go back to it later (section 10).

## 5. Install

Open a terminal in a new, empty folder.

### From GitHub Releases

Open the [releases page](https://github.com/sieradni/tetris-state-vision/releases), copy
the current wheel's name from the newest release, and put it in the command. The part
before `@` is the package with the `[train]` extra; the part after it is the file's own
address.

```bash
uv venv .venv
uv pip install --python .venv/Scripts/python.exe "tetris-state-vision[train] @ https://github.com/sieradni/tetris-state-vision/releases/download/v0.5.3/tetris_state_vision-0.5.3-py3-none-any.whl"
```

Then save the feed once, so updates need no address again:

```bash
.venv/Scripts/tetris-vision.exe update --feed https://github.com/sieradni/tetris-state-vision/releases/latest/download --save
```

A public GitHub page needs no certificate and no proxy setting. Section 10 continues from
here.

### From a feed folder

In the commands below, replace
`C:/path/to/feed` with the full path of the folder that holds the wheel files
and `feed.json`. Keep the quotes.

```bash
uv venv .venv
uv pip install --python .venv/Scripts/python.exe --find-links "C:/path/to/feed" "tetris-state-vision[train]"
```

- `uv venv .venv` makes a private Python environment in a folder named `.venv`
  in your current folder. Use that folder as your working folder for the rest
  of this page.
- `--find-links` points at the folder with the `.whl` files, not at the wheel
  itself.
- On Linux the Python path is `.venv/bin/python` instead of
  `.venv/Scripts/python.exe`. Those Linux lines were not run for this page.

The feed also carries a PEP 503 index at `simple/`. Use it as an **extra** index, so
Pillow and PyTorch still come from PyPI:

```bash
uv pip install --python .venv/Scripts/python.exe --extra-index-url "file:///C:/path/to/feed/simple" "tetris-state-vision[train]"
```

Write `file:///` and then the full path with forward slashes. Do **not** give the simple
folder as the only index (`--index-url`). It lists this package alone, so the install
fails with `No solution found when resolving dependencies` and `pillow was not found in
the package registry`. I saw that failure on 2026-12-12; the `--extra-index-url` form
installed `0.5.1` with no warning.

`[train]` installs PyTorch, which `read` needs. The environment took `592` MB on
disk in the check for this page, and the first download can take several
minutes. Without `[train]`, the base install still generates, validates,
evaluates and reports versions, but `read` exits `8` with reason
`read-unavailable`.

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
- The folder it makes is named after the seed and the group, which is why the
  read command names `state-20261204-dense-diverse-clean`. Use `--seed
  20261202` for the command above to work as written.
- `read` reads one picture and writes `runs/read.json`.
- `--checkpoint example` uses the small model the wheel itself carries. You do
  not need a separate model file.
- `--out` writes the document to a file. Without `--out`, the document goes to
  the terminal.
- `--threads N` declares the CPU thread count, `1` to `32` according to
  `read --help`, and defaults to `1`. The default keeps
  timings comparable with the published figures. The project's record measured
  4 threads as `2.34x` faster per image than 1 ([READ_TOOL.md](READ_TOOL.md)
  section 7); that comparison was not re-run for this page.
- Starting Python and loading PyTorch takes most of the time. In the check for
  this page, the first read took `19.3` s in a fresh process, and the document
  reported `7.4` s of read time. A batch of `15` images then took `5.7` s in
  total (`2.7` s of reading). Peak memory was about `330` MB. Your machine will
  differ.

### Read a whole folder

Give `read` a folder, or several files:

```bash
.venv/Scripts/tetris-vision.exe read runs/demo --checkpoint example --out runs/batch.json
```

One document. One record per image. Records are sorted by path. If the folder
came from `generate`, it also holds mask pages and a montage; those are listed
under `inputs.excluded` with a reason and are never opened. On the demo folder
the document held `15` records and `summary.excluded` of `61`, and the command
exited `0`.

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

### See the state as a picture

The document can become a picture, so a person can look at the board without
reading JSON:

```bash
.venv/Scripts/tetris-vision.exe draw --input runs/read.json --out runs/board.png
```

Expected output:

```json
{"out": "runs/board.png", "size": [496, 708], "cell": 28}
```

The picture is a **diagram**, not a copy of your image. Each cell is the same
size, so the picture does not show where the board was in the image. What it
does show is what the read decided:

- a coloured cell is an occupied cell with a known type,
- a grey cell with `?` is occupied, but the type is unknown,
- a cell with dots is unknown, and a cell with a line is hidden or cropped,
- a white outline marks the falling piece, and a dashed outline marks where
  it will land,
- the `HOLD` and `NEXT` panels mark every slot the read left `unknown`.

The footer gives the decision, the state schema, the model and the number of
cells the read did not settle. `--cell` sets the cell size, from `8` to `64`.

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

On the demo image the read document holds `schema_version` `1.4`, the `state`
block's own `schema_version` `1.1`, `model_id`
`4fbe9115b3b7db6d33fa07879ce9689dc985a4188c9419de93d2fa57b395740c`, and `3`
rows in `review.unresolved`.

## 8. Use it from Python

Replace `board.png` with the path of your own image:

```python
from tetris_vision import api

info = api.version_info()
document = api.read("board.png", checkpoint="example")
for row in document["review"]["unresolved"]:
    print(row["slot"], row["write"], row["rule"])
```

| function | what it does |
|---|---|
| `api.read(image, *, checkpoint, solver_hold, threads)` | one path or PIL image in, one document out; `checkpoint` defaults to `"example"` |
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
| `2` | `input-invalid` | the request is unusable: a missing file, a folder given to the Python API, an image over the size ceiling |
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

There are two ways to update, and both read the same feed.

### Let the tool update itself

Tell the tool where the feed is, once:

```bash
.venv/Scripts/tetris-vision.exe update --feed "C:/path/to/feed" --save
```

Then, whenever you want the newest release:

```bash
.venv/Scripts/tetris-vision.exe update --check
.venv/Scripts/tetris-vision.exe update
```

- `update --check` reads the feed and prints your version, the newest version the feed
  lists, and that wheel's name, size and sha256. It changes nothing.
- `update` installs that wheel into this environment, then prints the version the
  environment holds now. It runs the same installer you would run by hand, so you need
  `uv` on the path (or the environment's own `pip`).
- `--save` writes the feed into a small configuration file, so you type it once:
  `%APPDATA%/tetris-vision/config.json` on Windows, or
  `$XDG_CONFIG_HOME/tetris-vision/config.json` (`~/.config/...` when that is unset) on
  Linux and macOS. Other keys in that file are kept.
- `--feed` also takes a `file://` or an `https://` URL, so the same command works against
  a web host. The address must end where `feed.json` is. On `https` the tool installs the
  wheel by its own URL, because a release page lists no folder. If you installed from
  GitHub Releases, this is the address to save:

  ```bash
  .venv/Scripts/tetris-vision.exe update --feed https://github.com/sieradni/tetris-state-vision/releases/latest/download --save
  ```
- An update leaves your images, your read documents and that configuration file exactly
  as they were. Only the files of the package inside the environment change.
- On Windows, `update` finishes just after it returns: Windows does not let a running
  program replace its own launcher. The command prints `"status": "scheduled"` and the
  path of `last-update.json`, and the next command shows the new version. `update --check`
  prints that record as `last_update` when it is there. On Linux and macOS the command
  finishes the install itself and prints `"status": "updated"`.

The first wheel that carries this command is `0.5.2`. If your install is older, use the
`uv` command below for that one step; after that, the tool updates itself. An install of
`0.5.2` or older also cannot update from a release page, because it asks the host for a
folder listing: install `0.5.3` once by URL (section 5) and the cycle works from there.

### Update with `uv`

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

A review record names the tool version that wrote it, and an install refuses a
record written by a different version. Keep the wheel that wrote a stored
record with the record.

This cycle was re-run on 2026-12-12 in one temporary folder with one new
environment on Windows:

| step | `version` | `generate` | `read` |
|---|---|---|---|
| install `0.5.0` | `0.5.0`, exit `0` | exit `0`, `15` images | exit `0`, document `tool_version 0.5.0`, `needs_review` |
| `--upgrade` to `0.5.1` | `0.5.1`, exit `0` | exit `0`, `15` images | exit `0`, document `tool_version 0.5.1`, `needs_review` |
| roll back to `0.5.0` | `0.5.0`, exit `0` | exit `0`, `15` images | exit `0`, document `tool_version 0.5.0`, `needs_review` |

Each `read` wrote `3` rows in `review.unresolved`. The earlier receipted halves
are [feed-install-r1.json](feed-install-r1.json) and
[feed-upgrade-r1.json](feed-upgrade-r1.json); [RELEASES.md](RELEASES.md)
section 8 records this run. The steps that cut a release are in
[RELEASES.md](RELEASES.md) section 5.

## 11. Troubleshooting

| what you see | what to do |
|---|---|
| `read` exits `8` | install with `[train]`; PyTorch is missing |
| `read` exits `6` or `7` | the packaged model is missing or damaged; install the same wheel again into a new environment (section 5) |
| `read` exits `2` | give a real image path; a folder is a batch root, and an empty folder has no image |
| `read` exits `3` | the picture has no board in it; try another image |
| `read` exits `5` | the file is not a usable image; check that it opens in a viewer |
| `read` exits `9` | check the flags; `read` needs `--checkpoint` |
| `validate` exits `2` on a read document | write out the `state` block first; `validate` reads a state (section 7) |
| the install fails to resolve the package | the feed path does not hold the `.whl` files; point `--find-links` at the folder with `feed.json` |
| `tetris-vision` is not found | use the full path `.venv/Scripts/tetris-vision.exe` |
| a read is slow | add `--threads 4`, or read a folder in one call instead of one process per image |
| the review console does not start | it lives in the source repository (`tools/viewer/`), not in the wheel |

`tetris-vision read --help` prints every flag and the exit-code table.

## 12. Honest limits

- **No accuracy promise.** The structural clean read covers clean, unrotated
  screenshots. Other images use the packaged learned model, a deterministic fit
  on synthetic images. Neither makes a release accuracy claim.
- **The learned fallback's measured numbers are low.** On `120` held-out
  synthetic boards: `0` exact boards, per-cell F1 `0.455638`, a piece type named
  on `40` of `1,004` occupied cells, and no queue slot or hold settled
  ([READ_TOOL.md](READ_TOOL.md) section 12).
- **The queue and hold are read, with no accuracy claim.** Their slots are in the
  document with their own states; a refused slot stays `untyped` or `unknown`, and a
  read never invents an empty panel. On the documented dense demo the packaged model
  reads `T S L J` as observed queue slots and the hold as absent.
- **No cell-level refusal.** A cell the read is unsure about is written as a
  value. The refusal worklist covers layers and slots, not single cells.
- **One host, one model.** The speed figures come from one machine and one
  local model. They are not a budget and not a promise.
- **No PyPI page and no claim.** Public text and product claims are the owner's
  decision. The wheels are attached to GitHub Releases; this guide ships with the
  repository and makes no accuracy promise.

If you find a difference between this page and what the tool does, the tool is
right: report the page.

## 13. How this page was checked

On Windows, in a new empty folder, with the wheel from `dist/feed`:

| step | what it printed | exit |
|---|---|---|
| `uv venv .venv` and the `uv pip install` line in section 5 | a `0.5.1` environment, `592` MB, Python `3.13.5` | `0` |
| `version` (section 5) | the JSON object shown there | `0` |
| `generate` (section 6) | `3` groups, `15` images, `generator_version` `0.5.1` | `0` |
| `read` with `--out` (section 6) | no text; `needs_review`, `3` review rows, schema `1.4` | `0` |
| `read` without `--out` | the document JSON on the terminal | `0` |
| `read runs/demo` (section 6) | no text; `15` records, `61` excluded | `0` |
| `validate` on the `state` block (section 7) | `{"valid": true, "schema_version": "1.1", "decision": "needs_review"}` | `0` |
| `read` on a text file named `.png` | `decode-failed` | `5` |
| `read` on a missing path | `input-invalid` | `2` |
| `read --checkpoint nowhere` | `checkpoint-missing` | `6` |
| `read` without `--checkpoint` | `usage-invalid` | `9` |
| `install` with `--extra-index-url` and the `simple/` tree (section 5) | `0.5.1` installed, `version` reported `0.5.1` | `0` |
| `update --feed <feed> --save --config <config> --check`, then `update --check` (section 10) | feed saved; `update-available` with the newer wheel's sha256 | `0` |
| `update` on Windows, then `version` (section 10) | `scheduled`, helper record `updated`, then `tool_version 0.5.3` | `0` |
| the same image, read again after the update (section 10) | document `tool_version 0.5.3`, `needs_review`, `3` rows; `config.json` and the earlier files unchanged | `0` |
| `install` with `--index-url` and the `simple/` tree only | `No solution found ... pillow was not found` | `1` |
| install `==0.5.0`, then `generate` + `read` (section 10) | version `0.5.0`; document `tool_version 0.5.0`, `needs_review` | `0` |
| `--upgrade` to `0.5.1`, then `generate` + `read` (section 10) | version `0.5.1`; document `tool_version 0.5.1`, `needs_review` | `0` |
| roll back to `==0.5.0`, then `generate` + `read` (section 10) | version `0.5.0`; document `tool_version 0.5.0`, `needs_review` | `0` |
| `draw` on the read document (section 7) | `{"out": ..., "size": [496, 708], "cell": 28}` | `0` |
| the Python API block (section 8) | the version object, then `needs_review` | `0` |
| `sha256sum` on the wheel (section 4) | the digest in section 4 | `0` |

Not run for this page: the Linux lines, macOS, `evaluate`, `--solver-hold`,
`--threads` other than `1`, the `2.34x` thread comparison, and the first
install at `0.5.1` with a round trip (the cycle began at `0.5.0`). The
`Get-FileHash` line was not run: the digest was checked with `sha256sum` in Git
Bash.
