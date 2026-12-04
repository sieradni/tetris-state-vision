# Review console

A local web console for the read tool. Point it at an image, get the read the
tool wrote, see every slot it refused, record a correction for any of them, and
hand both files to another tool. It is not a screenshot capturer: there is no
screen grab, no hotkey and no capture pipeline here, and no accuracy claim
anywhere in it.

The reader is uncalibrated on every population this project may measure, so a read
is a **review request**, never a result. The console makes that visible instead of
hiding it: the stored document is exactly the tool's bytes, and a person's
corrections live in a separate file.

## Start it

From a checkout, with the project's own environment (no dependency install beyond
the project's own; reading needs the optional `[train]` extra, which installs CPU
PyTorch):

```powershell
.venv/Scripts/python.exe tools/viewer/server.py
```

One command, no other flag: the checkpoint defaults to the artifact the installation
carries and is chosen in the page (a checkpoint directory is the page's other choice),
and `--state-dir`, `--checkpoint` and `--port` remain optional. Then open
<http://127.0.0.1:8765/>. The console binds `127.0.0.1` only. The console reads
through the interpreter it is started with (or `--python`): if that interpreter has
an installed `tetris-state-vision`, the read and the generator use that installation
and the checkout's `src/` is not forced onto the child; a checkout-only interpreter
still gets `src/`. Options:

| flag | meaning |
|---|---|
| `--state-dir DIR` | where sessions, uploads and demos live (default `runs/viewer`) |
| `--checkpoint PATH` | `example` for the artifact the installation carries, or a checkpoint directory |
| `--port N` | loopback port (default `8765`; `0` asks the OS for a free one) |
| `--python PATH` | interpreter that runs the read and the generator (default this one) |
| `--child-pythonpath PATH` | extra `PYTHONPATH` for the child, e.g. a second installation |

The console page is three static files served by `http.server`; stdlib only, no
framework, no database, no accounts, no network access beyond loopback.

Without the `[train]` extra the console still starts and every read renders as the
documented `read-unavailable` state (`exit 8`) with the install instruction.

## What you can do with it

1. **Upload an image** (PNG or JPEG; stored by its sha256, byte for byte), point
   at a path, or press **Generate a synthetic demo image** to produce a synthetic
   client with the project's own generator and read it. A directory is read as one
   batch in one process, with one checkpoint load.
2. **Read** runs exactly `scripts/run_bounded.py … tetris_vision read …`, so the
   read has a kernel memory ceiling, a wall cap, a finite work count and a receipt
   under `<state-dir>/sessions/<id>/receipts/`.
3. **State** shows the board bottom-first (row 0 is the bottom row): unknown cells
   are hatched and never look like empty cells, hidden and cropped cells are
   dimmed, queue slots stay unknown, and `hold` distinguishes `unknown` from
   `absent`.
4. **Review** lists the rows the read refused. The rows come from the document's
   `review.unresolved` and the installed `REVIEW_TARGETS` / `REVIEW_DENOMINATORS`
   registry — never a hardcoded list — and the two are cross-checked; a change to
   the registry changes the rows. `board_cells` and `queue_reported_slots` count
   slots and never appear as rows.
5. **Export** gives both files by path and by download, plus the command that
   validates the pair.

A session is in the URL (`#session=<id>`), so a reload restores the read and the
review record from disk.

## The two files

Both are plain JSON, and they are never the same file.

`read.json` — the tool's document, schema `1.4`, stored exactly as
`tetris-vision read --out` wrote it. The console never rewrites, re-serializes or
repairs it, and it serves those bytes unchanged. Every later read of the same
image and checkpoint is a cache hit keyed on the image sha256s, `model_id`,
`tool_version` and `schema_version`, so clicking or typing never re-reads.

`review.json` — a person's review record, beside the read. It carries the read's
`document_sha256`, `model_id`, `tool_version`, `document_schema_version`,
`read_decision`, the image sha256s, and one entry per correction: `abstention`,
`write`, `slot`, `coordinates`, `value`, `source: "reviewer"` (plus `input` for a
batch). It carries `training_admissible: true` (or `false`, the person's opt-out),
and it has no accuracy score, no aggregate correctness figure and no field that
becomes one.

**A review record is the label channel.** It is one person's recording of the slots
this uncalibrated read refused, and when it says `training_admissible: true` it
supervises those slots alone ([AGENTS.md](../AGENTS.md) rule 1): never a corpus
label, never a benchmark answer and never an accuracy score, and no entry is ever
written into the read document. A comparison of a second read against the record is
a **review change**, never accuracy. `scripts/review_labels.py` binds each
admissible record to its read and emits the supervised rows; EXP-126 is the card.

Coordinates: board cells are `{row, column}` with row 0 the bottom row; queue
slots are `{index}`; a falling piece's cells are `[column, row]` pairs, the same
order the state's own `cells` field uses.

## Validate an exported pair

```powershell
.venv/Scripts/python.exe tools/viewer/review_record.py --read read.json --review review.json
```

It exits `0` for a valid pair, `1` for a malformed or tampered record (one line
per defect), and `2` where the installed package cannot supply the registry. It
recomputes the read's sha256, so a tampered read, a tampered binding, a moved
`model_id`, a record whose `training_admissible` is not a boolean, an entry that
names a counted slot, an entry for a cell the read already settled, or an unknown
field is refused — it never repairs a record. `tests/test_viewer_contract.py` covers the
same refusals.

## The ten outcomes

Every outcome is one legible state in the console, with the tool's own `detail`
shown when it has one. The reference table at the bottom of the page lists all ten
from the tool's registry.

| exit | reason | how to see it |
|---|---|---|
| `0` | `needs-review` | read any render |
| `1` | `internal-failure` | a read whose output path cannot be written |
| `2` | `input-invalid` | a path that does not exist |
| `3` | `no-board-pixels` | a fully transparent image |
| `4` | `solver-refused` | set **Solver hold** to `available` on a review request |
| `5` | `decode-failed` | a truncated PNG |
| `6` | `checkpoint-missing` | a checkpoint directory without `weights.pt` |
| `7` | `checkpoint-invalid` | a checkpoint whose `weights.pt` was replaced |
| `8` | `read-unavailable` | an installation without the `[train]` extra |
| `9` | `usage-invalid` | put an unknown flag in **Advanced read arguments** |

A batch shows one record per input, not one global error, and its own exit is the
least nonzero code present.

## Files

| path | role |
|---|---|
| `server.py` | the loopback server and its routes |
| `console.py` | the session engine, cache, worklist and payloads |
| `review_record.py` | the pure schema, validator, writer and command-line validator |
| `static/` | the page, three files, no framework |
| `tests/test_viewer_contract.py` | registry-derived rows, bindings and tamper refusals |

Session files under `--state-dir`: `sessions/<id>/request.json` (the cache key and
options), `read-<n>.json` (each retained read, never rewritten), `session.json`
(the console's own metadata, including each run's sha256), `review.json`,
`receipts/` and `logs/`; `uploads/<sha256>.<ext>`; `demos/demo-<seed>/`.

## What it does not do

No capture, no screenshot automation, no hotkey, no real-capture claim, no
accuracy score, no training data, no push, no deployment and no publishing. The
owner's `166` captures remain the answer **no**, and the real-capture path stays
closed.

## Scope of this release

Supported, and exercised from the page: the **Generate a synthetic demo image**
button, a typed image path or an upload, the reads they render, the **Review**
worklist and **Export** pair, and the validator - none of them needs a coordinate.
Also supported beside the console: the library import and analysis path, the read
tool, and the plan and workflow contracts.

Out of scope: **coordinate-click capture through an automated preview**. A board
cell's popover is opened by a pointer click in a browser you drive yourself, and a
reviewer records a value there; this checkout's preview reports the click and
delivers no event to the page, so that route is not exercised, not verified and
not promised for this release. It writes no entry here, and `review.json` holds the
entry written through the rendered control.
