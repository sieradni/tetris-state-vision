# The read tool: one image, one document, one review

**Status.** Release-facing tool surface, documented 2026-12-02 against the committed record. This page
states what `tetris-vision read` does, what its document contains, what its exit codes mean, and exactly
what its measurements do and do not buy. It changes no threshold, bar or frozen scope, and it makes no
real-capture claim: the owner answered the `166` captures **no** on 2026-12-02
([OWNER_ACTION_SHEET.md](OWNER_ACTION_SHEET.md) section 2).

## 1. What it is

One command, one image, one checkpoint, one deterministic pass. The command cannot return an accepted
state: the reader is uncalibrated on every population this project is allowed to measure, so every document
says `needs_review` or `unsupported` and counts the slots it refuses to fill. A consumer decides whether a
partial read is worth reviewing; the tool does not decide that for them.

The document is a plain JSON object with no binary payload, so it can be stored, diffed and re-read by a
solver or bot adapter without importing this package.

## 2. Running it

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
  timings comparable ([COMPUTE.md](COMPUTE.md) section 2).

Every launch that may exceed 30 s or that produces a number quoted anywhere goes through
`scripts/run_bounded.py` with a receipt, as above.

## 3. Batch mode: many images, one process

`read DIR` (or `read A.png B.png ...`) reads every input in one process with one checkpoint load and
writes one document.

- **Order.** Records are sorted by their resolved input path in POSIX form; the document states it under
  `inputs.order`, and creation order, directory enumeration order and the order the arguments were given in
  never decide it.
- **Expansion.** A directory is walked recursively for every `.png`, `.jpg` and `.jpeg` under it; every path
  is deduplicated by its resolved form. An argument that does not exist becomes a record with exit `2`, not
  an abort. The generator's output holds each sample's mask pages and montage beside its render, and a
  directory read returns them too, each as a record: point the command at the render paths when you want the
  renders alone.
- **One checkpoint load.** The artifact is loaded once and reused for every image; the per-image record's
  `runtime` covers the read, not the load.
- **One record per input**, each with `input`, `exit`, `reason`, `detail`, and — when the image was read —
  `decision`, `abstentions`, `solver`, `runtime` and `state`, exactly as the single-image document carries
  them.
- **Summary.** `summary.by_decision` (`needs_review`, `unsupported`), `summary.by_exit` (`0`, `2`, `3`, `4`),
  `summary.by_reason` (`needs-review`, `input-error`, `unsupported`, `solver-refused`), `summary.images`,
  `summary.failed`, `summary.wall_seconds`; `runtime` carries the wall time, the peak RSS, the per-image
  median and the summed read time.
- **The batch's own exit code aggregates and does not redefine.** It is `0` only when every record is `0`;
  otherwise it is the lowest code present (`2` before `3` before `4`). The per-image contract is unchanged.

A batch whose inputs contain no image at all is a refused request: exit `2`, message on standard error, no
document. The single-image path is unchanged: exit `0`/`3`/`4` with a document, exit `2` with none.

## 4. Exit codes

| code | meaning | document |
|---|---|---|
| `0` | a partial read that needs review | written |
| `3` | the image is `unsupported`: nothing readable in it | written |
| `4` | a solver conversion was requested and refused; every reason is listed | written |
| `2` | the request is unusable: missing image, undecodable image, incomplete or mismatched artifact | not written |

No code means "accepted", and no code means "accurate".

## 5. Hostile input is a documented outcome

Every row below was measured by `scripts/measure_read_batch.py` at `3f48097` and is recorded in
[read-tool-batch-r3.json](read-tool-batch-r3.json). `api` is the record's own code and reason; `command`
is what the single-image invocation returns; no row printed a traceback.

| row | construct | api exit / reason | command exit | document |
|---|---|---|---|---|
| truncated image | a PNG cut to 40 bytes | `2` / `input-error` | `2` | none |
| zero-byte file | empty `.png` | `2` / `input-error` | `2` | none |
| text with an image extension | `"not an image"` in `text.png` | `2` / `input-error` | `2` | none |
| oversized dimensions | a PNG header claiming `4000x4000` (16 MP) | `2` / `input-error`, `input ceiling` | `2` | none |
| unlocatable board | a fully transparent render | `3` / `unsupported` | `3` | one, `board: null` |
| unreadable path | `<file>.png/child.png` | `2` / `input-error` | `2` | none |
| directory where an image belongs | the tool's API given a directory | `2` / `input-error` | a directory is a batch root; an empty one exits `2` with none | none |
| checkpoint missing a part | artifact with `weights.pt` deleted | `2` / `input-error`, `incomplete` | `2` | none |
| checkpoint with a wrong part | `weights.pt` replaced | `2` / `input-error`, `checksum` | `2` | none |

In a batch the same rows become records and the run continues. The mixed measurement — one good render,
four malformed files and one unlocatable board in one directory — produced `6` records
(`by_exit {"0": 1, "2": 4, "3": 1, "4": 0}`), processed the good render, wrote the document and exited `2`
with no traceback.

## 6. The document

| field | contents |
|---|---|
| `tool`, `tool_version` | `tetris-state-vision`, the package version |
| `schema_version` | the state schema, `1.1` |
| `model_id` | the checkpoint's `weights_sha256`, so a document names its artifact |
| `decision` | `needs_review` or `unsupported`; never `accepted` |
| `abstentions` | `board_cells`, `unknown_board_cells`, `hidden_board_cells`, `untyped_occupied_cells`, `active_unknown`, `ghost_unknown`, `queue_visibility`, `queue_reported_slots`, `queue_unknown_slots`, `hold_status` |
| `solver` | `not_requested`, or `refused` with every reason, or `ready` with `hold_available` |
| `runtime` | `device`, `threads`, `latency_ms`, `peak_rss_bytes` (null where the platform has no counter), `image_size` |
| `state` | the image-supported state, bottom-first, with unknown occupancy left unknown |

An unknown is never turned into an empty cell, a hidden cell is never filled, and a guessed active piece
never deletes a locked block.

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

**What the number is.** One measurement of one local artifact on one machine, with its thread count beside
it. The artifact is not committed (the space policy keeps weights local), so this is a measurement of that
artifact on this hardware, not a benchmark any checkout can repeat byte for byte. It is not a budget and not
a promise: product latency and memory budgets are not agreed ([COMPUTE.md](COMPUTE.md) section 2,
[CORE_GOALS.md](CORE_GOALS.md) goal 7).

## 8. Batch against one process per image

`runs/read-tool-batch-r3.json` and its job receipt `runs/read-tool-batch-r3-job.json` (`passed`, exit `0`,
`208.048` s, peak job commit `911,261,696` B under the declared `2,048` MiB, `git_dirty: false` at
`3f48097`) measured the same `25` synthetic renders (`5` groups, seed `20261202`, `diverse` profile) two
ways, on this host's CPU with one thread:

| arm | images | wall | per image | peak memory |
|---|---|---|---|---|
| one process, one checkpoint load | `25` | `25.026` s | `985.412` ms median | `559,042,560` B process peak |
| one process per image (`tetris-vision read IMAGE`) | `25` | `137.406` s | `5.531` s median (`5.496` s mean) | `470,515,712` B max child, `422,092,800` B median child |

That is `5.491x` the wall time for the spawn arm, or `5,496.24` ms against `1,001.04` ms per image. The
arithmetic says where it goes: each spawn pays its interpreter start, its imports and its own checkpoint
load, which the in-process arm pays once. The batch arm peaks higher in memory (`559` MB against a `470` MB
child) because it holds one process for all `25` reads.

The command itself was measured over the same `25` renders in one invocation, rendering paths given as
arguments: `runs/read-tool-batch-cli-r2.json` (`25` records, every one `needs_review`, `46.2` s wall, `1,783.702` ms
per image median, peak RSS `533,078,016` B) under the passed receipt `runs/read-tool-batch-cli-r2-job.json` at
`fa666ea` (`232.028` s job, peak job commit `747,081,728` B, `git_dirty: false`). That wall time is larger than
the `25.026` s the in-process arm measured, so the figures carry run-to-run variance on this shared host; the
comparison against spawns is the same-hour pair above. Pointed at the generator's directory instead, the command
read `126` pages (renders, masks and the montage) in `228.442` s: `runs/read-tool-batch-cli-r1.json`, retained,
not cited.

Two attempts are retained. `runs/read-tool-batch-r1.json` measured `126` images because the arm walked every
`*.png` under the generator's output, which includes the mask pages (V-347); its figures (`124.929` s batch
against `649.515` s of spawns) are not cited. `runs/read-tool-batch-r2.json` measured the right `25` renders
but recorded two hostile rows through the API only.

**What the number is.** One measurement of one local artifact on one machine, with its thread count beside
it, on a declared synthetic population. It is not a benchmark, not a budget and not a promise: product
latency and memory budgets are not agreed ([COMPUTE.md](COMPUTE.md) section 2, [CORE_GOALS.md](CORE_GOALS.md)
goal 7).

## 9. What it does not claim

- No real-capture read and no real-domain number: the owner answered the `166` captures **no**.
- No accuracy claim. The declared gates (95% exact on the readable population, per-cell F1, geometry, the
  release gate) are unmet, and a document that says `needs_review` is not a score.
- No product frame, no coverage product, no calibration, no acceptance and no release number.
- No training labels, no cell annotation and no human labelling: the review record is not a benchmark.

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
abstention is counted, the same image and checkpoint return the same state, the solver lists every refusal,
an unusable request produces no document) and `tests/test_read_batch.py` (the order, the summary counts, the
aggregate exit code and every hostile row).
