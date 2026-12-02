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

## 3. Exit codes

| code | meaning | document |
|---|---|---|
| `0` | a partial read that needs review | written |
| `3` | the image is `unsupported`: nothing readable in it | written |
| `4` | a solver conversion was requested and refused; every reason is listed | written |
| `2` | the request is unusable: missing image, undecodable image, incomplete or mismatched artifact | not written |

No code means "accepted", and no code means "accurate".

## 4. The document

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

## 5. The measurement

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

## 6. What it does not claim

- No real-capture read and no real-domain number: the owner answered the `166` captures **no**.
- No accuracy claim. The declared gates (95% exact on the readable population, per-cell F1, geometry, the
  release gate) are unmet, and a document that says `needs_review` is not a score.
- No product frame, no coverage product, no calibration, no acceptance and no release number.
- No training labels, no cell annotation and no human labelling: the review record is not a benchmark.

## 7. Reproducing this page

The figures are re-derived in the pass that publishes them, from the committed script and the receipt:

```powershell
python scripts/run_bounded.py --memory-mib 1536 --wall-seconds 600 --work-items 2 --threads 1 `
    --unpriced "<written reason>" --receipt runs/<new-name>.json -- `
    .venv/Scripts/python.exe -X utf8 scripts/measure_read_tool.py `
    --checkpoint runs/attempts/m20-two-path-gate/m20-two-path-control-r1/checkpoint `
    --image <new synthetic render> --repeats 3 --threads 1
```

The read tool's own contract is `tests/test_read_tool.py`: a document never says `accepted`, every
abstention is counted, the same image and checkpoint return the same state, the solver lists every refusal,
and an unusable request produces no document.
