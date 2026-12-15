# Where to improve: platforms, integration and the reverse direction

Status: **review of the core loop, 2026-12-12; queue/hold correction 2026-12-15.** This page states where the tool is
weak against the way it is meant to be used: a program or an LLM on any host calls
it to parse a board image into a standard document, and a person looks at a picture
of that document. It changes no measurement and makes no accuracy claim.

## 1. The core loop, as it stands

| step | surface | state |
|---|---|---|
| image -> document | `tetris-vision read`, `api.read`, `api.read_many` | shipped, every read is `needs_review` or `unsupported` |
| document -> picture | `tetris-vision draw`, `api.draw` | added in this pass (section 3) |
| document -> solver request | `tetris_vision.adapter.to_solver_input` | refuses every document the read writes today |
| document -> contract check | `tetris-vision validate` | shipped |

The standard output is the read document: a versioned JSON object with `state`,
`abstentions`, `review` and `solver`. It carries no image data, so a caller can store
it and pass it on without this package.

## 2. A real defect: the read could not import on macOS or Linux

`src/tetris_vision/tool.py` opened with `from ctypes import wintypes`. That module is
**Windows only** (Python's own documentation marks it as such), and `api.read` and
`tetris-vision read` both import `tool`. On macOS or Linux the import was the first
thing to run, so the read would fail before it read a pixel - not with a documented
reason, but with an `ImportError` that the reason registry would have to classify as
`internal-failure`.

The memory counter is the only part that needs Windows, so the import now sits inside
`_windows_peak_rss_bytes`, which returns `None` off Windows. `peak_rss_bytes` already
used `resource.getrusage` for Linux and macOS, with the `ru_maxrss` unit difference
between Darwin and Linux handled.

Checked: the module imports, the tests pass and a read runs on Windows (section 6).
**Not checked: the import on macOS or Linux.** No such host was available for this
pass, so the fix is reasoned from the standard library, not observed there.

## 3. The reverse direction is now a feature

There was no way to turn a document back into an image. `tetris_vision.render` draws a
latent `Scene` - the generator's own truth - so it cannot draw a document: a document
has no scene, no colours and no pixels, only cells, layers and refusals.

`tetris_vision.draw` (Pillow only, no `train` extra, no checkpoint) draws:

- the 10x20 board, bottom row first, as the state stores it;
- an occupied cell in its piece colour; an occupied cell with no type in grey with `?`;
- an unknown cell as dots, and a hidden or cropped cell as a diagonal line, so a
  refusal never looks like an empty cell;
- the falling piece with a white outline and the landing position dashed;
- the hold and the queue, marking every slot the read left `unknown`;
- one footer with the decision, the state schema, the producer, the model id and the
  count of refused cells.

`examples/state-draw.png` is the figure from the packaged example checkpoint on the
documented demo image: `61` untyped cells, `needs_review`, the falling piece at the
top of the board and its landing position below.

It is a **diagram, not a render of the source**. Cell size is fixed, the lattice is not
reproduced and no pixel in the output is a measurement of the input. That is a deliberate
choice: the tool cannot promise to redraw the board it could not fully read, and a
picture that hid the refusals would be a false claim.

## 4. Gaps that still limit the core use

Ordered by what a caller cannot do today. Each is a real limit, not a bug.

| # | gap | evidence | why it matters |
|---|---|---|---|
| 1 | closed: the queue and the hold are carried and read by the packaged model | measured 2026-12-15 with `tetris-vision read runs/integration-demo/state-20261204-dense-diverse-clean/image.png --checkpoint example`: `queue.visibility: visible`, `start_observed: true`, `end_observed: true`, 4 `observed` slots `T S L J`, and `hold.status: absent`; `decision: needs_review`, `model_id 4fbe9115...` (`QUEUE_HOLD_READ.md` section 5) | the panel read is a learned read on a synthetic population with no accuracy claim; a solver still needs calibrated occupancy and single-cell refusals |
| 2 | no per-cell confidence in the document | `runtime.cell_read` exposes logits for a measurement, but the document has only `abstentions` counts | a caller cannot tell a sure cell from a guess, so it must treat all 200 cells the same |
| 3 | no cell-level refusal | a visible cell is written `occupied` when its logit passes `0`; only hidden or cropped cells can be `None` | one wrong cell looks exactly like a read cell, and `review` cannot list it |
| 4 | no JSON Schema for the document | the format is described in prose (`READ_TOOL.md` section 6) and code | an LLM tool definition has to be written by hand, and can drift from the tool |
| 5 | no host matrix | the release was built and run on Windows only; docs use `Scripts/python.exe` and the bounded launcher refuses other systems | the stated use case is a Mac Studio; nobody has run the wheel there |
| 6 | the device is fixed to CPU | the document records `"device": "cpu"`; `ImageParser` calls `model.cpu()` | a Mac Studio has an accelerator the read does not use |
| 7 | two input formats only | `IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")` | a caller with WebP or BMP has to convert first |
| 8 | drawing is not in the reason table | `draw` reports `input-invalid` and `internal-failure` only | a caller cannot branch on a draw-specific outcome |

## 5. Recommended order

Gap 1 is closed by the shipped panel read measured in section 4: the packaged artifact
names the queue and the hold from the image. The remaining order is:

1. **Per-cell confidence and refusal** (gaps 2 and 3). One additive document field, one
   new abstention target, and the `review` worklist gains cells. This is what makes the
   read safe to hand to an LLM: the model can ask for a human instead of guessing.
2. **A host matrix** (gaps 5 and 6). Import, `version`, `generate`, `read`, `draw` and
   one batch on macOS and Linux, recorded as a receipt. Until then the platform claim
   stays "Windows tested, others unverified". Device selection follows from the same
   receipt.
3. **A JSON Schema file** (gap 4), generated from the code and checked by a test, so an
   LLM tool definition cannot drift.
4. **Smaller items**: more input formats (gap 7) and a draw-specific reason (gap 8)
   only when a caller asks for them.

## 6. What this pass changed, and how it was checked

| change | where |
|---|---|
| the Windows-only import moved into the Windows-only function | `src/tetris_vision/tool.py` |
| a state or a document becomes a PNG, Pillow only | `src/tetris_vision/draw.py` |
| `api.draw(document, *, cell, path)` | `src/tetris_vision/api.py`, `src/tetris_vision/__init__.py` |
| `tetris-vision draw --input --out --cell` | `src/tetris_vision/cli.py` |
| seven contract tests, including "a refusal does not look like an empty cell" | `tests/test_draw_contract.py` |
| the figure on the documented demo image | `examples/state-draw.png` |

Run on Windows with the checkout's `.venv`:

| step | result | exit |
|---|---|---|
| `python -m unittest tests.test_draw_contract` | `7` tests, `OK` | `0` |
| `tetris-vision generate --count 3 --seed 20261202` | `3` groups, `15` images | `0` |
| `tetris-vision read .../state-20261204-dense-diverse-clean/image.png --checkpoint example` | `needs_review`, `61` untyped cells, active piece `observed` | `0` |
| the same read's queue/hold blocks (2026-12-15) | queue `visible`, `4` `observed` slots `T S L J`, `start_observed`/`end_observed` `true`; hold `absent` | `0` |
| `tetris-vision draw --input read.json --out examples/state-draw.png` | `{"out": "...", "size": [496, 708], "cell": 28}` | `0` |
| `tetris-vision draw` on a missing input, and with `--cell 3` | `input-invalid` | `2` |

Not run for this page: anything on macOS or Linux, an accelerator device, and the
`[train]`-free install of `draw` (it imports Pillow only, and that was checked by
reading the imports, not by a base install on a second host). The queue and hold were
measured on 2026-12-15 as listed in section 6.
