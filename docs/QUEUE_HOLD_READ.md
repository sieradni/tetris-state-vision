# The queue and the hold: what the document carries now

Status: **contract and decode, 2026-12-12.** The document now carries every panel slot
with an unambiguous state, and the read decodes it from a learned head when its artifact
has one. The packaged example artifact has no such head, and a head fitted on the shipped
generator does not name the panels at this budget. This page states both, with the runs.

## 1. Six slot states, and no state can pass for another

`Icon.status` in the state contract has six values. Only `observed` carries a piece, so a
caller cannot read a guess as an observation:

| status | meaning |
|---|---|
| `observed` | the read names the piece, above the head's declared confidence bar |
| `untyped` | a piece is there, and the read will not name it |
| `empty` | a slot that was looked at and holds nothing |
| `absent` | the panel is not in the image |
| `cropped` | the slot is cut by the frame |
| `unknown` | the read could not resolve the slot |

The queue keeps `visibility` (`visible`, `absent`, `cropped`, `unknown`), `start_observed`
and `end_observed`, and the order of its items; the hold keeps `empty` apart from `absent`
and `unknown`. Empty queue slots are refused at the contract level (`queue` items may not be
`empty`), so a queue item list is a list of *pieces or refusals* and never a padded grid.

`abstentions` gains `queue_untyped_slots`, and `review` lists it, so a slot with an unnamed
piece is in the worklist a person writes into. `slot_refused` treats `untyped` like
`unknown` and `cropped`: refused. An older document that carries no such key is read
without inventing a row.

The state schema stays `1.1` and the document schema `1.4`: this is an addition (a new
status value and a new count), and the project's version policy changes a version only
when a field is removed, renamed or changes meaning.

## 2. The decode

`tetris_vision.runtime.decode_components` turns the model's component head into a `Queue`
and an `Icon`:

- a panel the head calls `absent`, `cropped` or `unknown` is reported as that, with no items;
- each visible slot is `observed` only when the piece class reaches
  `COMPONENT_CONFIDENCE = 0.9`, and `untyped` below it;
- the hold uses the same bar and the same rule, so `empty`, `absent`, `unknown` and
  `untyped` stay apart;
- the queue's `end_observed` needs the head's own end-of-queue token, so a panel whose end
  is unseen is not given a length.

An artifact may name a slot only when its own manifest declares
`metadata.component_read: "admitted"`, which is written with a measured fit behind it. The
default is `uncalibrated`, and then the panels are `unknown`. Two cases therefore refuse the
panels: an artifact with `component_capacity: 0` has no head at all, and an artifact whose
head was never measured may not turn a logit into an observation. Both report an empty item
list with `visibility: unknown` and `hold_status: unknown` - a refusal, never an empty panel.

`tetris-vision draw` renders every one of these states: a named piece as its coloured icon,
an unnamed piece as a grey block with `?`, `empty`, `absent`, `cropped` and `unknown` as
words, so a person sees exactly what the document claims.

## 3. What the read can actually name, measured

`scripts/verify_panels.py` does the whole round trip: generate a demo whose `latent.json`
holds the scene's own queue and hold, read each render, compare the document slot by slot,
and draw each document. On the packaged example artifact it reports `0/15` queue slots and
`0/15` holds, because that artifact has no head: every slot is `unknown`
([queue-hold-proof-r1.json](queue-hold-proof-r1.json)).

`runs/panels-probe.py` fits the committed component head on the shipped generator's own
corpus and reads 15 held-out demo scenes, every appearance family
([queue-hold-probe-r1.json](queue-hold-probe-r1.json)):

| fit | queue slots | holds | note |
|---|---|---|---|
| `300` steps | `0/15` | `0/15` | every position reads the same class |
| `3,000` steps | `0/15` | `6/15` | still no queue; the hold begins to separate |

This reproduces the committed record rather than contradicting it: queue tokens `0/12` and
hold `0/15` on the `15`-board held-out population, queue `0/25` on the `28`-board certified
population ([FULLPARSE_RESULT.md](FULLPARSE_RESULT.md)), and queue exactness `0/216` on the
widened M3 population ([M3_WIDENED_DECIDING_POPULATION.md](M3_WIDENED_DECIDING_POPULATION.md)).
The failure mode is the one the record names: the head reads the most salient piece - often
the active piece - at every queue position.

## 4. Why the read does not fall back to a deterministic panel rule

[DIRECTION.md](DIRECTION.md) section 1: deterministic read-outs and decision rules "are
teachers and instruments, never the product". The frame-only panel instruments were measured
and refused on this repository's own bars: slot identity `1.000`/`0.609`/`0.000` across the
three held-out clients ([exp165-queue-panel.json](exp165-queue-panel.json)), hold identity
`1.000`/`0.658`/`0.000` ([exp164-panel-icon.json](exp164-panel-icon.json)), and frame-only
localisation `0.983` on one client and `0.000` on the other two
([exp166-panel-detection.json](exp166-panel-detection.json),
[exp167-outline-slots.json](exp167-outline-slots.json)). A slot naming that is right on one
client and wrong on another, with no way to know which, is exactly what this document's six
states exist to prevent.

## 5. The learned panel read, and what it measured

The lever this page named is built: `src/tetris_vision/panelread.py` is a dense,
position-free piece classifier over a dedicated panel crop, with a bounded fit
(`scripts/fit_panel_reader.py`). Two facts place the crop and neither is a colour rule:
the read's own predicted board lattice says where the board is, and the generator's
declared panel convention says the queue sits to the right of the board and the hold to
its left. The classifier shares one set of weights at every four-pixel token, so a piece
is named by its own pixels and not by where it sits, and the queue is the detections
ordered along the strip. `runtime.ImageParser` uses it when a `panel-reader/` artifact
beside the checkpoint declares `component_read: admitted`, and falls back to the joint
component head otherwise.

Measured on held-out seeds and the three fully visible appearance families
(`runs/panel-fit-r11.json`, a dirty-tree decision input and not evidence of quality):

| read | queue slots | holds | note |
|---|---|---|---|
| per-slot queries over the whole frame | `0/15` | `0/15` | every slot `unknown` |
| per-slot queries over a square crop (`r9`) | `0/15` | `0/15` | memorised the fitted layouts |
| dense classifier over an aspect-true crop (`r11`) | `3/15` | `5/15` | names pieces, misses slots |

The dense read does name pieces - `3/15` scenes had every queue slot right and `5/15` had
the hold right - so the design is the right one. It is not yet a proof: slots are missed,
several detections are under the `0.9` bar and become `untyped`, and one crop width has to
serve a vertical and a horizontal strip at once. No artifact carries a panel reader, so
the shipped read is unchanged: the packaged artifact still reports the queue and the hold
`unknown`, and `draw` still shows those refusals.

The next object is the same module with a learned panel box instead of a fixed side crop:
predict the strip's own rectangle and icon pitch, then classify each slot on that
rectangle. That removes the width compromise and the ordering rule at once. It is a
card-sized change to this module's input, not a new architecture.

## 6. Why the read does not fall back to a deterministic panel rule

Re-read on 2026-12-12. [DIRECTION.md](DIRECTION.md) line 35 states that "hand-designed
read-outs and decision rules are teachers and instruments, never the product", and the
synthetic-corpus rule in `AGENTS.md` allows such a stage to ship only "with a measured
cross-domain generalization result on the held-out client split that the learned baseline
does not have". The record already measured that result and it is absent: slot identity
`1.000`/`0.609`/`0.000` across the three held-out clients
([exp165-queue-panel.json](exp165-queue-panel.json)), hold identity
`1.000`/`0.658`/`0.000` ([exp164-panel-icon.json](exp164-panel-icon.json)), and frame-only
localisation `0.983` on one client and `0.000` on the other two
([exp166-panel-detection.json](exp166-panel-detection.json),
[exp167-outline-slots.json](exp167-outline-slots.json)). The constraint is therefore not
narrower than the page assumed: a deterministic panel reader is refused by the text and by
its own measurement, and a read that is right on one client and wrong on another with no
way to know which is what the six states exist to prevent.

## 7. What is not claimed

No accuracy number for the queue or the hold, on any population. No real-capture claim.
The probes in sections 3 and 5 ran on a dirty tree and are decision inputs, not evidence of
quality. The six-state contract, the decode, the draw and the panel reader's own contract
(`tests/test_panel_contract.py`) are the part of this page that is verified.
