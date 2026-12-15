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
and draw each document. Before the admitted panel reader was packaged it reported `0/15` queue slots and
`0/15` holds on the example artifact, because that artifact then had no head: every
slot was `unknown` ([queue-hold-proof-r1.json](queue-hold-proof-r1.json)). The shipped
artifact now carries the admitted panel reader measured in section 5; on the documented
dense demo the read returns four `observed` queue slots `T S L J` and the hold as
`absent` (measured 2026-12-15).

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

## 5. The measured panel read, and what it now reads

`src/tetris_vision/panelread.py` holds one trained card and measures the geometry with it.
The card names a single icon crop. The layout is measured by the same card: a candidate is
a declared queue flow, a declared icon size and an origin on a bounded grid beside the
read's own board lattice, and it is accepted only when it explains the strip in every
direction - every slot in its prefix answers with a piece, every box *between* two
neighbours answers "no piece", and the box one slot *past* the last icon answers "no
piece" too, because the strip ends where the panel does. That is what a lattice is, and it
is why a shifted strip cannot win: its slots clip icons and its gaps land on them, so its
own margin goes negative. Ranking then prefers uniform per-slot confidences - the weakest
slot's margin over the gaps and over the strip's own end - and only then the length, then
the origin nearest the generator's declared convention. A panel whose slots cannot be
placed is `unknown`, never an empty queue.

The card is fitted on the crops the search actually cuts, not only on true slots: half-icon
shifts on every side of every icon, the gap between two neighbours, the two boxes past the
last icon (the panel's fill and its bottom border, at the icon size and half an icon off on
each side), the panel's own outline, the side region's texture and the black frame. Without
those the card answered one piece class at about `0.99` on a clipped or textured crop, and
the search ranked a shifted strip first (seed `20261202` read ten `L`s at `0.991` while its
true seven-slot horizontal strip read perfectly at its own boxes). The two boxes past the
strip are what stopped a strip being read as one slot too long: the panel's bottom border
crossed the next slot box and the card named a piece there at `0.796`.

**Measured on the constructed scene** (queue `T I Z O S J L T I S O Z L J T`, 15 slots,
hold `Z`), read through `ImageParser` -> `decode_partial` -> `decode_components`, drawn by
`draw`:

| row | queue slots | hold | lattice |
|---|---|---|---|
| `clean` | `15/15`, all `observed` | `observed Z` | icon `8`, margin `0.9993`, gap `0.0004` |
| `no_grid` | `15/15`, all `observed` | `observed Z` | icon `8`, margin `0.9953`, gap `0.0046` |
| `independent_previews` | `15/15`, all `observed` | `observed Z` | icon `8`, margin `0.9993`, gap `0.0000` |

That is `3/3` families ([panel-proof-r5.json](panel-proof-r5.json)), whose `slots` list carries
exactly one row per constructed queue slot and whose `hold_slots` list carries the hold, each
with the expected piece and the piece this read decoded; the strip's own extent - fifteen slots
returned, no extra slot named, the end token seen - is a separate record labelled non-slot. The
admitted
artifact's own manifest declares the same three rows
(`src/tetris_vision/example-checkpoint/panel-reader/manifest.json` declares
`component_read: admitted`, `capacity: 16`). Every slot's confidence is `1.000` except two
at `0.999`, and the strip is read as exactly fifteen slots: no slot is added past the last
icon in any family.

**What the card was tested on beside that.** At the generator's own slot boxes it names
every piece: `7/7` on held-out seed `20261203` (`J J J O J S T`, confidences
`0.986`-`0.998`). It refuses `71/71` of the negative crops the search will cut
(`runs/probe-constructed.py`). On the fifteen held-out rows the read is `14/15` queues and
`6/15` holds exact ([panel-read-r26.json](panel-read-r26.json), a dirty-tree decision input
and not evidence of quality). The one queue miss is a scene with **no** queue at all, read
as three untyped slots: a false strip on an absent panel, which is the error the states
keep apart (`untyped`, not `empty`) but still an error. The queue mechanism is ahead of the
hold: the hold still uses a narrower search and shares the queue's icon size, so a frame
whose queue is not placed has no icon size to give the hold.

So `ImageParser.component_read` is `admitted` for the shipped checkpoint, and the queue and
the hold are read from the image. The document's six states are unchanged: a named slot is
`observed`, an unnameable one is `untyped`, an unplaced one is `unknown` or `cropped`, and
`draw` shows the same pieces in the same order.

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
quality. Section 5's `3/3` is a synthetic constructed scene, not a real screenshot: the
fifteen held-out rows are `14/15` and `6/15`, so no accuracy is claimed for the queue or the
hold on any population, and none is claimed for a real capture. The six-state contract, the decode, the draw and the panel reader's own contract
(`tests/test_panel_contract.py`) are the part of this page that is verified.
