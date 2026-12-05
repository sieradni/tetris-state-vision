# The real-capture box convention

The owner recorded a `board` box, a `hold` box and a `queue` box on each of the `166` real
captures in a YOLO export, and on 2026-12-05 declared the group of every capture and approved
using the captures for training and evaluation. This page is the convention those boxes are
read under. It is the whole of what a box means in this programme.

## What a box is

A box is a rectangle in normalised source-image coordinates, `(cx, cy, w, h)`. The `board` box
bounds the `10 x 20` playfield, so it states the lattice exactly:

```
left   = (cx - w/2) * W        right  = (cx + w/2) * W
top    = (cy - h/2) * H        bottom = (cy + h/2) * H
origin = (left, bottom)        u = ((right-left)/10, 0)      v = (0, -(bottom-top)/20)
pitch  = w/10 horizontally, h/20 vertically, cells square
```

`origin` is the bottom-left cell boundary and `v` points toward upper rows, matching
`VisionState`'s bottom-first lattice.

**A box is lattice supervision and nothing else.** It never becomes an occupancy, an active, a
ghost, a queue or hold entry, a corpus label, a benchmark answer or a score. Each annotation
document this convention writes is a `VisionState` 1.1 record with all `200` cells `null`, every
layer `unknown`, an `unknown` queue and hold, `decision: needs_review`, `producer:
human-annotation` and `model_id: null` - so it cannot be mistaken for a board answer, and it is
impossible to train occupancy on it.

The client group of a capture is **declared by the owner** in the classification console
(`tools/classify/`, export `runs/classify/groups.json`), never inferred from pixels, and a
declared group is a grouping, not a label.

## Why the pitch is trusted

Two independent instruments agree with the boxes, so the boxes are the reference and the read's
own lattice is what a frame audit measures:

- **Aspect.** `10/20 = 0.5000`; the boxes' median `pitch_x : pitch_y` over all `166` is
  `0.5021`, a `0.43%` deviation, and the implied column count runs `9.61 .. 10.41`. A box drawn
  with one cell of padding on each side would read `12/22 = 0.545`; none does.
- **Row period.** The images' own vertical edge periodicity, measured inside each box
  (`|dI/dy|` averaged across the box, detrended, autocorrelated), equals `box height / 20` at a
  median ratio of `1.002` on a six-board probe (`19.96` rows implied). `fourtris` is the one
  group that reads long (`20.7` rows) and is flagged rather than silently absorbed.

A box is an axis-aligned rectangle, so it measures **origin and the two pitches and cannot
measure rotation**. A frame report over these boxes says "rotation: not measured", never
"rotation: zero".

## What the documents are

`data/real-pilot-drafts/annotations/<sample_id>.json`, one per capture, written by
`scripts/bind_real_captures.py` from the owner's export and grouping. The manifest records each
one as `annotation: "<sample_id>.json"` (relative to the header's `annotation_root`) with its
`annotation_sha256`, `groups.client_family` from the declared group, and
`permission.training`/`permission.evaluation` true with the scope in `permission.evidence`.
`review.status` stays `draft`: a draft cannot promote itself into reviewed ground truth, and
the corpus validator only parses an annotation for a reviewed row.

The corpus header's key set is exact, so the convention cannot live there; it lives here,
in the binder's module docstring, and in each row's `permission.evidence`.

## Re-binding

```powershell
.venv/Scripts/python.exe -X utf8 scripts/bind_real_captures.py --labels <YOLO export root> --report runs/real-bind.json
```

It refuses a capture with no declared group or no label file, and it runs
`scripts/corpus_tools.py`'s own audit over what it wrote, so a manifest that no longer passes
the corpus contract cannot be produced. `--check` reports without writing.
