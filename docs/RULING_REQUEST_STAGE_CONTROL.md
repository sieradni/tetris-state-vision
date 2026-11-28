# Ruling request - which control may authorize a fit-changing experiment, when the stage control is read-dependent

**Why this is a request and not an experiment.** EXP-103 was authorized on the condition that it reproduce the
stage control `34/446`. It read `42`, and
[the adjudication](EXP103_ADJUDICATION.md) shows why no refit can do better: the stage arm is the scored read
counted at the stage lattice, so it is a property of the reader, and every committed `34` since EXP-083 was the
same `192`-board read counted again. The enlarged fit measured `398` of `444` at
`0.000968` (`+83` against the committed decode's `315` at
`0.003502`) but under a control chosen after that number was known, so the record holds it
as `read103b-unadmitted`. Only the owner can say which control authorizes the next enlargement.

Counting rule used for every option: `3` views per training group, `200` cells per board at the granted lattice,
`158` features per cell, `float64`. Measured rates, from clean receipts only: features `0.1161` s/board
(`runs/exp103b-probe-job.json`, `24` boards), fit `0.3447` s/board
(`runs/exp103b-score-r1-job.json`, `1,535` boards), census construction and decode
`234.9` s (EXP-103's own pass). EXP-103 dropped exactly one incomplete-lattice view of
`1,536`; the option counts carry that one-drop rate forward and each option would re-derive its true count in
its own admission before scoring.

## Option A - keep the stage control as the mandate, and enlarge anyway

Not possible, and worth naming so it is not attempted: at `1,024` groups the fit population would be
`3,072` boards (`614,200` cells) with a reader fitted there, and the stage arm would
report whatever that reader makes of the stage lattice - some number other than `34`. **Cost: the experiment is
unrunnable as specified**, so the cost is zero and the enlargement question stays closed.

## Option B - authorize the protocol control (census construction) for read-changing arms

The control that cannot move: `446` census boards built, `444` reachable, `2` unsupported truths, asserted before
any arm is scored. Evidence it is a real control: it is the same construction EXP-083 through EXP-102b used, it
failed nothing in the enlarged pass, and it is the only admitted quantity in the record that does not depend on
which reader is fitted. Its weakness, stated plainly: it does not test the read at all, so a read that is
silently mis-wired would still pass it.

- **A.1 - `1,024` groups**: `3,072` declared boards / `614,200` cells; features
  `356.5` s + fit `1058.5` s + census `234.9` s =
  **`1649.9` s**, declared ceiling `1800` s, cache `740.4` MiB.
  Tests whether the curve is still climbing past `8.0x` at `16x` the committed read's boards.
- **A.2 - `2,048` groups**: `6,144` declared boards / `1,228,600` cells; features
  `713.2` s + fit `2117.4` s + census `234.9` s =
  **`3065.5` s**, declared ceiling `3300` s, cache `1481.0` MiB
  (`740.5` MiB in `float32`). At `32x` it is the largest population the retained-bytes ceiling
  allows without changing the feature dtype.

## Option C - name a frozen-read control that reproduces by construction

Refit the **committed** `192`-board read from `runs/exp094/cache/read.npz` inside every run and require its stage
arm to read `34` and its thresholded granted arm to read `301` of `446` before the enlarged read is scored. This
reproduces by construction (it is the same read those numbers came from), it exercises the census build, the
stage lattice, the feature path and the counts pipeline, and it is independent of the treatment. It does not
verify the enlarged reader's own wiring - nothing can, without a second fit - but it does make the protocol
failure loud.

- Cost: the committed read's refit is `70` s in EXP-102's own measurement, and one extra census stage pass is
  `117.5` s, so the control adds roughly **`187` s**
  to a run. It can be added to either size in Option B without changing their ceilings materially.

## What each option costs the programme

- **Option A** closes the enlargement lever by specification. The measured gain stands unadmitted, and the
  per-cell gap (`0.000968` against `0.000871`) is left with no licensed lever.
- **Option B** licenses one more enlargement at a declared size. The measured `+83` boards at
  `512` groups is the prior; the question it answers is whether the per-cell error follows the board count down.
- **Option C** is compatible with B and is the cheapest of the three in compute (a few hundred seconds on top of
  a run). It converts the failure mode that voided EXP-103 into an automatic refusal.

No fit is launched under this request. The `166` captures (`0/166` admissible) and the product-frame ruling are
untouched, and nothing in this document changes the ruling those two await.
