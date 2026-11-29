# EXP-076 - refused before a receipt: no licensed candidate admits in this workspace

**Status.** Not opened. Both arms the record licensed are measured against this workspace and neither
can be run here inside the record's discipline: the P3 candidate has no admissible frame, and the
objective candidate needs a predicted quantity that does not exist yet, which means a frozen-source
revision pass across `60` committed evidence aggregates before any card may read it. The audit is
reproducible from the commands in section 6 and costs seconds; no fit, no gate and no read was run.

This document is the record of a refusal, not a negative result: no arm was measured, so nothing here
is evidence about reading, and the wall of EXP-075 stands untouched.

> **Amended 2026-11-27.** Section 3's price for the objective candidate is repriced by
> [REISSUE_REPRICING.md](REISSUE_REPRICING.md): the executable contract pins one live catalogue digest
> (`docs/catalogue-allowances.json`), and the two commits that moved `src/tetris_vision/model.py` and
> the training harness (`4fd8d9f`, EXP-079) paid one reasoned allowance entry and zero re-issues. The
> `60`-artifact pass is therefore not what the record enforces. Both refusals in this page stand as
> written; only the price of the second changes.

## 1. What the record licensed

EXP-075's closing statement (card, DIRECTION addendum twenty-nine, checkpoint) is explicit: the read
side is closed at this baseline, and the next card must bring **a new information source or a new
objective**. It named two candidates:

1. **P3** - the `166` unlabelled real captures, for unsupervised adaptation and plausibility review
   only (EXP-017 scope).
2. **A fit that changes what the model is trained to predict** - a new objective or target.

The instruction attached to the choice is equally explicit: take P3 only if those captures exist in
this workspace and the card is runnable without inventing data; otherwise take the other candidate;
and if neither is runnable, stop, document why and report it rather than inventing an experiment.

## 2. Candidate 1, P3: refused, no admissible frame

`data/real-pilot-drafts/manifest.jsonl` holds `167` lines: one header and `166` frames. Measured
against the file as committed:

| quantity | value |
| --- | --- |
| frames in the manifest | `166` |
| `permission.training: true` | `0` |
| `permission.evaluation: true` | `0` |
| `review.status: draft` | `166` |
| `population: unclassified` | `166` |
| frames with an annotation | `0` |
| group fields resolved (`session`, `ancestry`, `skin_family`, `renderer_family`) | `0` |

Two independent blockers, either of which is sufficient:

- **The pixels are not in this workspace.** The header's `image_root` is
  `C:\Users\micha\Code\tetrguide\data\raw_screenshots`, a neighbouring repository. `AGENTS.md` states
  that `tetrguide` is not a dependency of this project, so neither its data nor its tree may be used
  as an experiment input from here. What is committed here is the manifest: names, hashes and
  provenance fields, not images.
- **No frame is permitted and none has been reviewed.** Every entry carries
  `permission.training: false`, `permission.evaluation: false`, `review.status: draft` and
  `population: unclassified`. Even the EXP-017 scope - unsupervised adaptation and plausibility
  review - presumes a reviewed provenance and a decision about the frame's population; a draft entry
  with both permissions false is not an input under any scope. Setting those fields is the owner's
  provenance and plausibility review, not an agent action, and the rule that human effort stops at
  "could this board occur" means an agent cannot manufacture them. `permission.training` stays false
  under any grant that keeps `AGENTS.md` rule 1, which confines real captures to unsupervised adaptation
  and review; the grant this page asks for is therefore **adaptation-only** (section 7).

So P3 is blocked by the workspace and by permission, not by imagination. Copying the frames in, or
authorising their use in place, plus the owner's review of the `166` drafts, would unblock it; that is
a user decision, and nothing in this card anticipates its outcome.

## 3. Candidate 2, the objective fit: refused, the predicted quantity does not exist

The fit harness (`scripts/train_m2_stream.py`) is built from a frozen `legacy-m3` flag farm plus the
component, head and width levers. Every objective-defining lever it exposes already has a measured
verdict in this record:

| lever | flag | measured verdict |
| --- | --- | --- |
| placement-displacement supervision | `--occupancy-placed 1` | M4: `0.762448` AUC against control `0.822643` (`-0.060196`, interval clear of zero), declared `objective-class-fails` |
| boundary support-anchor geometry target | `--support-anchor-weight 1.0` | M3: a capacity lever on the geometry supervision, measured and refused |
| rebuilt occupancy head | `--head-hidden 64` | EXP-046: `0.667463` against `0.756720` (`-0.089257`), granted-lattice ceiling `0.683636` |
| component capacity | `--component-capacity 64` | EXP-041 `0.639409`; EXP-042 `0.663170` (native capture worth `+0.023761`) |
| trunk width | `--trunk-dimension` | EXP-043 `+0.019968` under the `0.020` floor; EXP-044 `0.756720`, `-0.105917` to the bar |
| occupancy class/factor/detail/deform/anchor family | `--occupancy-*` | the `legacy-m3` flag farm, frozen by `AGENTS.md`; no new `occupancy_*` flag is admissible |
| box extent, geometry-final-only, lattice | `--box-extent-weight`, `--geometry-final-only` | EXP-030, EXP-037, EXP-038, EXP-045 all refused |

What remains is a genuinely new predicted quantity - the per-column stack profile, or a tap that sees
the column below the cell, which M4's own conclusion names as the structural change the evidence
points to. That is not a flag: it is a new head or tap in `src/tetris_vision/model.py`, and that file
is a frozen execution source for this record's evidence. `60` of the `106` committed aggregates under
`docs/evidence/` cite it:

| group | artifacts |
| --- | --- |
| `m2-stream` | `17` |
| `m3-deciding` | `7` |
| `m3-identity` | `7` |
| `m3-fit` | `5` |
| `m3-power` | `5` |
| `type-head` | `4` |
| `m3-stream` | `3` |
| `accumulation-arm`, `conditional-pixel`, `m3-operating`, `m3-trunkwidth` | `2` each |
| `layer-generalization768`, `m3-compute`, `m3-percell`, others | `1` each |

The rule is that a change which moves a frozen source's digest re-issues that evidence as a new
revision with identical figures and repoints the contract; a new card may not inherit the old
digests. That is a re-issue pass over `60` artifacts in `14` groups, and it is its own task with its
own receipts. Bundling it into one card would either skip the re-issue - a provenance breach - or
leave this pass half-done, which is worse than not starting.

The one provenance-free edit is `src/tetris_vision/losses.py`: `0` of `106` aggregates cite it, so a
new loss term there moves no digest. But a loss term applied to the same head re-parameterises the
same prediction - a column-mean match, for instance, is already inside the BCE bias - so it adds no
information to the arm and cannot be registered as a new objective honestly. It would be a card
predicted to return zero by construction, which the cheapest-instrument rule refuses before a receipt
exists.

Cost of the fit that would follow the re-issue, for the record: a matched `240`-wide `1,024`-step
v4-native fit is `1,899.2` s (EXP-044's receipt), three snapshots at `--checkpoint-every 384` (V-279,
`122` MiB each), and a ghost gate of `660`-`765` s in this session. That price is not the blocker; the
missing predicted quantity is.

## 4. The seven answers, and which clause each candidate fails

| clause | P3 | objective fit |
| --- | --- | --- |
| mechanism | unsupervised adaptation on real frames (EXP-017 scope) - stated | new predicted quantity (stack profile or column tap) - stated |
| information | frames would add real capture statistics - stated | new head adds a new target - stated |
| generalization | the real population - but `unclassified` and unreviewed | held-out client split as everywhere else |
| population | **fails**: `0` admissible frames of `166` | `15` held-out boards, unchanged |
| kill criterion | **fails**: no arm to kill | available, but for an arm that cannot be built |
| cost | `0` s, blocked | `1,899.2` s fit plus gate, **after** a `60`-artifact re-issue |
| learning-path check | **fails**: data is outside the workspace and unpermitted | **fails**: requires a frozen-source revision pass this card cannot contain |

Neither proposal fills all seven answers, so both are refused where the rule refuses them - before a
receipt exists, not after a run.

## 5. What this does and does not change

- **Does not change the wall.** EXP-075's `26.417x` bound is untouched: it binds pointwise read-outs
  of the committed weights, and no fit was proposed or run.
- **Does not reopen the read side.** No card here reads the committed logs.
- **Does not touch the certified read.** `0/2,986` granted-frame boards, `28` of `28` exact, and the
  granted-frame dependency are outside this document's scope entirely.
- **Does not invent a third route.** The two candidates were the record's own; a third one would need
  its own licence, and this refusal is not a licence.
- **Does change one thing.** The line now pauses at two user-held decisions rather than at a missing
  experiment.

## 6. Commands

    .venv/Scripts/python.exe -X utf8 -c "import json; rows=[json.loads(l) for l in
      open('data/real-pilot-drafts/manifest.jsonl',encoding='utf-8') if l.strip()];
      f=rows[1:]; print(len(f), sum(1 for r in f if r['permission']['training']),
      sum(1 for r in f if r['review']['status']=='draft'), rows[0]['image_root'])"

    .venv/Scripts/python.exe -X utf8 -c "import glob; n=0
      for p in glob.glob('docs/evidence/*/result.json'):
          s=open(p,encoding='utf-8',errors='replace').read()
          n += 'model.py' in s
      print(n, len(glob.glob('docs/evidence/*/result.json')))"

## 7. What would unblock each

- **P3**: the owner reviews the `166` drafts for plausibility - "could this board occur", nothing more -
  grants **adaptation-only permission** (`permission.evaluation` plus an explicit adaptation-only grant),
  and either copies the frames into this workspace or authorises the reads in place. Adaptation-only is
  the only grant on offer: `AGENTS.md` rule 1 states "do not introduce a human-labelled dataset, scrape a
  labelled corpus, or treat the 166 real captures as training labels", and rule 2 states the review record
  is not a benchmark, so `permission.training: true` would require rewriting that rule first. This page
  does not ask for that. Then a card can be pre-registered for unsupervised adaptation with the standing
  visibility-contract instrument, since a new hidden-component label policy needs a paired-raster
  equivalence test.
- **Objective**: a re-issue pass over the `60` artifacts citing `src/tetris_vision/model.py` (new
  revisions with identical figures, contracts repointed), which frees the file for a new head or tap;
  then the card M4 named - per-column stack profile, or a tap that reads the column below the cell -
  at the matched `1,024`-step cost above.

Both are owner decisions or multi-pass tasks, not one card. That is why this one stops here.
