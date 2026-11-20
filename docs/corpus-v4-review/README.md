# Corpus v4 client screenshot review

This directory contains one contact sheet per v4 client, grouped by split. Each sheet shows
four native-resolution corpus cases for that client, selected through the committed v4 sampler
with seed `20261119`. The captions record the UI family, archetype, piece style, ghost style,
effective cell size, canvas, decision, occlusion/type-unknown counts and occupied cells.

The 20 sheets are the visual companion to the measured reports in
`docs/corpus-v4-client-coverage.md` and `docs/corpus-v4-render-effects.md`. Every page uses the
same unmodified renderer as the corpus gate: the board, locked pieces, active floating piece,
active shadow, ghost (where the client declares one), panels, touch controls and stream chrome
are visible in the native frames. `effect-variants.png` shows the three sparse parameter variants
(`aberration`, `vignette` and `crop`) on their existing cases; they add no cases or clients.
`console_green_v4` declares `ghost="none"` and no hold panel, so those two elements are absent
there by design; its sheet still shows the board, perspective, active piece and shadow.

Two small training clients (`handheld_pocket_v4` and `handheld_dmg_v4`) use a `384` capture and
are intentionally the smallest sheets. They remain legible at native size.

Regenerate the pages (review-only, never a gate input):

```text
python scripts/run_bounded.py --memory-mib 1024 --wall-seconds 300 --work-items 120 \
  --receipt runs/corpus-preview-v4-rN-job.json -- \
  C:/path/to/venv/python.exe scripts/preview_corpus_v4.py \
  --output runs/corpus-preview-v4-rN --per-client 4
```

Copy the `training-*`, `development-*` and `audit-*` per-client pages plus `effect-variants.png`
(not the raw frames or split overview pages) into this directory. The committed coverage reports
link each page to its client and record the audit case count, component evidence and effect
dimension counts.
