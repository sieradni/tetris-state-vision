# Real video evaluation data plan

Status: **first batch complete and label-audited, 2026-12-21; plan continues for later waves.** This page fixes the goal, scope and first execution steps for the varied-video data campaign. The frozen 20-video / 40-frame batch, its complete blind second-read audit, its eight adjudicated label corrections and its corrected clean baseline are reported in [REAL_VIDEO_VARIED_R1.md](REAL_VIDEO_VARIED_R1.md); the EXP-229 repo-local real-screenshot scorecard is reported in [REAL_SCREENSHOT_SCORECARD_R1.md](REAL_SCREENSHOT_SCORECARD_R1.md).

## Focused goal

Build a frozen, agent-read **real-video evaluation set** from varied public gameplay videos and public replay viewers.

The set must expose real-world capture variation: different clients, themes, HUD layouts, stream overlays, resolutions, aspect ratios, compression levels and recording setups. The first target is **20–30 videos, 2–3 frames per video, about 40–60 frames**.

This is a **second evaluation tier**. It does not replace clean, unrotated PNG screenshots, which remain the top-priority accuracy target. It does not become training data.

## Non-goals

- No model training on video frames.
- No public accuracy or release claim from this set without the normal evidence and owner release process.
- No replacement of the clean PNG gate.
- No bulk collection from private, logged-in or non-public pages.
- No parser-specific selection of frames to make the result look better.
- No per-frame parser fixes.

## Fixed data rules

- One source video is one group. All frames from one video stay in the same split.
- Expected labels come from vision agents reading the image. They never come from the parser or a replay log.
- Rows are bottom-first. Unknown is not empty. Locked occupancy, active and ghost remain separate.
- Clean frames, clear video frames and wild video frames are reported separately.
- Every frame records source URL, channel, upload date, format, resolution, bitrate, timestamp, source hash, frame hash, crop rectangle, occluded cells, reading notes and split.
- Raw videos stay outside the repository. Only selected PNG frames and their fixture metadata enter the benchmark.
- New evidence runs use `scripts/run_bounded.py` with a clean head and an exclusive receipt name.

## Source and tool route

### Tools on this host

- `yt-dlp` is not installed. Use a standalone executable under `C:/tmp/tools/` or a winget install; do not add it to the project `.venv`.
- `ffmpeg` and `ffprobe` 9.1 are installed.
- Chrome and Edge are installed; headless Chrome works.
- Node 24 and Deno are installed.
- Project `.venv` has Pillow and NumPy; it has no Playwright or OpenCV.

### YouTube and other video sites

Use `yt-dlp` for metadata discovery, then download short sections only for selected candidates. Use `ffmpeg` to extract exact frames. Do not use YouTube browser screenshots as the primary method.

1. Search with `yt-dlp` flat playlists across clients, themes, languages and layouts.
2. Store 60–100 candidates with URL, channel, duration, date, size and stratum.
3. Download a small preview or short sections; make a 4x4 contact sheet with `ffmpeg`; inspect it visually.
4. Select 20–30 videos with coverage across the strata.
5. Download 10–30 s sections or short files at up to 1080p without audio.
6. Extract 2–3 full-resolution PNG frames per video at active-play timestamps.
7. For side-by-side 1v1 frames, keep the full frame and extract left/right crops; record rectangles.

### Public replay viewers

Use headless Chrome or the Chrome DevTools protocol for public replay pages that have no downloadable file, such as Jstris replay pages. Set a fixed viewport, navigate to the replay time, and capture the page. Record the URL, viewport and replay state.

### Public screenshot pages

Download original image files directly where a page exposes them. Record the image URL, page URL, dimensions and hash. Do not use browser screenshots for static images.

## Sampling strata

| Stratum | Target videos |
|---|---:|
| TETR.IO desktop, default and custom themes | 6–8 |
| TETR.IO replay, stream overlay or side-by-side 1v1 | 4–6 |
| Jstris desktop, replay viewer or mobile | 4–6 |
| Other guideline clients in scope, single visible 10x20 board | 3–5 |
| Unusual capture: 720p, phone, windowed, zoom, event effects, absent hold/ghost | 4–6 |

Selection rules:

- At least 10 distinct channels/videos in the first test split.
- No single video contributes more than 10% of test frames.
- Prefer 1080p/60fps, but include lower-resolution and mobile recordings deliberately.
- Separate **clear video** (board fully visible, little or no overlay) from **wild video** (overlays, popups, heavy compression, webcam, phone capture).
- Do not tune the parser on blind test frames.

## First execution waves

### Wave 0: tool and smoke test

- Place or install `yt-dlp`.
- Verify version and YouTube metadata access.
- Download one 10-second section from a public gameplay video.
- Extract one 1080p-or-best PNG with `ffmpeg`.
- Verify dimensions, hash and visual readability.
- Record the exact command, log and receipt.

### Wave 1: candidate catalogue

- Two scouts search different client/layout/language groups.
- Build a 60–100 video candidate JSON/CSV.
- Generate contact sheets for candidates.
- Choose the first 20–30 videos by stratum coverage.

### Wave 2: frame extraction

- Download selected sections, extract 40–60 frames, compute hashes, write manifest.
- Inspect every frame; reject menus, transitions, hidden boards and duplicate moments.
- Freeze the source manifest and frame list before labels.

### Wave 3: labels and evaluation

- Vision readers label frames from enlarged board, hold and queue crops plus a grid overlay.
- Independent second read on test frames; adjudicate disagreements before freezing labels.
- Build the fixture JSON and image folder.
- Score the frozen parser once; record failure taxonomy and per-video counts.
- Fix only general parser causes on dev frames; run bounded evidence and regression checks.

## Acceptance and reporting

- Clean PNG test stays the primary gate: target 95% complete-state exact, with abstentions counted as failures.
- Clear video test is reported separately with exact-frame rate, board cell error, queue, hold, active, ghost and per-video results.
- Wild video test is diagnostic only.
- Every claim uses pre-registered populations and `tools/power_check.py` where a comparison is claimed.
- Record defects in `docs/BUG_LOG.md`; preserve all receipts and failed attempts.
