# MACS 34050 Final Case Analysis: how NVIDIA stages AI (GTC keynotes 2023-2026)

Su Min Park, University of Chicago, Fall 2026. Replication materials for the written case analysis.
Status: working draft written Dec 7, 2026. Scripts 06a-06e are an exploratory pass that is being
consolidated into one relative-path pipeline; see "What is and is not reproducible" below.

## Question
How does Jensen Huang stage AI across five NVIDIA keynotes (GTC 2023, 2024, 2025, GTC D.C. 2025, GTC 2026),
and what figure of AI does each room get? All words are analyzed, not only talk about AI, because the event
frames itself. Origin: fieldnote 7 (GTC 2026 pregame). Comparison events: OpenAI, Meta, Microsoft, Anthropic keynotes.

## Data and provenance
- `manifest/keynote_manifest.csv`: the events, official YouTube channel, video ID, and why each was kept or dropped.
- `data/raw_transcripts/*.txt`: 12 transcripts copied by hand from the YouTube transcript panel of each official
  upload (no scraping, no cookies, no proxies, no bot-check workarounds). Caption quality differs by video
  (GTC 2023 and D.C. 2025 are cleaner; GTC 2024 and 2025 are raw auto-captions).
  Pre-game shows are excluded from counts (no speaker labels) and used only as hand-read examples.
- `data/segments/segments_all.csv`: transcripts split into ~45-second segments by `scripts/05_parse_segments.py`.
  Analysis keeps segments with >= 25 words (1,392 of 1,517; 697 are Huang's).
- `data/frames/frame_sample.csv`: 60 frame timestamps drawn by `scripts/07_sample_frames.py`
  (seed 34050; 12 random segments per Huang keynote; frame at segment midpoint).
  Screenshots go in `data/frames_raw/` (taken by hand from the official uploads; check with the instructor
  whether they may be committed).

## Scripts (run from the repo root, in this order)
1. `scripts/05_parse_segments.py`: raw transcripts to segments (`data/segments/segments_all.csv`).
2. `scripts/06_analysis.py`: the whole text analysis in one script, relative paths, no pickles. Writes `data/results/*.csv`
   (data audit, address rates with Wilson intervals, distinctive terms, TF-IDF + SVD(100) + KMeans(12) clusters with
   top terms and central examples, pacing, robustness: drop hardware clusters, trim first/last 5%) and
   `figures/fig_address.png`, `fig_distinctive_terms.png`, `fig_cluster_map.png`, `fig_cluster_shares.png`, `fig_pacing.png`.
3. `scripts/07_sample_frames.py`: seeded frame sample (`data/frames/frame_sample.csv`, seed 34050).
4. `scripts/08_frame_color_stats.py`: brightness/saturation of the hand-captured frames, plus contact sheets.
Frame codes: `data/frames/frame_codes_claude.csv` (coded from contact sheets) and `frame_blind_check_HAND.csv`
(25 frames re-coded by hand; codebook in `docs/frame_codebook.md`).
Earlier exploratory scripts (06a-06e, absolute paths) and figures are kept in `scripts/old_exploratory/` and `figures/old/`;
they are superseded and some of their numbers (cluster shares) differ from the current run. `scripts/01-04` belong to an
abandoned Midway download plan and are not used.

## What is and is not reproducible
- 06_analysis.py and 07 run as is with `pip install -r requirements.txt`; 08 needs the screenshots in `data/frames_raw/`.
- No sentence-embedding model was used (the model host was unreachable), so clustering uses TF-IDF + SVD.
- Caption quality differs: GTC 2024, GTC 2025 and Anthropic CwC 2025 are raw auto-captions without punctuation
  (see `data/results/data_audit.csv`).

## Setup
Python 3.10+; `pip install -r requirements.txt`.

## AI use
See `docs/AI_DISCLOSURE.md`. Citations draft: `docs/works_cited_draft.md`.
