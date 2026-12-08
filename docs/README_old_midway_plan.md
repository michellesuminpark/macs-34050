# MACS 34050 case analysis: how AI executives stage the future

Anchor case: the NVIDIA GTC 2026 keynote pregame (fieldnote 7), including Jensen Huang's cameo.
Comparison: NVIDIA GTC keynotes 2023-2026 (the same format over time) and one flagship keynote
per AI firm for 2025-2026 (different firms, the same format). Videos are chosen by event type,
not by how famous the CEO is, so differences in staging aren't just differences in celebrity.

## What's in git and what isn't
- In git: `manifest/` (the list of videos and the candidates found), `scripts/`, `midway/`, small derived tables.
- Not in git: captions, video and frames. They live on Midway scratch (`/scratch/midway3/$USER/keynote_data`).
- Collection rules: official channels only; no cookies, proxies or bot-check workarounds. If YouTube
  blocks the cluster, the scripts stop. Fall back to captions fetched from a laptop.

## Steps
| step | where | command | output |
|---|---|---|---|
| 0 setup (once) | Midway login node | `bash midway/setup_keynote.sh` | venv on scratch |
| 1 find videos | login node | `cd scripts && python 01_resolve.py` | `manifest/candidates.csv` |
| 1b check (you) | laptop | pick one video per event; paste `video_id`; initials in `verified_by_student` | updated manifest |
| 2 captions | login node | `python 02_captions.py` (add `--live-chat` for chat replays) | captions + metadata |
| 3 video | login node | `python 03_video.py` (anchor rows only, 360p) | mp4s on scratch |
| 4 frames | batch job | `sbatch midway/frames.sbatch` | one frame / 10 s |
| 5 analysis | later | not written yet: caption coding, [Applause] counts, frame tagging | |

Before every session on Midway: `module load python && source /scratch/midway3/$USER/venvs/keynote/bin/activate`

## Troubleshooting
- yt-dlp warns that no JavaScript runtime was found: newer yt-dlp needs one (Deno) for YouTube.
  Install Deno into scratch (`curl -fsSL https://deno.land/install.sh | DENO_INSTALL=/scratch/midway3/$USER/deno sh`,
  then add `/scratch/midway3/$USER/deno/bin` to PATH) and re-run.
- "Sign in to confirm you're not a bot" or HTTP 429: stop. Don't retry in a loop.
