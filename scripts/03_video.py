"""Step 3: download low-resolution video (360p) for frame analysis. Default: anchor rows only.

Into $KEYNOTE_DATA/video/<event_id>.mp4 (about 300-500 MB per 2-hour keynote). Never into git.

    python scripts/03_video.py                    # role starting with 'anchor', verified rows
    python scripts/03_video.py --all              # every verified row
"""
import argparse
import sys

import yt_dlp

from common import DATA, YDL_BASE, is_blocked, read_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--all", action="store_true")
ap.add_argument("--only", nargs="*")
args = ap.parse_args()

rows = [r for r in read_manifest() if r["video_id"].strip() and r["verified_by_student"].strip()]
if not args.all:
    rows = [r for r in rows if r["role"].startswith("anchor")]
if args.only:
    rows = [r for r in rows if r["event_id"] in args.only]

(DATA / "video").mkdir(parents=True, exist_ok=True)
for r in rows:
    dest = DATA / "video" / f"{r['event_id']}.mp4"
    if dest.exists():
        print(f"[{r['event_id']}] already there, skipping")
        continue
    # Format 18 = progressive 360p mp4 (no merge needed). Fallbacks need ffmpeg to merge.
    opts = dict(YDL_BASE, format="18/b[height<=360][ext=mp4]/bv*[height<=360]+ba/b",
                merge_output_format="mp4", outtmpl=str(dest))
    print(f"[{r['event_id']}] {r['video_id']}", flush=True)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={r['video_id']}"])
    except Exception as e:  # noqa: BLE001
        if is_blocked(e):
            sys.exit(f"YouTube blocked the request at {r['event_id']} ({e}). Stop: captions-only fallback.")
        print(f"  failed: {e}", flush=True)
