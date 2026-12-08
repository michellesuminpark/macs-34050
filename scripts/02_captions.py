"""Step 2: download captions + metadata for every VERIFIED manifest row (no video).

Per video, into $KEYNOTE_DATA/captions/<event_id>/:
  <id>.info.json      title, upload date, duration, chapters, description, view/like counts
  <id>.en*.json3      captions with millisecond timestamps (auto-captions carry [Applause]/[Laughter])
  <id>.en*.vtt        same captions, human-readable
  <id>.live_chat.json live-chat replay, only with --live-chat and only if YouTube kept it

    python scripts/02_captions.py                 # all verified rows
    python scripts/02_captions.py --live-chat     # also live-chat replays (slow: pages through the chat)
    python scripts/02_captions.py --only nvda_gtc26_pregame nvda_gtc26
"""
import argparse
import sys

import yt_dlp

from common import DATA, YDL_BASE, is_blocked, read_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--live-chat", action="store_true")
ap.add_argument("--only", nargs="*")
args = ap.parse_args()

rows = [r for r in read_manifest() if r["video_id"].strip() and r["verified_by_student"].strip()]
if args.only:
    rows = [r for r in rows if r["event_id"] in args.only]
if not rows:
    sys.exit("No verified rows. Fill video_id and verified_by_student in the manifest first.")

langs = ["en", "en-US", "en-orig"] + (["live_chat"] if args.live_chat else [])
for r in rows:
    outdir = DATA / "captions" / r["event_id"]
    outdir.mkdir(parents=True, exist_ok=True)
    opts = dict(YDL_BASE,
                skip_download=True,
                writeinfojson=True,
                writesubtitles=True,
                writeautomaticsub=True,
                subtitleslangs=langs,
                subtitlesformat="json3/vtt/best",
                outtmpl=str(outdir / "%(id)s.%(ext)s"))
    print(f"[{r['event_id']}] {r['video_id']}", flush=True)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={r['video_id']}"])
        # A second, VTT copy is easier to read by eye.
        with yt_dlp.YoutubeDL(dict(opts, writeinfojson=False, subtitleslangs=["en", "en-orig"],
                                   subtitlesformat="vtt")) as ydl:
            ydl.download([f"https://www.youtube.com/watch?v={r['video_id']}"])
    except Exception as e:  # noqa: BLE001
        if is_blocked(e):
            sys.exit(f"YouTube blocked the request at {r['event_id']} ({e}). Stop here: no workarounds.")
        print(f"  failed: {e}", flush=True)
print(f"done. Files under {DATA / 'captions'}")
