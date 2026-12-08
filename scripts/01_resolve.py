"""Step 1: list candidate uploads for every manifest row that has no video_id yet.

Writes manifest/candidates.csv (metadata only: id, title, channel, duration, upload date).
The student then copies the right video_id into keynote_manifest.csv and fills verified_by_student.
Nothing is downloaded here.

    python scripts/01_resolve.py            # all rows without a video_id
    python scripts/01_resolve.py --n 8      # candidates per row (default 6)
"""
import argparse
import csv
import sys

import yt_dlp

from common import MANIFEST, YDL_BASE, is_blocked, read_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=6)
args = ap.parse_args()

out_rows = []
flat = dict(YDL_BASE, extract_flat="in_playlist", skip_download=True)
full = dict(YDL_BASE, skip_download=True)
with yt_dlp.YoutubeDL(flat) as ydl_flat, yt_dlp.YoutubeDL(full) as ydl_full:
    for row in read_manifest():
        if row["video_id"].strip():
            continue
        q = row["search_query"]
        print(f"[{row['event_id']}] searching: {q}", flush=True)
        try:
            res = ydl_flat.extract_info(f"ytsearch{args.n}:{q}", download=False)
        except Exception as e:  # noqa: BLE001
            if is_blocked(e):
                sys.exit(f"YouTube blocked the request ({e}). Stop here: no workarounds. "
                         "Run this step from your laptop instead, or fill video_id by hand.")
            print(f"  search failed: {e}", flush=True)
            continue
        for rank, ent in enumerate(res.get("entries") or [], 1):
            vid = ent.get("id")
            # One cheap metadata call per candidate for the upload date and the exact channel.
            try:
                info = ydl_full.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
            except Exception as e:  # noqa: BLE001
                if is_blocked(e):
                    sys.exit(f"YouTube blocked the request ({e}). Stop here.")
                info = ent
            dur = info.get("duration") or 0
            ch = info.get("channel") or info.get("uploader") or ""
            out_rows.append({
                "event_id": row["event_id"],
                "rank": rank,
                "video_id": vid,
                "title": info.get("title", ""),
                "channel": ch,
                "channel_matches": str(row["official_channel"].lower() in ch.lower()),
                "upload_date": info.get("upload_date", ""),
                "date_expected": row["date_expected"],
                "duration_min": round(dur / 60, 1),
                "long_enough": str(dur >= 30 * 60),
                "was_live": str(info.get("was_live") or info.get("live_status") == "was_live"),
                "url": f"https://www.youtube.com/watch?v={vid}",
            })

dest = MANIFEST.parent / "candidates.csv"
with open(dest, "w", newline="") as f:
    cols = list(out_rows[0].keys()) if out_rows else ["event_id"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(out_rows)
print(f"wrote {len(out_rows)} candidates to {dest}")
print("Next: pick one video_id per event (official channel, full length), paste it into "
      "keynote_manifest.csv, and put your initials + date in verified_by_student.")
