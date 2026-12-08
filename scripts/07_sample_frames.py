"""07_sample_frames.py  --  seeded random sample of Huang segments for frame capture.

Why: frames are captured at randomly drawn transcript segments, not at moments we
found interesting, so that the image analysis is replicable and not cherry-picked.

Design: stratified by event (5 Huang keynotes), N_PER_EVENT segments each, drawn with
pandas .sample(random_state=SEED) from segments with >= MIN_WORDS words.
Frame time = midpoint of the segment (a snapshot; a segment lasts up to ~45 s).

Run from the repo root:  python scripts/07_sample_frames.py
Reads : data/segments/segments_all.csv, manifest/keynote_manifest.csv
Writes: data/frames/frame_sample.csv  (one row per frame to capture)
"""
from pathlib import Path
import pandas as pd

SEED = 34050          # fixed; change it and the whole sample changes
N_PER_EVENT = 12      # 5 events x 12 = 60 frames
MIN_WORDS = 25        # same filter as the text analysis
HUANG_EVENTS = ["nvda_gtc23", "nvda_gtc24", "nvda_gtc25", "nvda_gtcdc25", "nvda_gtc26"]

root = Path(__file__).resolve().parents[1]
seg = pd.read_csv(root / "data/segments/segments_all.csv")
man = pd.read_csv(root / "manifest/keynote_manifest.csv").set_index("event_id")

parts = []
for ev in HUANG_EVENTS:
    pool = seg[(seg.event_id == ev) & (seg.n_words >= MIN_WORDS)].sort_values("seg_id")
    pick = pool.sample(n=N_PER_EVENT, random_state=SEED).copy()
    pick["video_id"] = man.loc[ev, "video_id"]
    parts.append(pick.sort_values("t_start"))
out = pd.concat(parts, ignore_index=True)

out["frame_sec"] = ((out.t_start + out.t_end) / 2).astype(int)
hms = lambda s: f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"
out["video_time_hms"] = out.frame_sec.map(hms)
out["frame_id"] = [f"f{i + 1:02d}" for i in range(len(out))]
out["url"] = ("https://www.youtube.com/watch?v=" + out.video_id
              + "&t=" + out.frame_sec.astype(str) + "s")
out["filename"] = (out.frame_id + "_" + out.event_id + "_"
                   + out.frame_sec.map(lambda s: f"{s // 3600}{(s % 3600) // 60:02d}{s % 60:02d}")
                   + ".png")

cols = ["frame_id", "event_id", "seg_id", "video_time_hms", "frame_sec",
        "url", "filename", "n_words"]
(root / "data/frames").mkdir(parents=True, exist_ok=True)
out[cols].to_csv(root / "data/frames/frame_sample.csv", index=False)
print(out[cols].to_string(index=False))
