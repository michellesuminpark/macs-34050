"""08_frame_color_stats.py -- brightness / saturation of the captured frames + contact sheets.

Reads : data/frames/frame_sample.csv, data/frames_raw/*.png (screenshots taken by hand)
Writes: data/results/frame_color_stats.csv, data/frames/contact_sheets/<event>.jpg
Method: crop the 16:9 video area out of the full-screen screenshot (removes letterbox bars),
resize to 854x480, then compute mean luminance, mean HSV saturation, and the share of near-black pixels
(V < 0.15). NVIDIA-green share is NOT reported: backgrounds with plants or teal walls make it unreliable.
"""
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
fs = pd.read_csv(root / "data/frames/frame_sample.csv")
rows, thumbs = [], {}
for r in fs.itertuples():
    p = root / "data/frames_raw" / r.filename
    if not p.exists():
        continue
    im = Image.open(p).convert("RGB")
    w, h = im.size
    vh = int(round(w * 9 / 16)); top = max((h - vh) // 2, 0)
    v = im.crop((0, top, w, min(top + vh, h))).resize((854, 480))
    a = np.asarray(v).astype(float) / 255
    hsv = np.asarray(v.convert("HSV")).astype(float) / 255
    lum = (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).mean()
    rows.append(dict(frame_id=r.frame_id, event_id=r.event_id, mean_lum=round(lum, 3),
                     mean_sat=round(hsv[..., 1].mean(), 3), dark_share=round((hsv[..., 2] < 0.15).mean(), 3)))
    t = v.resize((640, 360)); ImageDraw.Draw(t).text((8, 8), r.frame_id, fill=(255, 255, 0))
    thumbs.setdefault(r.event_id, []).append(t)
out = pd.DataFrame(rows)
(root / "data/results").mkdir(exist_ok=True)
out.to_csv(root / "data/results/frame_color_stats.csv", index=False)
(root / "data/frames/contact_sheets").mkdir(parents=True, exist_ok=True)
for ev, ts in thumbs.items():
    sheet = Image.new("RGB", (640 * 3, 360 * 4), "white")
    for i, t in enumerate(ts):
        sheet.paste(t, ((i % 3) * 640, (i // 3) * 360))
    sheet.save(root / f"data/frames/contact_sheets/{ev}.jpg", quality=85)
print(out.groupby("event_id")[["mean_lum", "mean_sat", "dark_share"]].mean().round(3))
print(len(out), "frames")
