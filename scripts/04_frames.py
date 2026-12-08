"""Step 4: extract frames from the downloaded videos (CPU job; run via midway/frames.sbatch).

One frame every --every seconds, scaled to 640 px wide, saved as
$KEYNOTE_DATA/frames/<event_id>/t<seconds>.jpg so every frame carries its timestamp.

    python scripts/04_frames.py --every 10
"""
import argparse
import subprocess
from pathlib import Path

from common import DATA

ap = argparse.ArgumentParser()
ap.add_argument("--every", type=int, default=10)
args = ap.parse_args()

for vid in sorted((DATA / "video").glob("*.mp4")):
    out = DATA / "frames" / vid.stem
    if out.exists() and any(out.iterdir()):
        print(f"[{vid.stem}] frames exist, skipping")
        continue
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "f%06d.jpg"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(vid),
                    "-vf", f"fps=1/{args.every},scale=640:-2", "-q:v", "4", str(tmp)], check=True)
    # Rename f000001.jpg -> t000000.jpg (seconds from start of the video).
    for f in sorted(out.glob("f*.jpg")):
        k = int(f.stem[1:]) - 1
        f.rename(out / f"t{k * args.every:06d}.jpg")
    print(f"[{vid.stem}] {len(list(out.glob('t*.jpg')))} frames")
