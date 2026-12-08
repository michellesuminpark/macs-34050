"""Shared paths and helpers. Data that comes from YouTube lives on Midway scratch, never in git."""
import csv
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "manifest" / "keynote_manifest.csv"
# Raw downloads (captions, video, frames) go to scratch on Midway; override with KEYNOTE_DATA elsewhere.
DATA = Path(os.environ.get("KEYNOTE_DATA",
                           f"/scratch/midway3/{os.environ.get('USER', 'me')}/keynote_data"))

# Polite, no workarounds: no cookies, no proxies, no impersonation. If YouTube asks for a
# sign-in / bot check, the scripts stop and report instead of retrying.
YDL_BASE = {
    "quiet": True,
    "no_warnings": True,
    "sleep_interval_requests": 1,
    "sleep_interval": 3,
    "max_sleep_interval": 8,
    "retries": 3,
    "ignoreerrors": False,
}
BLOCK_MARKERS = ("Sign in to confirm", "not a bot", "HTTP Error 429")


def read_manifest():
    with open(MANIFEST, newline="") as f:
        return list(csv.DictReader(f))


def is_blocked(err):
    return any(m in str(err) for m in BLOCK_MARKERS)
