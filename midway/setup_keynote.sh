#!/bin/bash
# Run ONCE on a Midway3 LOGIN node (login nodes have internet), from the repo root:
#   bash midway/setup_keynote.sh
# Everything goes on scratch (home is nearly full).
set -euo pipefail
SCRATCH="/scratch/midway3/$USER"
module load python
python --version
python -m venv "$SCRATCH/venvs/keynote"
source "$SCRATCH/venvs/keynote/bin/activate"
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir "yt-dlp[default]" pandas
mkdir -p "$SCRATCH/keynote_data"
# ffmpeg is needed for frames (step 4) and for merging some video formats.
command -v ffmpeg || module load ffmpeg || echo "WARNING: no ffmpeg found; try 'module avail ffmpeg'"
yt-dlp --version
echo "setup ok. Activate later with: source $SCRATCH/venvs/keynote/bin/activate"
