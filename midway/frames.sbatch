#!/bin/bash
# Step 4 (frames) as a batch job. Submit from the repo root:  sbatch midway/frames.sbatch
# Same account as the Week 2 embedding job: Midway-SSD has no SU budget. Never macss or pi-jevans.
#SBATCH --job-name=keynote-frames
#SBATCH --account=ssd-stu
#SBATCH --partition=ssd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=midway/logs/%x_%j.out
set -euo pipefail
module load python
command -v ffmpeg || module load ffmpeg
source "/scratch/midway3/$USER/venvs/keynote/bin/activate"
cd scripts
python 04_frames.py --every 10
du -sh "/scratch/midway3/$USER/keynote_data/frames"
