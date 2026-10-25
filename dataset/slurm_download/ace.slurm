#!/bin/bash
#SBATCH --job-name=ace_download
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%A_%a.log
#SBATCH --array=0-26%6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --partition=short

# Every ACE file on sohoftp (monthly 1h, all five instruments, from 2000-08;
# daily 1m/5m from 2001-08-07), one array task per year: task 0 = 2000 ...
# 26 = 2026. ~3 GB and ~37k small files in all. Raise the array's upper
# bound as years pass; tasks for future years exit immediately.
#
# %6 tasks x 4 threads keeps us to ~24 connections to NOAA's server.
# The current year's task also refreshes Caltech's ACE_GSE_position.txt,
# the spacecraft-location source named in the TIMSE spec.
#
# Rerunning re-fetches only files whose month/day ended within the last two
# days (still growing or liable to be reissued); everything else is skipped.
# The log directory must exist before sbatch: mkdir -p /scratch/habjan.e/solar_data/logs

YEAR=$((2000 + SLURM_ARRAY_TASK_ID))
EXTRA=""
if [ "$YEAR" -eq "$(date -u +%Y)" ]; then
    EXTRA="--position"
fi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate solar_ws
PYTHON="$CONDA_PREFIX/bin/python"

"$PYTHON" /home/habjan.e/solar_challenge/solar_wind_pred/dataset/ace_download.py \
    --year "$YEAR" --threads 4 $EXTRA
