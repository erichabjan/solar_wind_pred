#!/bin/bash
#SBATCH --job-name=sdoml_v2_aia211
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%A_%a.log
#SBATCH --array=0-10%4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --partition=short

# SDOMLv2 AIA 211 A from S3, one array task per year (task 0 = 2010 ... 10 = 2020).
#
# A task mirrors one year's array: ~5.5k chunk objects plus a ~250 MB .zattrs
# holding every image's FITS header, ~40-70 GB in all. One S3 stream measured
# ~52 MB/s, so 8 threads finish a year well inside the time limit even if
# the scratch filesystem is the bottleneck. %4 keeps this array to 32
# streams; the AIA and HMI arrays together stay under ~200.
#
# Reruns skip every object already on disk at the right size, so resubmitting
# the array (or `--array=<failed ids>`) only fills in what failed.
# The log directory must exist before sbatch: mkdir -p /scratch/habjan.e/solar_data/logs

YEAR=$((2010 + SLURM_ARRAY_TASK_ID))

source ~/miniconda3/etc/profile.d/conda.sh
conda activate solar_ws
# Absolute path: `conda activate` can leave the shared Anaconda ahead of the
# env in PATH, so a bare python3 may not be solar_ws.
PYTHON="$CONDA_PREFIX/bin/python"

"$PYTHON" /home/habjan.e/solar_challenge/solar_wind_pred/dataset/sdoml_download.py \
    v2 --product AIA_211 --year "$YEAR" --threads 8
