#!/bin/bash
#SBATCH --job-name=sdoml_v1_aia4500
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%A_%a.log
#SBATCH --array=0-103%8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --partition=short

# SDOML v1 AIA 4500 A from the Stanford Digital Repository; SDOMLv2 has no
# 4500. One array task per monthly tar: 104 files, 2010-05 ... 2018-12, ~64 GB
# (AIA_4500_201005.tar is an empty 45-byte archive upstream).
#
# Stanford serves ~3.5 MB/s per connection, so a ~0.6 GB month takes ~3 min.
# %8 keeps us to 8 connections, the most that was measured to scale linearly.
# Each file is checked against the MD5 in its PURL record before it is kept.
#
# v1 images carry no headers: time comes from the .npz filename
# (AIAYYYYMMDD_HHMM_4500.npz), geometry has to be computed from it later.
# The log directory must exist before sbatch: mkdir -p /scratch/habjan.e/solar_data/logs

source ~/miniconda3/etc/profile.d/conda.sh
conda activate solar_ws
PYTHON="$CONDA_PREFIX/bin/python"

"$PYTHON" /home/habjan.e/solar_challenge/solar_wind_pred/dataset/sdoml_download.py \
    v1 --product AIA_4500 --index "$SLURM_ARRAY_TASK_ID" --threads 1
