#!/bin/bash
#SBATCH --job-name=build_cache
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%A_%a.log
#SBATCH --array=0-171%24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=short

# Build the training cache in /scratch/habjan.e/solar_data/cache (see build_dataset.py).
#
# Task ids:   0-65   v2 AIA 171/193/211, HMI Bx/By/Bz: product = id // 11, year = 2010 + id % 11
#             66-169 v1 AIA 4500, one monthly tar each
#             170    EVE
#             171    ACE (1m/5m/1h grids + hourly position)
#
# A v2 task decodes one product-year (~40-85k images, 20-65 GB) into a
# (n, 64, 64) float32 array of 0.7-1.4 GB; the NaN scan of the same data took
# <10 min per task. Measured peak: 30 GB for AIA 193 2010 (47k frames, 6.5 min),
# mostly the parsed header JSON; the 85k-frame years need roughly twice that.
# ACE parses ~37k daily files into ~13M 1-min rows and needs the most memory.
# The whole cache comes to ~65 GB.
#
# Every output is written to a temp name and renamed, so a rerun of failed ids
# (`--array=<ids>`) is safe. Once all tasks finish, compute the normalisation
# constants and paste them into dataset/data_loader.py NORM:
#   $CONDA_PREFIX/bin/python dataset/build_dataset.py stats

source ~/miniconda3/etc/profile.d/conda.sh
conda activate solar_ws
# Absolute path: `conda activate` can leave the shared Anaconda ahead of the
# env in PATH, so a bare python3 may not be solar_ws.
PYTHON="$CONDA_PREFIX/bin/python"

"$PYTHON" /home/habjan.e/solar_challenge/solar_wind_pred/data_preprocessing/build_dataset.py \
    task --id "$SLURM_ARRAY_TASK_ID" --threads 4
