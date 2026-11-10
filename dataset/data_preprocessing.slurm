#!/bin/bash
#SBATCH --job-name=prepare_images
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --partition=short

# CPU-only build: reads existing cache/images; publishes cache/preprocessed only
# after verification succeeds. Rerunning an interrupted build is safe.
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate solar_ws
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu

"$CONDA_PREFIX/bin/python" -u \
    /home/habjan.e/solar_challenge/solar_wind_pred/dataset/data_preprocessing.py \
    --chunk-size 128 --shard-size 8192 "$@"
