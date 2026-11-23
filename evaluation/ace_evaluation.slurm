#!/bin/bash
#SBATCH --job-name=ace_eval
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%j.log
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

set -euo pipefail

export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

exec "$HOME/miniconda3/envs/solar_ws/bin/python" -u \
    /home/habjan.e/solar_challenge/solar_wind_pred/evaluation/ace_evaluation.py "$@"
