#!/bin/bash
#SBATCH --job-name=preprocess_ace
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=08:00:00

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$HOME/miniconda3/envs/solar_ws/bin/python" -u \
    /home/habjan.e/solar_challenge/solar_wind_pred/data_preprocessing/ace_dataset_preprocess.py "$@"
