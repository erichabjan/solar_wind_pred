#!/bin/bash
#SBATCH --job-name=sdoml_v2_eve
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --partition=short

# SDOMLv2 EVE MEGS-A: the whole sdomlv2_eve.zarr store (39 emission-line
# irradiances plus a Time array, 2010-05-01 ... 2014-05-26, when MEGS-A
# failed). Small and not split by year, so a single task.
# The log directory must exist before sbatch: mkdir -p /scratch/habjan.e/solar_data/logs

source ~/miniconda3/etc/profile.d/conda.sh
conda activate solar_ws
PYTHON="$CONDA_PREFIX/bin/python"

"$PYTHON" /home/habjan.e/solar_challenge/solar_wind_pred/dataset/sdoml_download.py \
    v2 --product EVE --threads 8
