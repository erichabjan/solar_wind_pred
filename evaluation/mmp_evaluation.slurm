#!/bin/bash
#SBATCH --job-name=mmp_eval
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%j.log
#SBATCH --time=1:00:00
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8

# Score <run>_best on the test split (evaluation/mmp_evaluation.py). ACE-only, so
# no image cache is loaded: ~1 GB of ACE arrays, then ~4.2k forecasts.
# Results: /scratch/habjan.e/solar_data/evaluation/<run>_best_<split>/

source ~/miniconda3/etc/profile.d/conda.sh
conda activate solar_ws
PYTHON="$CONDA_PREFIX/bin/python"

# jax[cuda12] brings its own CUDA libraries; the cuda module's would shadow them
unset LD_LIBRARY_PATH
unset XLA_FLAGS

nvidia-smi
"$PYTHON" -c "import jax; d = jax.devices(); print('JAX', jax.__version__, d); assert d[0].platform == 'gpu', 'JAX found no GPU'" || exit 1

"$PYTHON" -u /home/habjan.e/solar_challenge/solar_wind_pred/evaluation/mmp_evaluation.py \
    --run student_v1 --split test
