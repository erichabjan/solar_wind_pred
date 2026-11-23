#!/bin/bash
#SBATCH --job-name=ace_rnn_train
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%j.log
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH --mem=160G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8

# ACE-only temporal attention and LSTM, using the self-contained train_ace_rnn.py loop.
# Default runtime budget is 7.5 h, leaving 30 min for evaluation/checkpointing.
# W&B project: solar_wind_teacher; default run: ace_rnn_native_timse.
# Example: sbatch run_ace_model.slurm --run-name ace_rnn_native_timse_v1
# GPU smoke check: sbatch run_ace_model.slurm --smoke --no-wandb
# All arguments are forwarded; --resume accepts a single .msgpack checkpoint.
# The log directory must already exist before Slurm opens the output file.
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate solar_ws
PYTHON="$CONDA_PREFIX/bin/python"

# Use the environment's pip CUDA libraries, as in the working teacher launcher.
unset LD_LIBRARY_PATH
unset XLA_FLAGS
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export WANDB_DIR="${WANDB_DIR:-/scratch/habjan.e/solar_data/wandb}"
export WANDB_ENTITY="${WANDB_ENTITY:-erichabjan-northeastern-university}"
mkdir -p "$WANDB_DIR"

nvidia-smi
# run_ace_model.py verifies the JAX GPU backend before loading data or logging.
exec "$PYTHON" -u /home/habjan.e/solar_challenge/solar_wind_pred/ace_model/run_ace_model.py "$@"
