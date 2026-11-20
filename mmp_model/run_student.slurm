#!/bin/bash
#SBATCH --job-name=student_train
#SBATCH --output=/scratch/habjan.e/solar_data/logs/%x_%j.log
#SBATCH --time=8:00:00
#SBATCH --mem=160G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16

# Train the student (model/run_student.py). The image cache (~65 GB) is loaded into
# RAM, hence --mem; 8 loader threads assemble batches while the GPU trains.
# train() stops itself after TrainConfig.max_runtime_hours (7.7 h), evaluates and
# checkpoints to /scratch/habjan.e/solar_data/checkpoints/<run-name>_{latest,best}.
# Logs to wandb project solar_wind_student by default (run `wandb login` once on a login
# node beforehand); add --no-wandb to turn it off.

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate solar_ws
PYTHON="$CONDA_PREFIX/bin/python"

# jax[cuda12] brings its own CUDA 12.9 libraries (pip nvidia-* wheels). Do NOT load
# the cuda/12.3 module or put its lib64 on LD_LIBRARY_PATH: its older libnvJitLink
# shadows the wheels' and cuSPARSE fails to load, so JAX silently falls back to CPU.
unset LD_LIBRARY_PATH
unset XLA_FLAGS
export WANDB_DIR=/scratch/habjan.e/solar_data/wandb
mkdir -p "$WANDB_DIR"

nvidia-smi
# stop here rather than train for hours on CPU if JAX cannot see the GPU
"$PYTHON" -c "import jax; d = jax.devices(); print('JAX', jax.__version__, d); assert d[0].platform == 'gpu', 'JAX found no GPU'" || exit 1

: "${TEACHER_CHECKPOINT:?Set TEACHER_CHECKPOINT to a frozen teacher checkpoint prefix}"

# -u: unbuffered, so progress lines reach the log as they are printed
"$PYTHON" -u /home/habjan.e/solar_challenge/solar_wind_pred/model/run_student.py --teacher-checkpoint "$TEACHER_CHECKPOINT" --run-name student_v1 "$@"
