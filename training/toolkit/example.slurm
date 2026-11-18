#!/usr/bin/env bash
# SITE-SPECIFIC TEMPLATE: this example works only if your university uses Slurm.
# Ask the administrator which partition/account/QOS and GPU resource syntax apply.
# Add those directives here before submitting. No partition or account is guessed.
# Examples to adapt ONLY if required locally:
#   #SBATCH --partition=YOUR_GPU_PARTITION
#   #SBATCH --account=YOUR_PROJECT_ACCOUNT
#   #SBATCH --qos=YOUR_GPU_QOS
# A site may require --gpus=1 or a GPU type instead of --gres=gpu:1 below.
# Submit from the transferred kit root, after setup and --check-only:
#   sbatch toolkit/example.slurm
# Review a successful smoke run first, then change --smoke to --output-name main.
# For PBS/LSF/other job managers, translate this file using local documentation.
#SBATCH --job-name=beatrice-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run this template through the university scheduler, not on a login node." >&2
  exit 2
fi
cd -- "${SLURM_SUBMIT_DIR:?Submit from the transferred kit root}"
if [[ ! -f toolkit/run_training.py || ! -x .venv-training/bin/python ]]; then
  echo "Submit from the kit root after running toolkit/setup_server.sh." >&2
  exit 2
fi
# Preserve the scheduler's CUDA_VISIBLE_DEVICES assignment. Never select all GPUs.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
srun --ntasks=1 .venv-training/bin/python -I toolkit/run_training.py --smoke
