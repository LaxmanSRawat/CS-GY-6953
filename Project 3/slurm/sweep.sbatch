#!/bin/bash
# Runs every planned experiment as an array job on NYU Torch, one GPU per run.
#
#   mkdir -p slurm-logs && sbatch slurm/sweep.sbatch
#
# Before the first use: set --account below to your own, and create the environment:
#   python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
# Run `python -m nedo_lc.sweep --list` to see what each index does. Finished runs are skipped.

#SBATCH --job-name=nedo-lc
#SBATCH --account=torch_pr_XXX_XXXXX
#SBATCH --array=0-32%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --time=02:00:00
#SBATCH --output=slurm-logs/%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
python -m nedo_lc.sweep --index "$SLURM_ARRAY_TASK_ID" --device cuda
