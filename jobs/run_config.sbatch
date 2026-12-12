#!/bin/bash
# Generic Slurm wrapper for this project. Submit FROM THE PROJECT ROOT:
#   sbatch --job-name=main_curve jobs/run_config.sbatch sweep --config configs/main_curve.toml
#   sbatch --job-name=mc --mem=4G --time=01:00:00 jobs/run_config.sbatch simulate --config configs/mc_selected.toml
# Everything after the script name is passed to `python -m allele_memory`.
#SBATCH --partition=submit
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the project root}"
if [[ ! -f pyproject.toml || ! -x .venv/bin/python ]]; then
  echo "ERROR: run sbatch from the project root (pyproject.toml and .venv/ must exist)" >&2
  exit 1
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "job ${SLURM_JOB_ID} on $(hostname), cpus=${SLURM_CPUS_PER_TASK:-1}, start $(date -Is)"
echo "command: python -m allele_memory $*"
/usr/bin/time -v .venv/bin/python -m allele_memory "$@" 2> >(tee -a "logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.time" >&2)
echo "end $(date -Is)"
