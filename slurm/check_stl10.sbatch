#!/usr/bin/env bash
#SBATCH --job-name=stl10-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00

set -euo pipefail

HPC_ENV_PREFIX="${HPC_ENV_PREFIX:?Imposta il percorso Conda in HPC_ENV_PREFIX}"
STL10_ROOT="${STL10_ROOT:?Imposta STL10_ROOT alla directory che contiene stl10_binary}"
cd "${SLURM_SUBMIT_DIR:?Invia il job con sbatch dalla radice della repository}"

exec "$HPC_ENV_PREFIX/bin/python" -u src/stl10_genai/check_data.py \
  --data-root "$STL10_ROOT" --device cuda
