#!/bin/bash -l
# Invoke inside an active GPU allocation, not on a login node.
set -euo pipefail
module load conda
conda activate "${CONDA_ENV_NAME:-era5_env}"
cd "${ERA5_VIDEOGEN_REPO_DIR:-/global/cfs/cdirs/m5021/sjdas/era5_videogen}"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo 'Run inside a GPU allocation, or submit run_native_ae_slurm_nersc.sh.' >&2
  exit 2
fi
srun --ntasks=1 --gpus-per-task=1 python scripts/train_native_ae.py \
  --data-root "${ERA5_FINE_ROOT:-/pscratch/sd/s/sjdaspsu/0.25deg_1_step_6hr_h5df_fix_bug}" \
  "$@"
