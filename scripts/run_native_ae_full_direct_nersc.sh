#!/bin/bash -l
# Native 32-frame full epochs. Invoke inside an allocated GPU job.
set -euo pipefail
REPO_DIR="${ERA5_VIDEOGEN_REPO_DIR:-/global/cfs/cdirs/m5021/sjdas/era5_videogen}"
cd "$REPO_DIR"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo 'Use a GPU allocation or submit_native_ae_full_nersc.sh.' >&2
  exit 2
fi
if [[ "${NATIVE_AE_BATCH_LOG:-0}" != 1 ]]; then
  LOG_DIR="$REPO_DIR/logs/native_ae/full32_dj/direct"
  mkdir -p "$LOG_DIR"
  LOG_TAG="${SLURM_JOB_ID}_$(date +%Y%m%d_%H%M%S)_$$"
  exec > >(tee "$LOG_DIR/$LOG_TAG.out") 2> >(tee "$LOG_DIR/$LOG_TAG.err" >&2)
fi
module load conda
conda activate "${CONDA_ENV_NAME:-era5_env}"
export PYTHONPATH="$REPO_DIR/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --ntasks=1 --gpus-per-task=1 python scripts/train_native_ae_full.py \
  --data-root "${ERA5_FINE_ROOT:-/pscratch/sd/s/sjdaspsu/0.25deg_1_step_6hr_h5df_fix_bug}" "$@"
