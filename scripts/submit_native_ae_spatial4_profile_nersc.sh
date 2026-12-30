#!/bin/bash -l
set -euo pipefail
REPO_DIR="${ERA5_VIDEOGEN_REPO_DIR:-/global/cfs/cdirs/m5021/sjdas/era5_videogen}"
cd "$REPO_DIR"
LOG_DIR="$REPO_DIR/logs/native_ae/spatial4_profile"
mkdir -p "$LOG_DIR"
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
sbatch --time="${NATIVE_AE_PROFILE_WALLTIME:-02:00:00}" \
  --output="$LOG_DIR/%x_%j.out" --error="$LOG_DIR/%x_%j.err" \
  scripts/run_native_ae_spatial4_profile_nersc.sh "$@"
