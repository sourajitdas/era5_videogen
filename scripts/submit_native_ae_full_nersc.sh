#!/bin/bash -l
# Usage: bash scripts/submit_native_ae_full_nersc.sh SEGMENTS OUTPUT_DIR [trainer options]
# Later jobs run only after a successful predecessor, never after an OOM/error.
set -euo pipefail
REPO_DIR="${ERA5_VIDEOGEN_REPO_DIR:-/global/cfs/cdirs/m5021/sjdas/era5_videogen}"
cd "$REPO_DIR"
SEGMENTS="${1:-1}"
OUTPUT_DIR="${2:-outputs/native_ae/full32_dj}"
if [[ $# -ge 2 ]]; then shift 2; elif [[ $# -eq 1 ]]; then shift; fi
if [[ ! "$SEGMENTS" =~ ^[1-9][0-9]*$ || "$SEGMENTS" -gt 100 ]]; then
  echo 'SEGMENTS must be between 1 and 100.' >&2; exit 2
fi
LOG_DIR="$REPO_DIR/logs/native_ae/full32_dj"
# Slurm opens logs before running the batch shell: create directories now.
mkdir -p "$LOG_DIR"
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
SBATCH_ARGS=(--parsable --output="$LOG_DIR/%x_%j.out" --error="$LOG_DIR/%x_%j.err")
for ((segment=1; segment<=SEGMENTS; segment++)); do
  JOB_ID=$(sbatch "${SBATCH_ARGS[@]}" \
    scripts/run_native_ae_full_slurm_nersc.sh "$OUTPUT_DIR" "$@")
  JOB_ID="${JOB_ID%%;*}"
  echo "Submitted segment $segment: $JOB_ID"
  SBATCH_ARGS=(--parsable --output="$LOG_DIR/%x_%j.out" --error="$LOG_DIR/%x_%j.err" --dependency="afterok:$JOB_ID")
done
