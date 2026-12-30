#!/bin/bash -l
# One restartable segment of the native 32-frame AE experiment. No job array:
# segment dependencies serialize writers to the same experiment directory.
#SBATCH --time=48:00:00
#SBATCH -C gpu&hbm80g
#SBATCH --account=m5021_g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --mem=64G
#SBATCH --signal=USR1@1200
#SBATCH -J NativeAE32
#SBATCH --output=/global/cfs/cdirs/m5021/sjdas/era5_videogen/logs/native_ae/full32_dj/%x_%j.out
#SBATCH --error=/global/cfs/cdirs/m5021/sjdas/era5_videogen/logs/native_ae/full32_dj/%x_%j.err
set -euo pipefail
REPO_DIR="${ERA5_VIDEOGEN_REPO_DIR:-/global/cfs/cdirs/m5021/sjdas/era5_videogen}"
cd "$REPO_DIR"
# First positional argument is the experiment directory, followed by trainer options.
OUTPUT_DIR="${1:?Pass an output directory (or use submit_native_ae_full_nersc.sh)}"
shift
if [[ -f "$OUTPUT_DIR/TRAINING_COMPLETE.json" ]]; then
  echo "Experiment already completed: $OUTPUT_DIR"
  exit 0
fi
TRAIN_ARGS=(--output-dir "$OUTPUT_DIR" --max-session-seconds 169200)
if [[ -f "$OUTPUT_DIR/last.pt" || -f "$OUTPUT_DIR/previous.pt" ]]; then
  TRAIN_ARGS+=(--resume)
fi
export NATIVE_AE_BATCH_LOG=1
# Leave an hour before the 48-hour walltime for a slow step/checkpoint/validation.
bash scripts/run_native_ae_full_direct_nersc.sh \
  "${TRAIN_ARGS[@]}" "$@"
