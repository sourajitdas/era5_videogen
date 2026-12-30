#!/bin/bash -l
#SBATCH --job-name=ERA5NativeAE
#SBATCH --account=m5021_g
#SBATCH --qos=shared
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --signal=TERM@180
#SBATCH --output=/global/cfs/cdirs/m5021/sjdas/era5_videogen/logs/native_ae/pilot/%x_%j.out
#SBATCH --error=/global/cfs/cdirs/m5021/sjdas/era5_videogen/logs/native_ae/pilot/%x_%j.err
set -euo pipefail
cd "${ERA5_VIDEOGEN_REPO_DIR:-/global/cfs/cdirs/m5021/sjdas/era5_videogen}"
bash scripts/run_native_ae_direct_nersc.sh "$@"
