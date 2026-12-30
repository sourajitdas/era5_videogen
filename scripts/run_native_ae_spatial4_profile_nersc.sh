#!/bin/bash -l
# A single process partitions each window across the four GPUs on one node.
#SBATCH --time=02:00:00
#SBATCH -C gpu&hbm80g
#SBATCH --account=m5021_g
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=4
#SBATCH --mem=128G
#SBATCH -J NativeAESpatial4
#SBATCH --output=/global/cfs/cdirs/m5021/sjdas/era5_videogen/logs/native_ae/spatial4_profile/%x_%j.out
#SBATCH --error=/global/cfs/cdirs/m5021/sjdas/era5_videogen/logs/native_ae/spatial4_profile/%x_%j.err
set -euo pipefail
cd "${ERA5_VIDEOGEN_REPO_DIR:-/global/cfs/cdirs/m5021/sjdas/era5_videogen}"
module load conda
conda activate "${CONDA_ENV_NAME:-era5_env}"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --ntasks=1 --gpus-per-task=4 --gpu-bind=none python scripts/profile_native_ae_spatial4.py \
  --data-root "${ERA5_FINE_ROOT:-/pscratch/sd/s/sjdaspsu/0.25deg_1_step_6hr_h5df_fix_bug}" \
  --output-dir "outputs/native_ae/spatial4_profile_${SLURM_JOB_ID}" "$@"
