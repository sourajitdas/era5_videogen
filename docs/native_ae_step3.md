# Revised Step 3: native 0.25-degree video autoencoder

This supersedes the residual-downscaler training path as the main project
direction. It trains a new autoencoder from scratch using native fine ERA5
windows. It is preparation for diffusion/flow-model training in a later step;
this script does not train that generative prior.

## Model and grid

The new NativeAutoencoder subclasses DJ's plain Autoencoder3D. DJ's original
model, loader, trainer and config files remain unchanged. The pilot uses
69 channels, four consecutive six-hour frames, hidden channels [16,32,64,128],
one encoder residual block per level, a 32-channel latent, and gradient
checkpointing. It deliberately starts smaller than DJ's coarse-grid model.
Surface conditioning is not included in this first native pilot.

Input/output is (B,69,4,721,1440). No row is dropped and no input weather field
is interpolated to a different grid. Internally seven replicated latitude rows
make 728 rows for stride divisibility; decoder output is cropped back to the
original 721 rows before every loss/metric. Latent shape is (32,2,91,180).
Convolutions wrap longitude and replicate latitude/time boundaries. Decoder
upsampling inside the learned AE is part of the network, not the old output
interpolation baseline. Later latent/prior scripts must load NativeAutoencoder
with the checkpoint's geometry, not silently use the original model loader.

Four-frame windows and this bottleneck are a resource pilot, not an established
final architecture. Establish reconstruction quality and GPU throughput before
increasing temporal context or capacity. Final AE selection must suit the
trajectory length required by the future video prior.

## Data

Default root: /pscratch/sd/s/sjdaspsu/0.25deg_1_step_6hr_h5df_fix_bug.
Uses train (1979–2018) and val (2019) only; no test checkpoint selection.
Normalization comes from the root's normalize_mean.npz/normalize_std.npz. The
supplied archives must have been computed from training data only; finite
positive statistics are checked, but provenance cannot be inferred from NPZ
contents. The canonical variables are read from src/ae/config1.yaml.

static.h5 is excluded. Consecutive filename indices produce candidate windows,
and each loaded window must have ISO timestamps exactly six hours apart and
the correct filename year. Windows do not cross year boundaries. All variables
must have the native coordinate shape and finite normalized data. Training
windows are randomly sampled with replacement; fixed validation windows are
evenly distributed across 2019. Every resume checks coordinate/statistic hashes
and a filename/size/mtime manifest fingerprint for both splits.

There is no frame cache. Each four-frame example reads about 2 GB of source
HDF5 files, depending on file content/compression, and contains about 1.07 GiB
of normalized float32 weather data. Start with zero workers, batch size one,
BF16 and one 80-GB GPU. The 48-GB host request is not a GPU-memory limit.
Actual CUDA memory and speed must be measured on NERSC.

## Launch

Run from the repository root. Both paths use the same model and configuration:

```bash
# Inside an already allocated GPU job: one-step smoke (separate output).
bash scripts/run_native_ae_direct_nersc.sh \
  --output-dir outputs/native_ae/smoke \
  --epochs 1 --steps-per-epoch 1 --val-windows 1 --checkpoint-every 1

# Inside an allocated GPU job: interactive full pilot.
bash scripts/run_native_ae_direct_nersc.sh --output-dir outputs/native_ae/direct

# From a login node: full pilot in a fresh batch allocation.
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
sbatch scripts/run_native_ae_slurm_nersc.sh --output-dir outputs/native_ae/batch
```

The batch launcher requests 12 hours, one 80-GB GPU, 32 CPUs and 48-GB host RAM
under m5021_g/shared. This is a time budget, not a forecast of training duration.
The pilot default is 20 epochs of 128 optimizer steps; epochs are sampling
budgets, not complete passes through the archive. Use identical settings when
comparing direct and batch runs. Avoid launching both into one GPU allocation.
Separate allocations duplicate I/O and computation; generally smoke first,
then use one training run unless a duplicate resource comparison is intended.

Overrides: ERA5_FINE_ROOT, ERA5_VIDEOGEN_REPO_DIR, CONDA_ENV_NAME, --config,
--epochs, --steps-per-epoch, --val-windows, --checkpoint-every, --num-workers,
--precision. Defaults are fp32 CPU-independent arithmetic for the loss and BF16
autocast for the CUDA AE. CPU mode exists for tiny automated tests, not for
full-grid production training.

## Checkpoints, stopping and resumption

Each output directory has an exclusive atomic-directory lock (`.run.lock.d`),
which does not require filesystem advisory `flock` support. It is acquired
before data/model loading and released on normal exit or Python exceptions.
The unused `.run.lock` file from older launchers can remain; it is ignored.
After a hard kill, `.run.lock.d` may remain. Check its `owner.json` and verify
that the owning Slurm job/step has stopped before manually removing that exact
lock's owner file and empty directory. Locks are never automatically stolen.
Use separate direct and batch directories. last.pt is saved initially, every 25 complete optimizer
steps, and after epoch validation. best.pt is selected using validation loss.
Writes replace checkpoint files atomically. Checkpoints include optimizer,
model, RNG state, epoch, next optimizer step and the complete data/config
contract. Trust only checkpoints generated by this project.

Resume with the exact original config and overrides, adding --resume:

```bash
sbatch scripts/run_native_ae_slurm_nersc.sh \
  --output-dir outputs/native_ae/batch --resume
```

SIGTERM/SIGINT requests a save after the current optimizer step; the batch
requests a TERM signal three minutes before its time limit. This grace period
is not guaranteed sufficient for a slow I/O/optimizer step; on abrupt termination
resume from the last atomic checkpoint. At most the steps since that checkpoint
need repeating. runtime.json records the PID, host, Slurm job and step IDs.

After verifying one completed run, request termination of the redundant batch:

```bash
scancel --signal=TERM BATCH_JOB_ID
```

For an interactive run, use job/step IDs from its runtime.json to target only
the trainer's job step, preserving the surrounding interactive allocation:

```bash
scancel --signal=TERM ALLOCATION_ID.STEP_ID
```

## Validation

Training uses training-standard-deviation normalized, cosine-latitude weighted
reconstruction MSE plus spatial and temporal difference losses (0.05 each).
No minibatch-dependent variance rescaling is used. history.jsonl includes fixed
validation loss, per-variable normalized and physical-unit RMSE, temporal
increment error and zonal high-frequency energy ratios. The latter is a compact
spectral diagnostic, not a full physical-consistency assessment. Zero truth
spectral energy produces NaN ratios, not a claim of perfect spectral skill.

Evaluate the chosen best checkpoint with the same arguments used in training:

```bash
bash scripts/run_native_ae_direct_nersc.sh \
  --output-dir outputs/native_ae/batch --resume --evaluate-only
```

This writes reconstruction_validation.json. The default four validation windows
are a small development sample, not a final reconstruction audit. Increase
validation coverage in a separately configured experiment before selecting a
final AE for latent encoding. A completed training budget is not proof that
the AE preserves fine-scale structure, extremes or long trajectories.

Run tests with PYTHONPATH=src python -m unittest discover -s tests -p
'test_native_ae.py' -v. Tests cover odd-grid geometry/gradients, full native latent
shape, seam wrapping, static-file exclusion, index/timestamp gaps, training,
mid-epoch resume and best-checkpoint evaluation on tiny HDF5 fixtures.
