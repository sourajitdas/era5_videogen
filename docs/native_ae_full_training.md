# Full native 0.25-degree AE training (Step 3)

This is the full-data, 32-frame experiment. The previous four-frame compact
pilot remains available under configs/native_ae.yaml; its checkpoints are NOT
compatible with this experiment. Start a new output directory and train from
scratch. This is AE training, not yet diffusion-prior training.

## Exact schedule and model

configs/native_ae_full.yaml uses DJ's released hidden widths [96,192,384,768],
three residual blocks per encoder level, one extra decoder block per level,
128 latent channels, strides [[1,2,2],[2,2,2],[2,1,1]], surface-conditioned decoder,
softclip2 saturation, dropout 0.05, latent training noise 0.02, AdamW LR 5e-4,
betas (0.9,0.95), zero weight decay, accumulation four and a cosine schedule to
1e-8. The loss reproduces his variance-normalized latitude-weighted MSE,
spatial-gradient, Laplacian and temporal-difference terms (weights 0.05).
Channel chunking and loss checkpointing preserve that objective while bounding
temporary memory. Tests compare the objective and its gradients with his code.

Native inputs remain 69 x 32 x 721 x 1440. Three internal replicated latitude
rows produce 724 rows for divisibility; output is cropped back to 721 before
loss and diagnostics. No native weather rows are dropped or interpolated as
training targets. The latent is 128 x 8 x 181 x 360. Static conditioning is read
from train/static.h5 (or the first dynamic file if absent), normalized using the
supplied statistics, padded identically and saved in the model state. Longitude
is periodic and latitude/time boundaries replicate; these boundary rules are
intentional native-grid adaptations, not a byte-for-byte replay of DJ's model.

## Real epochs, year boundaries and validation

The full trainer requires 58,440 dynamic training frames and 58,409 valid
32-frame sliding windows. It includes valid year crossings WITHIN 1979–2018;
train windows can never enter 2019 validation data. Missing filename indices
break windows. Loaded timestamps must be ISO text, match filename years and
differ by exactly six hours. The source statistics must be training-only;
their provenance cannot be established from archive values alone.

Each epoch is a seeded permutation of all 58,409 indices: no replacement,
sampling cap, dropped final example or repeated indices within an epoch.
Microbatch size is one, accumulation four, so there are 14,603 optimizer updates
per full epoch. The last update contains one window and is normalized correctly.
The maximum is 200 epochs (11,681,800 window presentations). Stop earlier after
10 full epochs without a validation-objective improvement of at least 1e-4.
This stopping rule does not establish scientific reconstruction acceptance.

Forty fixed, evenly spaced 2019 windows are used for validation, matching the
window budget implied by DJ's released single-GPU 20-batch, batch-size-two
configuration. This implementation evaluates those windows individually.
Validation occurs every 500 optimizer steps and after each full epoch. Only
epoch-end validation counts toward early stopping. The test split is unused.
The release does not prove which settings DJ used in every historical run.

## Storage policy

* last.pt: rolling restart, initially and about every 600 seconds, plus session
  boundaries, epoch boundaries and new best validation checkpoints.
* previous.pt: preceding restart checkpoint, overwritten on the next save.
* best.pt: one best validation checkpoint, overwritten on improvement.
* checkpoints/epoch_0005.pt, epoch_0010.pt, ... epoch_0200.pt: archives every five
  COMPLETE epochs. At most 40 milestone files for the configured budget.

Frequent restart saves do not accumulate files. Saving only every five epochs
would risk losing months of progress on this workload, hence the rolling files.
For roughly 451 million FP32 parameters plus Adam states, a populated restart
file is around 5.4 GB; 40 archives plus three rolling/best files total roughly
230–240 GB. Reserve around 300 GB including temporary writes and logs, then
measure actual files. No EMA copy is kept. Checkpoints include optimizer,
cosine-scheduler, RNG states, within-epoch cursor, partial epoch statistics and
data/config contracts. The complete deterministic permutation is regenerated
from seed + epoch, and resume uses exactly the remaining suffix. A test compares
interrupted/resumed noisy/dropout training weights with uninterrupted training.

If interrupted between restart renames and last.pt is absent, automatic resume
can use previous.pt. For a corrupted last.pt use --resume-from PATH/previous.pt
explicitly. Load only trusted checkpoints. A hard kill can leave .run.lock.d;
verify its owner.json job/step is inactive before manually removing that exact
owner file and empty lock directory. Locks are never automatically stolen.

## Profile before production

### Memory execution patch after the first 80-GB profile

The initial full-grid profile exhausted GPU memory in encoder convolution
padding before completing an optimizer update. The updated full config enables
`memory.conv_tile_rows: 32`, `checkpoint_stages: true`, and
`virtual_input_padding: true`. `ae.native_memory` evaluates each boundary
convolution in output-latitude strips with exact halos and retains global
normalization. Only the first encoder convolution materializes the internal
native padding logically through gathered boundary indices, avoiding a second
full raw weather volume. Hierarchical stage/block checkpointing also avoids
retaining every high-resolution block boundary during the forward pass.

The 451,056,101 parameter names/shapes, 32 frames, 721 native rows, periodic
longitude, static conditioning, objective and training schedule are unchanged.
Convolution arithmetic can differ by normal floating-point rounding when its
execution shape changes. Double-precision tests check reference outputs,
input/weight gradients, surface-conditioned decoder gradients, dropout/noise
checkpointing, and materialized-versus-virtual native padding. Training/resume
tests also exercise this memory policy.

This is a peak-memory reduction attempt, not a measured promise that the
complete native model now fits 80 GB. It adds convolution launches and
recomputation, so speed must also be measured. The new config is a different
execution contract: retain the failed profile directory and use a fresh one:

The second profile passed the encoder but failed in decoder upsampling when
`torch.cat` tried to allocate an 11.93-GiB output while the strips and the
upsampled source volume were still resident. The current patch writes strips
into one preallocated output instead of collecting and concatenating them.
It also enables `memory.stream_upsample: true`: integer nearest-neighbor
upsampling is gathered logically inside each convolution halo, so no complete
upsampled source feature volume is allocated. This preserves the existing
upsample-then-convolve operation and parameter names. Tests compare its forward
values and input/weight gradients against materialized nearest upsampling and
also verify the absence of full-output concatenation. Complete conditioned-AE
and interrupted/resumed-training tests include the streaming execution path.

```bash
bash scripts/run_native_ae_full_direct_nersc.sh \
  --output-dir outputs/native_ae/full32_profile_memv3 --profile-steps 3
```

Do not use --resume on the old failed profile with this changed config. A
successful three-update profile tests both backward and optimizer-state memory,
including subsequent forwards with Adam states resident, plus validation.
If it fails again, `failure.json` records the OOM; absence of `profile.json`
means a successful profile was never produced. Do not submit long jobs until
this gate passes. Any future latent-encoding loader should reconstruct the
model with `configure_native_memory` and the checkpoint's memory options.

The compact four-frame pilot's 14.6-GiB footprint does not predict the DJ-sized
32-frame model's memory. The normalized target alone is about 8.54 GiB. This
implementation uses one GPU; it does not promise that the requested example
fits an 80-GB GPU, and ordinary DDP would not shrink one example's footprint.
If the full profile OOMs, do not queue repeated production jobs. Review model
sharding/offload or a separately agreed architecture; do not silently shrink
the model/window and label it the same experiment.

From a GPU allocation, after unpacking the code bundle in the repo root:

```bash
# File/window counts, static fields and parameter/latent geometry only:
bash scripts/run_native_ae_full_direct_nersc.sh \
  --output-dir outputs/native_ae/full32_preflight --preflight-only

# A real 32-frame forward/backward/optimizer profile and one validation window:
bash scripts/run_native_ae_full_direct_nersc.sh \
  --output-dir outputs/native_ae/full32_profile --profile-steps 3
```

Inspect full32_profile/profile.json. It reports peak allocated GPU memory,
seconds per window and rough full-epoch/200-epoch runtime extrapolations.
Profiling does not archive a milestone or choose a production best checkpoint.
Use a fresh production output directory. A successful preflight alone does not
test GPU memory. Do not run full-grid CPU training; CPU is for tiny unit tests.

## Slurm segments and organized logs

The template is scripts/run_native_ae_full_slurm_nersc.sh. It retains the user's
m5021_g/shared, gpu&hbm80g, 32-CPU, one-GPU pattern. Host RAM is 64 GB. Each
segment requests 48 hours, currently the documented shared-GPU maximum:
https://docs.nersc.gov/jobs/policy/

Use the submission helper so log directories exist BEFORE Slurm opens files:

```bash
# One segment initially; it resumes automatically if last.pt already exists.
bash scripts/submit_native_ae_full_nersc.sh 1 outputs/native_ae/full32_dj

# Optionally queue three SERIAL segments after profiling; not parallel replicas.
bash scripts/submit_native_ae_full_nersc.sh 3 outputs/native_ae/full32_dj
```

Do not submit both commands concurrently for the same output directory. The
helper uses afterok dependencies: each later allocation begins after its
predecessor has exited successfully. Failures such as OOM block the chain.
The normal 47-hour session budget leaves an hour to checkpoint before the
48-hour limit; a USR1 signal is also requested 20 minutes before the limit.
Signals stop after a complete optimizer update. Abrupt failure restarts from
the latest successfully written file. The next segment auto-resumes. A
TRAINING_COMPLETE.json marker causes later queued segments to exit without
training. Check history.jsonl and that marker to distinguish a completed
experiment from a successfully checkpointed segment.

The helper permits 1–100 segments, defaults to one, and never auto-submits an
unbounded chain or cancels unrelated jobs. Long production campaigns may need
many batches of segments and allocation coordination. A job that times out
before a graceful stop can leave a stale directory lock; inspect it rather
than automatically bypassing it.

Batch logs: logs/native_ae/full32_dj/NativeAE32_JOBID.out and .err.
Interactive logs: logs/native_ae/full32_dj/direct/JOBID_TIMESTAMP_PID.out/.err.
Metrics/checkpoints stay in the experiment's output folder. Existing root-level
logs are preserved; the older pilot Slurm template now writes to
logs/native_ae/pilot/ (create the directory before sbatch).

For direct production, inside a separate allocated GPU shell:

```bash
bash scripts/run_native_ae_full_direct_nersc.sh \
  --output-dir outputs/native_ae/full32_direct --max-session-seconds 10800
# Same arguments plus --resume continue from its last completed update.
```

Do not reuse an old four-frame checkpoint or the profile directory as the new
experiment. Run only one writer per output directory. Use the same config and
overrides for resume. Runtime limits/profile flags are operational controls and
can change without changing the training contract.

## Runtime and Step 3 acceptance

At an illustrative 30 seconds per native 32-frame window, 58,409 windows take
20.3 GPU-days per epoch and 200 epochs about 11.1 GPU-years on one GPU, excluding
queueing, checkpoint/validation I/O and downtime. At 60 seconds those figures
double. These are arithmetic scenarios, not measured DJ-model forecasts. The
four-frame compact pilot averaged roughly 4 seconds per window; neither simple
eightfold scaling nor that model's speed predicts the larger architecture.
Use the new profile before committing GPU allocation. Multi-GPU performance
and memory support would be separate implementation work.

Training completion is not automatic permission to freeze the AE for Step 4.
Audit reconstructions, native-scale spectra, extremes, temporal behavior and
per-variable errors over broader validation coverage. Review the chosen
checkpoint with DJ/Romit against the quality required for the native prior.
