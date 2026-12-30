# Four-GPU native AE feasibility profile

The previous 451-million-parameter, 32-frame global model exhausted one 80-GB
GPU during decoder GroupNorm. This implementation partitions ACTIVATIONS by
latitude across four GPUs on one node. It is not four replicas of the model
receiving different windows. Microbatch size remains one global window.

## What the prototype preserves

The base architecture and weather input remain 69 x 32 x 721 x 1440, with the
same encoder/decoder widths, latent geometry, conditioning and boundary rules.
Each convolution gathers only its latitude band and exact halo from neighboring
owners; longitude wraps and temporal/polar boundaries replicate. Downsampling
and integer upsampling repartition rows with the correct global stride phase.
Convolutions never assemble a full weather volume on a GPU.

GroupNorm computes full-volume per-group mean and variance using differentiable
cross-device reductions. Local shard normalization would change the model and
is not used. Normalization math uses FP32 (FP64 in reference tests). Floating
point reduction order and stochastic masks can differ from a single-GPU run;
this is mathematical architecture equivalence, not bitwise replay of DJ's run.

The DJ objective includes full-window target variance and all cross-shard
gradient/Laplacian terms. Loss channels are chunked and checkpointed. Parameters
reside on GPU 0; differentiable copies send needed weights to the other GPUs
and return summed weight gradients to GPU 0 during each backward. Accumulated
gradients, master parameters and Adam states reside on CPU (see below). This
single-process prototype uses ordinary autograd device transfers, not NCCL/DDP.
It is correctness-oriented; weight transfers and cross-device normalization
may limit speed. It does not claim optimal four-GPU scaling.

Hierarchical stage/block activation checkpoints receive all four shard tensors
as explicit inputs so CUDA RNG states on all participating devices are tracked.
CPU tests compare halo operations, full-volume GroupNorm, complete conditioned
AE outputs/parameter gradients, cross-boundary losses and checkpointed stochastic
execution against unpartitioned or uncheckpointed references.

## Why a separate profiling job

### CPU optimizer and accumulation patch after job 64162335

That job passed the four-device numerical oracle and completed the first full
32-frame native window's backward. It failed on GPU 0 during the second window's
backward, before the first optimizer update. Its terminal allocation requested
3.21 GiB with only 2.83 GiB free. This is a memory failure, not the earlier
checkpoint-engine assertion. The logs do not establish a successful optimizer
update or steady-state fit.

The profile now uses `cpu_adamw_accumulation_v1`. After each backward, it copies
gradients to CPU, adds them to CPU master gradients, and clears device gradients
before the next window. After four windows it clips the accumulated CPU gradients,
performs CPU AdamW, and copies updated weights back to GPU 0. Weights do not change
between the four windows. Loss scaling, learning rate, betas, epsilon and weight
decay semantics remain those of the previous AdamW profile. No frames, model
widths, variables or accumulation windows are reduced. Device gradients still
exist DURING each backward; this is not per-parameter backward-hook offloading.

For 451,056,101 FP32 parameters, a gradient buffer is about 1.68 GiB and two Adam
moment buffers are about 3.36 GiB. Removing persistent device gradients between
windows and keeping Adam state on CPU targets this GPU-0 hotspot. CPU masters,
gradients and moments together occupy about 6.72 GiB, excluding temporary buffers
and input data. Host memory remains 128 GB in the job request. Transfer and CPU
update time are included in the profile's throughput estimate. This patch does
not prove all native windows fit; peak backward memory remains to be measured.

The tiny CUDA oracle additionally compares the offloaded update with a reference
CPU AdamW update and checks that device gradients are cleared and optimizer state
stays on CPU. Local tests compare three updates with four accumulated microbatches
against ordinary AdamW, including clipping, and exercise a checkpointed spatial AE.
The helper is only for profiling and does not yet implement production resume.

Each real microbatch logs `backward_complete` and `gradients_offloaded` with live
allocated/reserved/free memory on all devices, alongside peak memory. After deleting
outputs the profile runs Python garbage collection to release any unreachable
checkpoint graphs. Checkpoint closures retain only shape metadata rather than
the original volume container. These changes allow the next job to distinguish
retained memory between windows from a high peak within one backward.

### Checkpoint compatibility patch

The first CUDA self-test hit `Unexpected state: target_frame.early_stop is set`
inside PyTorch's non-reentrant saved-tensor replay. This happened in the tiny
oracle, before the full weather model loaded, and is not a native-model OOM.
The initial spatial prototype mixed reentrant stage checkpoints and
non-reentrant operation/loss checkpoints. It now uses only reentrant checkpoints
throughout the spatial engine and objective, with a scalar gradient anchor for
parameter-dependent regions whose data inputs do not require gradients. This
does not add a learned parameter, bypass gradient checks, or change the loss.
It avoids that non-reentrant replay path instead of suppressing the assertion.
The tiny reference model is uncheckpointed; the spatial model is checkpointed.
Runtime logs identify the engine as `reentrant_only_with_anchor_v1`.

The `early_stop` in the assertion is PyTorch's activation-recomputation feature,
not the validation-based early-stopping rule in the full-training configuration.
No NERSC dependency upgrade/downgrade is required by this patch. Local tests
audit every spatial checkpoint call and test parameter gradients with data-only
inputs. CUDA verification remains a separate test on the target installation.

To isolate the issue without loading the full model, submit the tiny oracle only:

```bash
NATIVE_AE_PROFILE_WALLTIME=00:15:00 \
  bash scripts/submit_native_ae_spatial4_profile_nersc.sh --self-test-only
```

Success writes self_test.json under outputs/native_ae/spatial4_profile_JOBID
and prints both `FOUR-GPU DEVICE/GRADIENT SELF-TEST PASSED` and
`CPU GRADIENT ACCUMULATION/ADAMW SELF-TEST PASSED`. runtime_versions.json
records PyTorch/CUDA versions, checkpoint engine and optimizer engine before the oracle runs.
If successful, submit a new normal profile using the command below. A new job
ID gives it a fresh output directory. Do not skip the oracle or the numerical
checks to proceed after a failure.

The full shuffled training schedule, archival retention and production resume
code remain in train_native_ae_full.py. This new program is ONLY a feasibility
gate and does not support long production runs or resume. It loads that full
configuration's model/data/objective, but not its single-GPU memory execution
options. Do not use the old single-GPU submission helper for multi-GPU training.
If this profile passes with useful memory headroom and speed, the full training
loop can be integrated with this engine without changing epoch/data semantics.

The job begins with a tiny FP64 CUDA test comparing one-GPU and four-GPU AE
outputs and gradients, including cross-device checkpointing. If that fails,
it stops before the large model allocation. The default real profile then runs
three complete Adam updates, accumulation four (12 native training windows),
and one held-out validation window. This tests steady-state optimizer memory as
well as forward/backward. It asserts finite losses/gradient norms and checks
that all trainable parameters receive gradients.

## Submit only through Slurm

Perlmutter's shared QOS allows only one or two GPUs; this whole-node four-GPU
profile uses regular. Policy: https://docs.nersc.gov/jobs/policy/

```bash
cd /global/cfs/cdirs/m5021/sjdas/era5_videogen
bash scripts/submit_native_ae_spatial4_profile_nersc.sh
```

The helper creates logs/native_ae/spatial4_profile BEFORE sbatch. The batch script
requests one gpu&hbm80g node, one task with four GPUs, 32 CPUs, 128 GB host memory,
two hours, and m5021_g. A single Python process sees cuda:0 through cuda:3. No
interactive multi-GPU allocation is needed. Use --profile-steps to override the
number of updates, but three updates are the default steady-state memory gate.

Output defaults to outputs/native_ae/spatial4_profile_JOBID. Logs are
logs/native_ae/spatial4_profile/NativeAESpatial4_JOBID.out and .err. A new job ID
therefore uses a fresh directory. An existing contract.json is never overwritten.

profile.json is written only after successful training updates and validation.
It reports per-GPU live and peak allocated/reserved memory, peer access (in contract.json),
seconds per window, and rough whole-epoch/200-epoch walltime extrapolations. Each
window uses FOUR GPUs, so allocation GPU-hours are four times wallclock hours.
These cold-start estimates exclude production validation/checkpoints/queueing.

On Python failure, failure.json includes the exception and all four peak-memory
reports. On abrupt Slurm termination it may be absent; inspect the .err log and
job accounting. A failed profile is not a production checkpoint. The existing
directory lock can remain after a hard kill; verify its owner job/step is inactive
before manually clearing only that stale lock. Use a fresh output for retries.

This does not establish that training fits 4 x 80 GB. Actual CUDA cross-device
behavior, memory and throughput require this batch experiment. Do not queue
200-epoch or chained production jobs until the profile result has been reviewed.
Step 3 remains incomplete until both resource feasibility and reconstruction
quality are established. A successful short profile alone does not make the
autoencoder ready for full archive encoding in Step 4.
