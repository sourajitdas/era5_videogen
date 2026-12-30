#!/usr/bin/env python3
"""Four-GPU activation-sharded feasibility test, not a production trainer."""
import argparse
import copy
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from ae.native import NativeAutoencoder, NativeWindows, output_directory_lock, training_order
from ae.native_offload import CPUAccumulatedAdamW, OPTIMIZER_ENGINE
from ae.native_spatial import CHECKPOINT_ENGINE, SpatialAutoencoder, spatial_objective
from era5_videogen.downscaling.contracts import load_variables


def synchronize(devices):
    for device in devices:
        torch.cuda.synchronize(device)


def memory_report(devices):
    return [dict(device=str(device),name=torch.cuda.get_device_name(device),
        total_gib=torch.cuda.get_device_properties(device).total_memory/2**30,
        free_gib=torch.cuda.mem_get_info(device)[0]/2**30,
        allocated_gib=torch.cuda.memory_allocated(device)/2**30,
        reserved_gib=torch.cuda.memory_reserved(device)/2**30,
        peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30) for device in devices]


def verify_device_gradients(devices):
    """Tiny four-device oracle before risking the full model allocation."""
    print('Checking cross-device checkpointing and parameter gradients on a tiny AE...',flush=True)
    reference=NativeAutoencoder(input_shape=(2,17,16),in_channels=1,out_ch=1,
        hid_channels=[4,8],hid_blocks=[1,1],z_channels=4,downsample_strides=[[2,2,2]],
        decoder_extra_blocks=0,gradient_checkpointing=False,dropout=0.).double().to(devices[0])
    spatial=SpatialAutoencoder(copy.deepcopy(reference),devices,checkpointing=True)
    x=torch.randn(1,1,2,17,16,dtype=torch.float64,device=devices[0])
    a,_=reference(x)
    b,_=spatial(spatial.shard_input(x))
    # Only this tiny oracle gathers output; full weather features never gather.
    assembled=torch.cat([part.to(devices[0]) for part in b.parts],dim=3)
    torch.testing.assert_close(a,assembled,atol=1e-8,rtol=1e-7)
    a.square().mean().backward(); assembled.square().mean().backward()
    for (name,p),(other,q) in zip(reference.named_parameters(),spatial.base.named_parameters()):
        if name!=other or p.grad is None or q.grad is None:
            raise RuntimeError(f'cross-device gradient missing: {name}')
        torch.testing.assert_close(p.grad,q.grad,atol=1e-8,rtol=1e-7,msg=name)
    synchronize(devices)
    print('FOUR-GPU DEVICE/GRADIENT SELF-TEST PASSED',flush=True)
    # Compare CPU AdamW updates using the independently checked CUDA gradients.
    reference_cpu=[torch.nn.Parameter(p.detach().cpu().clone()) for p in reference.parameters()]
    for master,p in zip(reference_cpu,reference.parameters()):
        master.grad=p.grad.detach().cpu().clone()
    expected=torch.optim.AdamW(reference_cpu,lr=.0005,betas=(.9,.95),weight_decay=0.,foreach=False)
    actual=CPUAccumulatedAdamW(spatial.base.named_parameters(),lr=.0005,betas=(.9,.95))
    actual.accumulate()
    if any(p.grad is not None for p in spatial.parameters()):
        raise RuntimeError('CPU optimizer left device gradients allocated')
    torch.nn.utils.clip_grad_norm_(reference_cpu,5.,error_if_nonfinite=True,foreach=False)
    expected.step(); actual.step(5.)
    for master,(name,p) in zip(reference_cpu,spatial.base.named_parameters()):
        torch.testing.assert_close(master,p.detach().cpu(),atol=1e-8,rtol=1e-7,msg=name)
    if any(value.device.type!='cpu' for state in actual.optimizer.state.values()
           for value in state.values() if isinstance(value,torch.Tensor)):
        raise RuntimeError('AdamW state was allocated on a GPU')
    synchronize(devices)
    print('CPU GRADIENT ACCUMULATION/ADAMW SELF-TEST PASSED',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/native_ae_full.yaml'))
    p.add_argument('--data-root',type=Path,default=Path('/pscratch/sd/s/sjdaspsu/0.25deg_1_step_6hr_h5df_fix_bug'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--profile-steps',type=int,default=3)
    p.add_argument('--precision',choices=['bf16','fp32'],default='bf16')
    p.add_argument('--self-test-only',action='store_true',help='Run only the tiny CUDA gradient oracle')
    args=p.parse_args()
    if args.profile_steps<1:
        p.error('--profile-steps must be positive')
    if torch.cuda.device_count()<4:
        raise RuntimeError('this profile requires four visible GPUs in one Slurm task')
    devices=tuple(torch.device(f'cuda:{i}') for i in range(4))
    with output_directory_lock(args.output_dir):
        if (args.output_dir/'contract.json').exists():
            raise ValueError('profile output exists; use a fresh directory')
        try:
            run(args,devices)
        except Exception as error:
            report=dict(status='failed',error=str(error),exception=type(error).__name__,devices=memory_report(devices))
            (args.output_dir/'failure.json').write_text(json.dumps(report,indent=2)+'\n')
            raise


def run(args,devices):
    torch.set_num_threads(1)
    versions=dict(torch=torch.__version__,cuda=torch.version.cuda,checkpoint_engine=CHECKPOINT_ENGINE,
                  optimizer_engine=OPTIMIZER_ENGINE,
                  devices=[torch.cuda.get_device_name(device) for device in devices])
    (args.output_dir/'runtime_versions.json').write_text(json.dumps(versions,indent=2)+'\n')
    print(json.dumps(versions),flush=True)
    verify_device_gradients(devices)
    if args.self_test_only:
        report=dict(status='self_test_passed',**versions)
        (args.output_dir/'self_test.json').write_text(json.dumps(report,indent=2)+'\n')
        print('SELF-TEST COMPLETE; full native model was not loaded.',flush=True)
        return
    gc.collect()
    for device in devices:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    cfg=yaml.safe_load(args.config.read_text())
    settings=cfg['training']
    torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    variables=load_variables(cfg['variables_config'])
    kw=dict(root=args.data_root,variables=variables,frames=cfg['frames'],expected_shape=cfg['native_shape'],cross_year_windows=True)
    train=NativeWindows(split='train',**kw); val=NativeWindows(split='val',**kw)
    if len(train)!=cfg['expected_train_windows'] or train.dynamic_frames!=cfg['expected_train_frames']:
        raise ValueError('native training frame/window count mismatch')
    model_cfg=dict(cfg['model'])
    if model_cfg.get('cond_variables'):
        model_cfg['data_root']=args.data_root
    print('Constructing native AE; parameters on GPU 0, activations on GPUs 0–3.',flush=True)
    base=NativeAutoencoder(input_shape=(cfg['frames'],*cfg['native_shape']),in_channels=len(variables),out_ch=len(variables),**model_cfg)
    model=SpatialAutoencoder(base,devices,checkpointing=True)
    contract=dict(config=cfg,execution='latitude_activation_sharding_single_process',shards=4,
        parameter_device='cuda:0',optimizer_device='cpu',gradient_accumulation_device='cpu',
        optimizer_engine=OPTIMIZER_ENGINE,training_windows=len(train),validation_windows=len(val),
        device_gradient_self_test='passed',
        checkpoint_engine=CHECKPOINT_ENGINE,
        parameters=sum(p.numel() for p in model.parameters()),input_shape=list(base.input_shape),
        latent_shape=list(base.latent_shape),normalization='full_volume_global_group_statistics',
        single_gpu_memory_options_ignored=True,precision=args.precision,
        peer_access=[[torch.cuda.can_device_access_peer(i,j) if i!=j else True for j in range(4)] for i in range(4)])
    (args.output_dir/'contract.json').write_text(json.dumps(contract,indent=2)+'\n')
    print(json.dumps(contract),flush=True)
    optimizer=CPUAccumulatedAdamW(model.named_parameters(),lr=settings['learning_rate'],betas=tuple(settings['betas']))
    accumulation=settings['accumulation']
    order=training_order(len(train),cfg['seed'],0,settings)
    if args.profile_steps*accumulation>len(order):
        raise ValueError('profile requests more than one full training epoch')
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(devices)
    started=time.perf_counter()
    consumed=0
    model.train()
    for step in range(args.profile_steps):
        loss_sum=0.
        for micro in range(accumulation):
            index=order[consumed]
            cpu=train[index][None]
            target=model.shard_input(cpu)
            del cpu
            print(json.dumps(dict(phase='forward',step=step+1,microbatch=micro+1,window=index)),flush=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.precision=='bf16'):
                prediction,z=model(target,latent_noise_std=settings.get('latent_noise_std',0.))
            loss=spatial_objective(prediction,target,train.latitude,settings)
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite spatial-profile training loss')
            print(json.dumps(dict(phase='backward',step=step+1,microbatch=micro+1)),flush=True)
            (loss/accumulation).backward()
            synchronize(devices)
            print(json.dumps(dict(phase='backward_complete',step=step+1,microbatch=micro+1,
                                  devices=memory_report(devices))),flush=True)
            optimizer.accumulate()
            loss_sum+=loss.item()/accumulation
            consumed+=1
            del loss,prediction,z,target
            gc.collect()
            synchronize(devices)
            print(json.dumps(dict(phase='gradients_offloaded',step=step+1,microbatch=micro+1,
                                  devices=memory_report(devices))),flush=True)
        norm=optimizer.step(settings['grad_clip_norm'])
        synchronize(devices)
        print(json.dumps(dict(completed_update=step+1,training_loss=loss_sum,gradient_norm=norm.item(),
                              elapsed_seconds=time.perf_counter()-started,devices=memory_report(devices))),flush=True)
    synchronize(devices)
    training_seconds=time.perf_counter()-started
    model.eval()
    print('Profiling one held-out validation window.',flush=True)
    with torch.no_grad():
        cpu=val[0][None]; target=model.shard_input(cpu); del cpu
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.precision=='bf16'):
            prediction,z=model(target)
        validation=spatial_objective(prediction,target,val.latitude,settings).item()
        if not np.isfinite(validation):
            raise RuntimeError('non-finite spatial-profile validation loss')
        del prediction,z,target
    synchronize(devices)
    seconds_per_window=training_seconds/consumed
    report=dict(status='profile_complete',optimizer_engine=OPTIMIZER_ENGINE,
        optimizer_updates=args.profile_steps,training_windows=consumed,
        training_seconds=training_seconds,seconds_per_window=seconds_per_window,validation_loss=validation,
        devices=memory_report(devices),estimated_days_per_full_epoch=seconds_per_window*len(train)/86400,
        estimated_years_for_200_epochs=seconds_per_window*len(train)*200/(86400*365.25),
        caveat='Four GPUs per window; short cold-start estimate excludes production validation, checkpointing and queueing.',
        production_ready=False)
    (args.output_dir/'profile.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    print('SPATIAL FOUR-GPU PROFILE COMPLETE; production integration remains gated on this result.',flush=True)


if __name__=='__main__':
    main()
