#!/usr/bin/env python3
"""Full shuffled native ERA5 video AE training with bounded restart storage."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from ae.native import NativeAutoencoder, NativeWindows, output_directory_lock, reconstruction_objective, training_order
from ae.native_memory import configure_native_memory
from era5_videogen.downscaling.contracts import load_variables
from train_native_ae import file_hash, data_identity


def atomic_copy(source,destination):
    temporary=destination.with_suffix('.tmp')
    shutil.copyfile(source,temporary)
    temporary.replace(destination)


def restart_save(state,directory):
    temporary=directory/'restart.tmp'
    torch.save(state,temporary)
    last=directory/'last.pt'
    if last.exists():
        last.replace(directory/'previous.pt')
    temporary.replace(last)


def autocast(device,precision):
    return torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' and precision=='bf16' else contextlib.nullcontext()


@torch.no_grad()
def evaluate(model,loader,latitude,device,precision,settings,std):
    model.eval()
    sums=np.zeros((4,len(std)),dtype=np.float64)
    count=0
    objective=0.
    weights=torch.cos(torch.deg2rad(latitude)).clamp_min(0)[None,None,:,None]
    weights=weights/weights.mean().clamp_min(1e-12)
    for batch in loader:
        target=batch.to(device)
        with autocast(device,precision):
            prediction,_=model(target)
        loss=reconstruction_objective(prediction,target,latitude,settings)
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite validation objective')
        objective+=loss.item()
        # Avoid full-volume FP32 conversion and metric intermediates for 32 frames.
        for c in range(target.shape[1]):
            x,y=prediction[:,c].float(),target[:,c]
            sums[0,c]+=((x-y).square()*weights).mean().item()
            sums[1,c]+=(x.diff(dim=1)-y.diff(dim=1)).square().mean().item()
            for j,field in enumerate((x,y),start=2):
                spectrum=torch.fft.rfft(field,dim=-1).abs().square()
                sums[j,c]+=spectrum[...,max(1,spectrum.shape[-1]//2):].mean().item()
        count+=1
        del prediction,target,batch,loss,x,y,field,spectrum
    sums/=count
    return dict(loss=objective/count,windows=count,weighted_normalized_rmse=float(np.sqrt(sums[0].mean())),
                normalized_rmse_by_variable=np.sqrt(sums[0]).tolist(),
                physical_rmse_by_variable=(np.sqrt(sums[0])*std.reshape(-1)).tolist(),
                temporal_increment_rmse_by_variable=np.sqrt(sums[1]).tolist(),
                zonal_high_frequency_energy_ratio=np.divide(sums[2],sums[3],out=np.full_like(sums[2],np.nan),where=sums[3]>0).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/native_ae_full.yaml'))
    p.add_argument('--data-root',type=Path,default=Path('/pscratch/sd/s/sjdaspsu/0.25deg_1_step_6hr_h5df_fix_bug'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--resume-from',type=Path,help='Explicit trusted recovery checkpoint')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--precision',choices=['bf16','fp32'],default='bf16')
    p.add_argument('--preflight-only',action='store_true',help='Index and meta-model checks; no CUDA allocation or training')
    p.add_argument('--profile-steps',type=int,help='Stop after this many optimizer steps in this session')
    p.add_argument('--max-session-seconds',type=float,help='Save and exit successfully before the Slurm time limit')
    p.add_argument('--evaluate-only',action='store_true',help='Audit best.pt on validation data')
    args=p.parse_args()
    if args.profile_steps is not None and args.profile_steps<1:
        p.error('--profile-steps must be positive')
    if args.max_session_seconds is not None and args.max_session_seconds<=0:
        p.error('--max-session-seconds must be positive')
    with output_directory_lock(args.output_dir):
        try:
            run(args)
        except torch.OutOfMemoryError as error:
            report=dict(status='out_of_memory',error=str(error),
                allocated_gib=torch.cuda.memory_allocated()/2**30 if torch.cuda.is_available() else None,
                reserved_gib=torch.cuda.memory_reserved()/2**30 if torch.cuda.is_available() else None)
            (args.output_dir/'failure.json').write_text(json.dumps(report,indent=2)+'\n')
            print('GPU execution failed; see failure.json. No successful profile report was produced.',flush=True)
            raise


def run(args):
    began=time.monotonic()
    cfg=yaml.safe_load(args.config.read_text())
    settings=cfg['training']
    if settings.get('epoch_mode')!='full':
        raise ValueError('this trainer requires epoch_mode: full')
    for key in ('epochs','accumulation','val_windows','archive_every_epochs','log_every_steps'):
        if settings[key]<1:
            raise ValueError(f'{key} must be positive')
    if settings['epochs']>200:
        raise ValueError('maximum supported training budget is 200 epochs')
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    variables=load_variables(cfg['variables_config'])
    print('Indexing native training and validation data...',flush=True)
    kw=dict(root=args.data_root,variables=variables,frames=cfg['frames'],expected_shape=cfg['native_shape'],
            cross_year_windows=cfg.get('cross_year_windows',True))
    train=NativeWindows(split='train',**kw)
    val=NativeWindows(split='val',**kw)
    for key,actual in (('expected_train_windows',len(train)),('expected_train_frames',train.dynamic_frames)):
        if cfg.get(key) is not None and cfg[key]!=actual:
            raise ValueError(f'{key}={cfg[key]}, found {actual}; check missing frames / boundaries before training')
    model_cfg=dict(cfg['model'])
    if model_cfg.get('cond_variables'):
        model_cfg['data_root']=args.data_root
    def construct():
        model=NativeAutoencoder(input_shape=(cfg['frames'],*cfg['native_shape']),
                               in_channels=len(variables),out_ch=len(variables),**model_cfg)
        return configure_native_memory(model,cfg['memory']) if cfg.get('memory') else model
    # Shape/parameter checks do not allocate the DJ-sized weights on CPU/GPU.
    with torch.device('meta'):
        meta=construct()
    geometry=dict(input_shape=list(meta.input_shape),padded_shape=list(meta.padded_shape),latent_shape=list(meta.latent_shape),
                  parameters=sum(x.numel() for x in meta.parameters()))
    del meta
    validation_indices=np.linspace(0,len(val)-1,min(settings['val_windows'],len(val)),dtype=int).tolist()
    contract=dict(schema=2,config=cfg,variables=list(variables),data_root=str(args.data_root.resolve()),
                  statistics={name:file_hash(args.data_root/name) for name in ('normalize_mean.npz','normalize_std.npz','lat.npy','lon.npy')},
                  train_index=data_identity(train),val_index=data_identity(val),precision=args.precision,
                  train_windows=len(train),val_windows=len(val),validation_indices=validation_indices,**geometry)
    if model_cfg.get('cond_variables'):
        static=args.data_root/'train/static.h5'
        contract['static_file_hash']=file_hash(static) if static.exists() else None
    print(json.dumps(contract),flush=True)
    if args.preflight_only:
        (args.output_dir/'preflight.json').write_text(json.dumps(contract,indent=2)+'\n')
        print('PREFLIGHT COMPLETE; no forward/backward or GPU memory test was performed.',flush=True)
        return
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run in a GPU allocation')
    for dataset in (train,val):
        sample=dataset[0]
        del sample
    model=construct().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],betas=tuple(settings.get('betas',[0.9,0.95])),weight_decay=0.)
    steps_per_epoch=math.ceil(len(train)/settings['accumulation'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=settings['epochs']*steps_per_epoch,eta_min=settings.get('eta_min',1e-8))
    latitude=torch.tensor(train.latitude,dtype=torch.float32,device=device)
    epoch=cursor=step=global_step=bad_epochs=0
    best=epoch_best=float('inf')
    running_loss=0.
    running_groups=0
    checkpoint=args.resume_from or (args.output_dir/('best.pt' if args.evaluate_only else 'last.pt'))
    if args.resume or args.resume_from or args.evaluate_only:
        if not checkpoint.exists() and not args.resume_from and not args.evaluate_only:
            checkpoint=args.output_dir/'previous.pt'
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['contract']!=contract:
            raise ValueError('resume contract changed: use identical full config and data; pilot checkpoints are incompatible')
        model.load_state_dict(state['weights'])
        if not args.evaluate_only:
            optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        epoch,cursor,step,global_step=(state[k] for k in ('epoch','cursor','step','global_step'))
        best,epoch_best,bad_epochs=state['best_val'],state['epoch_best'],state['bad_epochs']
        running_loss,running_groups=state['running_loss'],state['running_groups']
        torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        del state
    elif (args.output_dir/'contract.json').exists() or (args.output_dir/'last.pt').exists():
        raise ValueError('output exists; resume the full run or choose a fresh directory')
    (args.output_dir/'contract.json').write_text(json.dumps(contract,indent=2)+'\n')
    runtime=dict(pid=os.getpid(),hostname=socket.gethostname(),slurm_job_id=os.environ.get('SLURM_JOB_ID'),slurm_step_id=os.environ.get('SLURM_STEP_ID'))
    (args.output_dir/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
    print(json.dumps(runtime),flush=True)
    def loader(dataset,indices):
        # A single normalized 32-frame sample is ~8.54 GiB. Avoid prefetch/cache
        # multiplication and pin-memory copies on a shared node.
        return DataLoader(Subset(dataset,indices),batch_size=1,num_workers=0,pin_memory=False,
                          generator=torch.Generator().manual_seed(cfg['seed']))
    last_saved=time.monotonic()
    def save():
        nonlocal last_saved
        state=dict(weights=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                   contract=contract,epoch=epoch,cursor=cursor,step=step,global_step=global_step,best_val=best,
                   epoch_best=epoch_best,bad_epochs=bad_epochs,running_loss=running_loss,running_groups=running_groups,
                   torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
        restart_save(state,args.output_dir)
        last_saved=time.monotonic()
    def validate(phase):
        nonlocal best
        selected=validation_indices[:1] if phase=='profile' else validation_indices
        metrics=evaluate(model,loader(val,selected),latitude,device,args.precision,settings,val.std)
        record=dict(phase=phase,epoch=epoch+1,global_step=global_step,windows_seen=cursor,**metrics)
        with (args.output_dir/'history.jsonl').open('a') as handle:
            handle.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        if phase!='profile' and metrics['loss']<best:
            best=metrics['loss']
            save()
            atomic_copy(args.output_dir/'last.pt',args.output_dir/'best.pt')
        model.train()
        return metrics
    if args.evaluate_only:
        metrics=evaluate(model,loader(val,validation_indices),latitude,device,args.precision,settings,val.std)
        (args.output_dir/'reconstruction_validation.json').write_text(json.dumps(dict(variables=list(variables),**metrics),indent=2)+'\n')
        print(json.dumps(metrics),flush=True)
        return
    stop=False
    def request_stop(signum,frame):
        nonlocal stop
        stop=True
        print('Stop requested; finishing current optimizer step before checkpointing.',flush=True)
    signal.signal(signal.SIGINT,request_stop); signal.signal(signal.SIGTERM,request_stop); signal.signal(signal.SIGUSR1,request_stop)
    if not (args.resume or args.resume_from):
        save()
    session_steps=0
    session_windows=0
    optimization_start=time.monotonic()
    while epoch<settings['epochs'] and bad_epochs<settings.get('early_stopping_patience',settings['epochs']+1):
        order=training_order(len(train),cfg['seed'],epoch,settings)
        pending=order[cursor:]
        model.train(); optimizer.zero_grad(set_to_none=True)
        group_loss=0.
        group_size=min(settings['accumulation'],len(train)-cursor)
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats()
        for micro,batch in enumerate(loader(train,pending),start=1):
            target=batch.to(device)
            if args.profile_steps:
                print(json.dumps(dict(profile_phase='forward',microbatch=micro,completed_updates=session_steps)),flush=True)
            with autocast(device,args.precision):
                prediction,z=model(target,latent_noise_std=settings.get('latent_noise_std',0.))
            loss=reconstruction_objective(prediction,target,latitude,settings)
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite training loss')
            if args.profile_steps:
                print(json.dumps(dict(profile_phase='backward',microbatch=micro)),flush=True)
            (loss/group_size).backward()
            group_loss+=loss.item()/group_size
            # cursor counts only examples belonging to fully applied updates.
            consumed=micro%settings['accumulation']
            boundary=consumed==0 or micro==len(pending)
            del prediction,z,target,batch,loss
            if not boundary:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(),settings.get('grad_clip_norm',5.),error_if_nonfinite=True)
            optimizer.step(); optimizer.zero_grad(set_to_none=True); scheduler.step()
            cursor+=group_size; step+=1; global_step+=1; session_steps+=1
            session_windows+=group_size
            running_loss+=group_loss; running_groups+=1
            record=dict(epoch=epoch+1,step=step,global_step=global_step,windows_seen=cursor,windows_per_epoch=len(train),
                        loss=group_loss,lr=optimizer.param_groups[0]['lr'],session_seconds=time.monotonic()-began,
                        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else None)
            if step==1 or step%settings['log_every_steps']==0 or cursor==len(train):
                print(json.dumps(record),flush=True)
                with (args.output_dir/'training_progress.jsonl').open('a') as handle:
                    handle.write(json.dumps(record)+'\n')
            if time.monotonic()-last_saved>=settings.get('checkpoint_seconds',600):
                save()
            group_loss=0.; group_size=min(settings['accumulation'],len(train)-cursor)
            if stop or (args.profile_steps and session_steps>=args.profile_steps) or (args.max_session_seconds and time.monotonic()-began>=args.max_session_seconds):
                # Profiling includes validation so inference/FFT memory is tested.
                if args.profile_steps:
                    training_seconds=time.monotonic()-optimization_start
                    validate('profile')
                    seconds_per_window=training_seconds/session_windows
                    report=dict(optimizer_steps=session_steps,training_windows=session_windows,
                        training_seconds=training_seconds,seconds_per_window=seconds_per_window,
                        estimated_days_per_full_epoch=seconds_per_window*len(train)/86400,
                        estimated_years_for_200_epochs=seconds_per_window*len(train)*200/(86400*365.25),
                        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else None,
                        caveat='Short cold-start estimate; excludes full validation, queueing and downtime.')
                    (args.output_dir/'profile.json').write_text(json.dumps(report,indent=2)+'\n')
                    print(json.dumps(report),flush=True)
                save()
                print('PROFILE COMPLETE' if args.profile_steps else 'SESSION COMPLETE; restart checkpoint saved.',flush=True)
                return
            if settings.get('validate_every_steps') and global_step%settings['validate_every_steps']==0 and cursor<len(train):
                validate('mid_epoch')
        metrics=validate('epoch_end')
        if metrics['loss']<epoch_best-settings.get('early_stopping_min_delta',0.):
            epoch_best=metrics['loss']; bad_epochs=0
        else:
            bad_epochs+=1
        print(json.dumps(dict(completed_epoch=epoch+1,mean_training_loss=running_loss/max(1,running_groups),bad_epochs=bad_epochs)),flush=True)
        epoch+=1; cursor=step=0; running_loss=0.; running_groups=0
        save()
        if epoch%settings['archive_every_epochs']==0:
            directory=args.output_dir/'checkpoints'; directory.mkdir(exist_ok=True)
            atomic_copy(args.output_dir/'last.pt',directory/f'epoch_{epoch:04d}.pt')
        if stop or (args.max_session_seconds and time.monotonic()-began>=args.max_session_seconds):
            print('SESSION COMPLETE; restart checkpoint saved.',flush=True)
            return
    reason='max_epochs' if epoch>=settings['epochs'] else 'early_stopping'
    (args.output_dir/'TRAINING_COMPLETE.json').write_text(json.dumps(dict(completed_epochs=epoch,reason=reason,best_val=best),indent=2)+'\n')
    print(f'FULL NATIVE AE TRAINING COMPLETE: {args.output_dir} ({reason})',flush=True)


if __name__=='__main__':
    main()
