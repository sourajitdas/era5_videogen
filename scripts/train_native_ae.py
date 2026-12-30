#!/usr/bin/env python3
"""Train DJ's 3D AE architecture from scratch on the complete native ERA5 grid."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import socket
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from ae.native import NativeAutoencoder, NativeWindows, native_loss, output_directory_lock
from era5_videogen.downscaling.contracts import load_variables


def atomic_save(state,path):
    temporary = path.with_suffix('.tmp')
    torch.save(state,temporary)
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data_identity(dataset):
    paths = sorted(set(p for window in dataset.windows for p in window))
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(f'{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    return digest.hexdigest()


def evaluate(model,loader,latitude,device,precision,settings,std):
    model.eval()
    totals = None
    count = 0
    objective = 0.
    with torch.no_grad():
        for batch in loader:
            target = batch.to(device)
            context = torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' and precision=='bf16' else contextlib.nullcontext()
            with context:
                prediction,z = model(target)
            prediction = prediction.float()
            loss,mse = native_loss(prediction,target,latitude,settings['spatial_weight'],settings['temporal_weight'])
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite validation loss')
            objective += loss.item()
            weights = torch.cos(torch.deg2rad(latitude)).clamp_min(0).view(1,1,1,-1,1)
            weights = weights/weights.mean().clamp_min(1e-12)
            errors = ((prediction-target).square()*weights).mean((0,2,3,4)).cpu().numpy()
            dt = (prediction.diff(dim=2)-target.diff(dim=2)).square().mean((0,2,3,4)).cpu().numpy()
            # Zonal high-frequency energy, computed one channel at a time to bound memory.
            powers = []
            for c in range(target.shape[1]):
                pair = []
                for x in (prediction[:,c],target[:,c]):
                    spectrum = torch.fft.rfft(x,dim=-1).abs().square()
                    pair.append(spectrum[...,max(1,spectrum.shape[-1]//2):].mean().item())
                powers.append(pair)
            arrays = [errors,dt,np.asarray(powers)[:,0],np.asarray(powers)[:,1]]
            totals = [x.copy() for x in arrays] if totals is None else [a+b for a,b in zip(totals,arrays)]
            count += 1
    mse,dt,power_pred,power_true = [x/count for x in totals]
    scales = std.reshape(-1)
    return dict(loss=objective/count,weighted_normalized_rmse=float(np.sqrt(mse.mean())),
                normalized_rmse_by_variable=np.sqrt(mse).tolist(),
                physical_rmse_by_variable=(np.sqrt(mse)*scales).tolist(),
                temporal_increment_rmse_by_variable=np.sqrt(dt).tolist(),
                zonal_high_frequency_energy_ratio=np.divide(power_pred,power_true,
                    out=np.full_like(power_pred,np.nan),where=power_true>0).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/native_ae.yaml'))
    p.add_argument('--data-root',type=Path,default=Path('/pscratch/sd/s/sjdaspsu/0.25deg_1_step_6hr_h5df_fix_bug'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--precision',choices=['bf16','fp32'],default='bf16')
    p.add_argument('--num-workers',type=int,default=0)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--evaluate-only',action='store_true',help='Evaluate best.pt; requires --resume')
    p.add_argument('--epochs',type=int)
    p.add_argument('--steps-per-epoch',type=int)
    p.add_argument('--val-windows',type=int)
    p.add_argument('--checkpoint-every',type=int)
    args = p.parse_args()
    # Acquire before data loading / CUDA allocation. mkdir works on shared
    # filesystems whose advisory flock operation is disabled or unsupported.
    with output_directory_lock(args.output_dir):
        run(args)


def run(args):
    cfg = yaml.safe_load(args.config.read_text())
    settings = cfg['training']
    for key in ('epochs','steps_per_epoch','val_windows','checkpoint_every'):
        value = getattr(args,key)
        if value is not None:
            settings[key] = value
    if min(settings[k] for k in ('epochs','steps_per_epoch','val_windows','checkpoint_every','accumulation')) < 1:
        raise ValueError('training counts must be positive')
    if args.evaluate_only and not args.resume:
        raise ValueError('--evaluate-only requires --resume')
    device = torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; launch inside an allocated GPU job')
    torch.set_num_threads(1)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    variables = load_variables(cfg['variables_config'])
    train = NativeWindows(args.data_root,'train',variables,cfg['frames'],cfg['native_shape'])
    val = NativeWindows(args.data_root,'val',variables,cfg['frames'],cfg['native_shape'])
    # Check one real window per split before constructing the training job.
    for dataset in (train,val):
        sample = dataset[0]
        del sample
    model = NativeAutoencoder(input_shape=(cfg['frames'],*cfg['native_shape']),
                              in_channels=len(variables),out_ch=len(variables),**cfg['model']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=0.)
    latitude = torch.tensor(train.latitude,dtype=torch.float32,device=device)
    validation_indices = np.linspace(0,len(val)-1,min(settings['val_windows'],len(val)),dtype=int).tolist()
    contract = dict(config=cfg,variables=list(variables),data_root=str(args.data_root.resolve()),
                    statistics={name:file_hash(args.data_root/name) for name in ('normalize_mean.npz','normalize_std.npz','lat.npy','lon.npy')},
                    train_index=data_identity(train),val_index=data_identity(val),
                    input_shape=list(model.input_shape),padded_shape=list(model.padded_shape),latent_shape=list(model.latent_shape),
                    precision=args.precision,validation_indices=validation_indices,
                    latitude_boundary='replicate',longitude_boundary='periodic',normalization='provided_training_statistics')
    runtime = dict(pid=os.getpid(),hostname=socket.gethostname(),
                   slurm_job_id=os.environ.get('SLURM_JOB_ID'),slurm_step_id=os.environ.get('SLURM_STEP_ID'))
    (args.output_dir/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
    print(json.dumps(runtime),flush=True)
    checkpoint_path = args.output_dir/('best.pt' if args.evaluate_only else 'last.pt')
    epoch,step,best = 0,0,float('inf')
    if args.resume:
        state = torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        if state['contract'] != contract:
            raise ValueError('resume contract changed; use the same config, data and training arguments')
        model.load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        epoch,step,best = state['epoch'],state['step'],state['best_val']
        torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    elif (args.output_dir/'last.pt').exists() or (args.output_dir/'contract.json').exists():
        raise ValueError('output exists; use --resume or a fresh output directory')
    (args.output_dir/'contract.json').write_text(json.dumps(contract,indent=2)+'\n')
    print(json.dumps(dict(train_windows=len(train),val_windows=len(val),parameters=sum(x.numel() for x in model.parameters()),**contract)),flush=True)
    def loader(dataset,indices):
        kwargs = dict(batch_size=1,num_workers=args.num_workers,pin_memory=device.type=='cuda',
                      generator=torch.Generator().manual_seed(cfg['seed']))
        if args.num_workers:
            kwargs['prefetch_factor']=1
        return DataLoader(Subset(dataset,indices),**kwargs)
    def validate():
        return evaluate(model,loader(val,validation_indices),latitude,device,args.precision,settings,val.std)
    if args.evaluate_only:
        report = validate()
        (args.output_dir/'reconstruction_validation.json').write_text(json.dumps(dict(variables=list(variables),**report),indent=2)+'\n')
        print(json.dumps(report),flush=True)
        return
    def save():
        atomic_save(dict(weights=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,step=step,best_val=best,
                         contract=contract,config=cfg,torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),args.output_dir/'last.pt')
    stop_requested = False
    def request_stop(signum,frame):
        nonlocal stop_requested
        stop_requested = True
        print('Stop requested; saving after the current optimizer step.',flush=True)
    signal.signal(signal.SIGINT,request_stop)
    signal.signal(signal.SIGTERM,request_stop)
    if not args.resume:
        save()
    # Save only at complete optimizer steps. Repeating an unfinished step is safe.
    while epoch < settings['epochs']:
        n = settings['steps_per_epoch']*settings['accumulation']
        rng = np.random.default_rng(cfg['seed']+epoch)
        indices = rng.integers(len(train),size=n).tolist()
        indices = indices[step*settings['accumulation']:]
        model.train()
        began = time.perf_counter()
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats()
        accumulated_loss = 0.
        optimizer.zero_grad(set_to_none=True)
        try:
            for micro,batch in enumerate(loader(train,indices),start=1):
                target = batch.to(device)
                context = torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' and args.precision=='bf16' else contextlib.nullcontext()
                with context:
                    prediction,z = model(target)
                loss,mse = native_loss(prediction,target,latitude,settings['spatial_weight'],settings['temporal_weight'])
                if not torch.isfinite(loss):
                    raise RuntimeError('non-finite training loss')
                (loss/settings['accumulation']).backward()
                accumulated_loss += loss.item()/settings['accumulation']
                if micro % settings['accumulation']==0:
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
                    step += 1
                    if step % settings['checkpoint_every']==0:
                        save()
                    print(json.dumps(dict(epoch=epoch+1,step=step,loss=accumulated_loss,
                                          elapsed_seconds=time.perf_counter()-began,
                                          peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else None)),flush=True)
                    accumulated_loss = 0.
                    if stop_requested:
                        save()
                        print('Stopped safely; resume with --resume and identical arguments.',flush=True)
                        return
                del prediction,z,loss,mse,target,batch
            metrics = validate()
            record = dict(epoch=epoch+1,seconds=time.perf_counter()-began,**metrics)
            with (args.output_dir/'history.jsonl').open('a') as handle:
                handle.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
            improved = metrics['loss'] < best
            best = min(best,metrics['loss'])
            epoch += 1
            step = 0
            save()
            if improved:
                atomic_save(torch.load(args.output_dir/'last.pt',map_location='cpu',weights_only=False),args.output_dir/'best.pt')
        except KeyboardInterrupt:
            print('Interrupted; restart from the most recent last.pt.',flush=True)
            return
    print(f'NATIVE AE TRAINING COMPLETE: {args.output_dir.resolve()}',flush=True)


if __name__=='__main__':
    main()
