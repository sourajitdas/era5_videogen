"""Native-grid video AE data, geometry and objectives; DJ's original AE is unchanged."""
from pathlib import Path
from contextlib import contextmanager
import json
import os
import re
import socket

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .model import Autoencoder3D


@contextmanager
def output_directory_lock(output_dir):
    """Exclude concurrent writers using atomic mkdir, without advisory flock.

    A hard kill can leave the directory behind. Never steal such a lock based
    on its age or on a PID that belongs to another compute node.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    lock = output_dir/'.run.lock.d'
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError(
            f'output directory is locked: {lock}. Check {lock / "owner.json"} '
            'and the owning job before manually clearing a stale lock.'
        ) from None
    owner = lock/'owner.json'
    try:
        owner.write_text(json.dumps(dict(pid=os.getpid(),hostname=socket.gethostname(),
            slurm_job_id=os.environ.get('SLURM_JOB_ID'),
            slurm_step_id=os.environ.get('SLURM_STEP_ID')),indent=2)+'\n')
        yield
    finally:
        owner.unlink(missing_ok=True)
        lock.rmdir()


class NativeWindows(Dataset):
    def __init__(self, root, split, variables, frames=4, expected_shape=(721,1440),
                 cross_year_windows=False):
        self.root, self.variables, self.frames = Path(root), tuple(variables), frames
        if split not in ('train','val','test') or frames < 2:
            raise ValueError('valid split and at least two frames are required')
        self.latitude = np.asarray(np.load(self.root/'lat.npy'), dtype=np.float64)
        self.longitude = np.asarray(np.load(self.root/'lon.npy'), dtype=np.float64)
        if self.latitude.ndim != 1 or self.longitude.ndim != 1:
            raise ValueError('coordinates must be one-dimensional')
        self.shape = (len(self.latitude),len(self.longitude))
        if self.shape != tuple(expected_shape):
            raise ValueError(f'native shape {self.shape} != expected {expected_shape}')
        for axis in (self.latitude,self.longitude):
            delta = np.diff(axis)
            if not np.isfinite(axis).all() or not (np.all(delta>0) or np.all(delta<0)) or not np.allclose(delta,delta[0]):
                raise ValueError('coordinates must be finite, monotonic and regularly spaced')
        if np.max(np.abs(self.latitude)) > 90.0001 or not np.isclose(abs(np.diff(self.longitude)[0])*len(self.longitude),360):
            raise ValueError('invalid global coordinates')
        self.mean, self.std = self._normalization()
        files = sorted(p for p in (self.root/split).glob('*.h5') if p.name != 'static.h5')
        if not files:
            raise ValueError(f'no dynamic frames in {self.root/split}')
        keys = []
        for path in files:
            match = re.fullmatch(r'(\d{4})_(\d+)\.h5',path.name)
            if not match:
                raise ValueError(f'unsupported dynamic filename: {path.name}')
            year,index = map(int,match.groups())
            if not (1979<=year<=2018 if split=='train' else year==2019 if split=='val' else year==2020):
                raise ValueError(f'unexpected year in {split}: {path.name}')
            keys.append((year,index))
        # Year crossings are allowed only within this split and only at a
        # complete calendar-year boundary. Actual times are still checked on read.
        breaks = [0]
        origins = {year:min(index for y,index in keys if y==year) for year in {y for y,_ in keys}}
        for (year,index),(next_year,next_index) in zip(keys,keys[1:]):
            consecutive = next_year==year and next_index==index+1
            if cross_year_windows and next_year==year+1:
                length = int((np.datetime64(f'{next_year}-01-01')-np.datetime64(f'{year}-01-01'))/np.timedelta64(6,'h'))
                origin = origins[year]
                consecutive = origin in (0,1) and index==origin+length-1 and next_index==origin
            breaks.append(breaks[-1]+int(not consecutive))
        self.windows = [tuple(files[i:i+frames]) for i in range(len(files)-frames+1)
                        if breaks[i+frames-1]==breaks[i]]
        if not self.windows:
            raise ValueError(f'no consecutive {frames}-frame windows in {split}')
        self.dynamic_frames = len(files)

    def _normalization(self):
        arrays = []
        for filename in ('normalize_mean.npz','normalize_std.npz'):
            with np.load(self.root/filename,allow_pickle=False) as archive:
                values = []
                for name in self.variables:
                    value = np.asarray(archive[name]).squeeze()
                    if value.size != 1:
                        raise ValueError(f'non-scalar statistic: {filename}:{name}')
                    values.append(float(value))
                arrays.append(np.asarray(values,dtype=np.float32)[:,None,None,None])
        if not all(np.isfinite(x).all() for x in arrays) or np.any(arrays[1]<=0):
            raise ValueError('normalization must be finite with positive standard deviations')
        return tuple(arrays)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self,index):
        output = np.empty((len(self.variables),self.frames,*self.shape),dtype=np.float32)
        timestamps = []
        for t,path in enumerate(self.windows[index]):
            with h5py.File(path,'r') as handle:
                group = handle['input'] if 'input' in handle else handle
                value = group['time'][()] if 'time' in group else handle['time'][()]
                value = np.asarray(value).item()
                if isinstance(value,bytes):
                    value = value.decode()
                if not isinstance(value,str):
                    raise ValueError(f'{path}: expected ISO timestamp text')
                timestamp = np.datetime64(value,'s')
                if np.isnat(timestamp) or int(str(timestamp)[:4]) != int(path.name[:4]):
                    raise ValueError(f'{path}: invalid timestamp or filename-year mismatch')
                timestamps.append(timestamp)
                for c,name in enumerate(self.variables):
                    if group[name].shape != self.shape:
                        raise ValueError(f'{path}:{name}: unexpected grid {group[name].shape}')
                    group[name].read_direct(output[c,t])
        if not np.all(np.diff(np.asarray(timestamps))==np.timedelta64(6,'h')):
            raise ValueError(f'non-consecutive six-hour timestamps in {self.windows[index]}')
        output -= self.mean
        output /= self.std
        if not np.isfinite(output).all():
            raise ValueError(f'non-finite normalized fields in window {index}')
        return torch.from_numpy(output)


class BoundaryConv3d(nn.Conv3d):
    """Wrap longitude; replicate latitude/time boundaries at every convolution."""
    def forward(self,x):
        t,h,w = self.padding
        if w:
            x = F.pad(x,(w,w,0,0,0,0),mode='circular')
        if h or t:
            x = F.pad(x,(0,0,h,h,t,t),mode='replicate')
        return F.conv3d(x,self.weight,self.bias,self.stride,0,self.dilation,self.groups)


def replace_boundaries(module):
    for name,child in list(module.named_children()):
        if isinstance(child,nn.Conv3d):
            new = BoundaryConv3d(child.in_channels,child.out_channels,child.kernel_size,
                                 stride=child.stride,padding=child.padding,
                                 dilation=child.dilation,groups=child.groups,bias=child.bias is not None)
            new.weight, new.bias = child.weight,child.bias
            setattr(module,name,new)
        else:
            replace_boundaries(child)


class NativeAutoencoder(Autoencoder3D):
    def __init__(self, input_shape, cond_variables=(), data_root=None,
                 cond_normalize=True, cond_kernel=3, cond_zero_init=True,
                 cond_interp_mode='area', **kwargs):
        super().__init__(**kwargs)
        if cond_variables:
            from .model1 import SurfaceConditionedDecoder3D
            root = Path(data_root)
            static = root/'train/static.h5'
            if not static.exists():
                static = next(p for p in sorted((root/'train').glob('*.h5')) if p.name!='static.h5')
            fields = []
            with h5py.File(static,'r') as handle:
                group = handle['input'] if 'input' in handle else handle
                for name in cond_variables:
                    fields.append(np.asarray(group[name],dtype=np.float32).squeeze())
            fields = np.stack(fields)
            if fields.shape[1:] != tuple(input_shape[-2:]) or not np.isfinite(fields).all():
                raise ValueError('invalid native static conditioning fields')
            if cond_normalize:
                with np.load(root/'normalize_mean.npz') as means, np.load(root/'normalize_std.npz') as stds:
                    mean = np.asarray([float(np.asarray(means[v]).squeeze()) for v in cond_variables])[:,None,None]
                    std = np.asarray([float(np.asarray(stds[v]).squeeze()) for v in cond_variables])[:,None,None]
                    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):
                        raise ValueError('invalid static normalization')
                    fields = (fields-mean)/std
            self.register_buffer('surface_fields',torch.tensor(fields,dtype=torch.float32)[None])
            encoder = self.encoder
            self.decoder = SurfaceConditionedDecoder3D(
                n_cond=len(cond_variables),cond_kernel=cond_kernel,cond_zero_init=cond_zero_init,
                cond_interp_mode=cond_interp_mode,ch=encoder.ch,out_ch=kwargs['out_ch'],
                ch_mult=tuple(c//encoder.ch for c in kwargs['hid_channels']),
                num_res_blocks=encoder.num_res_blocks,z_channels=kwargs['z_channels'],
                dropout=kwargs.get('dropout',0.),downsample_strides=encoder.downsample_strides,
                decoder_extra_blocks=kwargs.get('decoder_extra_blocks',1),
                gradient_checkpointing=kwargs.get('gradient_checkpointing',False))
        self.input_shape = tuple(input_shape)
        strides = np.asarray(kwargs['downsample_strides']).prod(axis=0)
        self.padded_shape = tuple(int(np.ceil(n/s)*s) for n,s in zip(self.input_shape,strides))
        self.latent_shape = (kwargs['z_channels'],*(n//int(s) for n,s in zip(self.padded_shape,strides)))
        if hasattr(self,'surface_fields'):
            extra_h=self.padded_shape[1]-self.input_shape[1]
            extra_w=self.padded_shape[2]-self.input_shape[2]
            if extra_w:
                self.surface_fields=F.pad(self.surface_fields,(0,extra_w,0,0),mode='circular')
            if extra_h:
                self.surface_fields=F.pad(self.surface_fields,(0,0,0,extra_h),mode='replicate')
        replace_boundaries(self)

    def encode(self,x):
        if tuple(x.shape[-3:]) != self.input_shape:
            raise ValueError(f'expected {self.input_shape}, got {tuple(x.shape[-3:])}')
        if getattr(self,'virtual_input_padding',False):
            return super().encode(x)
        t,h,w = (p-n for p,n in zip(self.padded_shape,self.input_shape))
        if w:
            x = F.pad(x,(0,w,0,0,0,0),mode='circular')
        if h or t:
            x = F.pad(x,(0,0,0,h,0,t),mode='replicate')
        return super().encode(x)

    def decode(self,z):
        x = self.decoder(z,self.surface_fields) if hasattr(self,'surface_fields') else super().decode(z)
        t,h,w = self.input_shape
        return x[...,:t,:h,:w]


def native_loss(prediction,target,latitude,spatial_weight=0.05,temporal_weight=0.05):
    # Fixed training-statistic normalization, not minibatch variance normalization.
    prediction = prediction.float()
    weights = torch.cos(torch.deg2rad(latitude)).clamp_min(0).view(1,1,1,-1,1)
    weights = weights/weights.mean().clamp_min(1e-12)
    mse = ((prediction-target).square()*weights).mean()
    temporal = (prediction.diff(dim=2)-target.diff(dim=2)).square().mean()
    dy = (prediction.diff(dim=3)-target.diff(dim=3)).square().mean()
    dx = ((prediction.roll(-1,-1)-prediction)-(target.roll(-1,-1)-target)).square().mean()
    return mse+spatial_weight*(dx+dy)/2+temporal_weight*temporal, mse


def training_order(size,seed,epoch,settings):
    rng = np.random.default_rng(seed+epoch)
    if settings.get('epoch_mode','sampled')=='full':
        return rng.permutation(size).tolist()
    return rng.integers(size,size=settings['steps_per_epoch']*settings['accumulation']).tolist()


def reconstruction_objective(prediction,target,latitude,settings):
    """DJ's configured objective, channel-chunked/checkpointed to bound scratch memory.

    Chunking is exact because each of these losses averages independently over
    channels. The existing fixed-stat pilot objective is retained for old configs.
    """
    if settings.get('objective','pilot')!='dj':
        return native_loss(prediction,target,latitude,settings['spatial_weight'],settings['temporal_weight'])[0]
    from .train import autoencoder_loss
    from torch.utils.checkpoint import checkpoint
    weights = torch.cos(torch.deg2rad(latitude)).clamp_min(0).view(1,1,1,-1,1)
    loss_cfg = dict(variance_normalized_mse=True,variance_epsilon=0.01,
                    spatial_gradient_loss_weight=settings['spatial_weight'],
                    laplacian_loss_weight=settings.get('laplacian_weight',0.05),
                    temporal_difference_loss_weight=settings['temporal_weight'])
    def objective(x,y):
        return autoencoder_loss(x.float(),y,weights=weights,train_cfg=loss_cfg)[0]
    total = prediction.new_zeros((),dtype=torch.float32)
    channels = target.shape[1]
    chunk = settings.get('loss_channel_chunk',4)
    for first in range(0,channels,chunk):
        last = min(channels,first+chunk)
        x,y = prediction[:,first:last],target[:,first:last]
        value = checkpoint(objective,x,y,use_reentrant=False) if torch.is_grad_enabled() else objective(x,y)
        total = total+value*((last-first)/channels)
    return total
