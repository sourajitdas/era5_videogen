"""Single-process latitude activation parallelism for the native video AE.

No full weather feature volume is gathered onto a GPU. Parameters live on the
primary GPU; differentiable device copies sum their gradients there. A window
is partitioned, not replicated. CPU logical shards support numerical tests.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def balanced_cuts(height,count):
    if height<count:
        raise ValueError('more spatial shards than latitude rows')
    return tuple(i*height//count for i in range(count+1))


@dataclass
class LatitudeVolume:
    parts: tuple
    logical_shape: tuple | None = None

    @property
    def cuts(self):
        values=[0]
        for part in self.parts:
            values.append(values[-1]+part.shape[3])
        return tuple(values)

    @property
    def shape(self):
        b,c,t,_,w=self.parts[0].shape
        return (b,c,t,self.cuts[-1],w)

    @property
    def devices(self):
        return tuple(part.device for part in self.parts)

    @classmethod
    def from_tensor(cls,tensor,devices,cuts=None):
        cuts=cuts or balanced_cuts(tensor.shape[3],len(devices))
        return cls(tuple(tensor[...,lo:hi,:].to(device) for lo,hi,device in zip(cuts,cuts[1:],devices)))

    def map(self,fn):
        return LatitudeVolume(tuple(fn(part,i) for i,part in enumerate(self.parts)),self.logical_shape)

    def add(self,other):
        if self.cuts!=other.cuts or self.shape!=other.shape:
            raise ValueError('residual shard layouts differ')
        return LatitudeVolume(tuple(a+b for a,b in zip(self.parts,other.parts)))

    def rows(self,indices,device,channels=slice(None)):
        """Gather only the requested local band/halo, with replicated poles."""
        indices=torch.as_tensor(indices,dtype=torch.long,device='cpu').clamp(0,self.shape[3]-1)
        # Convolution/nearest-upsample bands are ordered; only neighboring
        # shards contribute. CopyBackwards routes halo gradients to their owner.
        pieces=[]
        cuts=self.cuts
        for part,lo,hi in zip(self.parts,cuts,cuts[1:]):
            selected=indices[(indices>=lo)&(indices<hi)]-lo
            if selected.numel():
                local=part[:,channels].index_select(3,selected.to(part.device))
                pieces.append(local.to(device))
        if not pieces:
            raise ValueError('empty row band')
        return torch.cat(pieces,dim=3) if len(pieces)>1 else pieces[0]

    def repartition(self,cuts):
        if tuple(cuts)==self.cuts:
            return self
        return LatitudeVolume(tuple(self.rows(torch.arange(lo,hi),device)
            for lo,hi,device in zip(cuts,cuts[1:],self.devices)))

    def crop(self,shape):
        t,h,w=shape
        parts=[]
        for part,lo,hi in zip(self.parts,self.cuts,self.cuts[1:]):
            if lo>=h:
                raise ValueError('crop removes an entire spatial shard')
            parts.append(part[:,:,:t,:min(hi,h)-lo,:w])
        return LatitudeVolume(tuple(parts))


def convolve(module,volume,scale=(1,1,1)):
    stime,sheight,swidth=scale
    shape=volume.logical_shape or tuple(n*s for n,s in zip(volume.shape[-3:],scale))
    t,h,w=shape
    pt,ph,pw=module.padding
    dt,dh,dw=module.dilation
    kt,kh,kw=module.kernel_size
    st,sh,sw=module.stride
    out_h=(h+2*ph-dh*(kh-1)-1)//sh+1
    cuts=balanced_cuts(out_h,len(volume.parts))
    times=torch.arange(-pt,t+pt).clamp(0,t-1).div(stime,rounding_mode='floor').clamp(max=volume.shape[2]-1)
    lons=torch.arange(-pw,w+pw).remainder(w).div(swidth,rounding_mode='floor').remainder(volume.shape[4])
    result=[]
    for first,last,device in zip(cuts,cuts[1:],volume.devices):
        rows=torch.arange(first*sh-ph,(last-1)*sh-ph+dh*(kh-1)+1)
        rows=rows.clamp(0,h-1).div(sheight,rounding_mode='floor').clamp(max=volume.shape[3]-1)
        band=volume.rows(rows,device).index_select(2,times.to(device)).index_select(4,lons.to(device))
        weight=module.weight.to(device)
        bias=module.bias.to(device) if module.bias is not None else None
        result.append(F.conv3d(band,weight,bias,module.stride,0,module.dilation,module.groups))
    return LatitudeVolume(tuple(result))


def global_group_norm(module,volume):
    """Two-pass full-volume GroupNorm; statistics are NOT shard-local."""
    b,c,t,h,w=volume.shape
    groups=module.num_groups
    primary=volume.parts[0].device
    dtype=torch.float64 if volume.parts[0].dtype==torch.float64 else torch.float32
    values=[x.to(dtype).reshape(b,groups,c//groups,*x.shape[2:]) for x in volume.parts]
    axes=(2,3,4,5)
    count=(c//groups)*t*h*w
    mean=sum(x.sum(axes).to(primary) for x in values)/count
    variance=sum((x-mean.to(x.device).view(b,groups,1,1,1,1)).square().sum(axes).to(primary) for x in values)/count
    result=[]
    for x,part in zip(values,volume.parts):
        mu=mean.to(part.device).view(b,groups,1,1,1,1)
        inv=(variance.to(part.device)+module.eps).rsqrt().view(b,groups,1,1,1,1)
        normalized=((x-mu)*inv).reshape(part.shape)
        if module.affine:
            normalized=normalized*module.weight.to(part.device,dtype).view(1,c,1,1,1)
            normalized=normalized+module.bias.to(part.device,dtype).view(1,c,1,1,1)
        result.append(normalized)
    return LatitudeVolume(tuple(result))


CHECKPOINT_ENGINE = 'reentrant_only_with_anchor_v1'


def checkpoint_recompute(fn,*args,enabled=True):
    """Use one checkpoint engine, including regions with data-only inputs.

    Mixing non-reentrant saved-tensor hooks with reentrant cross-device replay
    triggered an early-stop assertion on the target CUDA/PyTorch installation.
    The scalar anchor makes parameter-only regions differentiable under the
    reentrant engine; it is not a learned parameter or a loss contribution.
    """
    if not enabled or not torch.is_grad_enabled():
        return fn(*args)
    anchor=torch.zeros((),device=args[0].device,requires_grad=True)
    def run(unused_anchor,*values):
        return fn(*values)
    return checkpoint(run,anchor,*args,use_reentrant=True,preserve_rng_state=True)


def checkpoint_volume(fn,volume,enabled):
    logical_shape=volume.logical_shape
    def run(*parts):
        return fn(LatitudeVolume(tuple(parts),logical_shape)).parts
    # All shard devices are explicit inputs, so checkpointing preserves each
    # participating CUDA RNG state rather than just the primary GPU's state.
    parts=checkpoint_recompute(run,*volume.parts,enabled=enabled)
    return LatitudeVolume(tuple(parts))


class SpatialAutoencoder(nn.Module):
    def __init__(self,base,devices,checkpointing=True):
        super().__init__()
        self.devices=tuple(torch.device(device) for device in devices)
        if len(self.devices)<2:
            raise ValueError('spatial execution requires at least two logical shards')
        if self.devices[0].type=='cuda' and len(set(self.devices))!=len(self.devices):
            raise ValueError('CUDA shards must use distinct GPUs')
        self.base=base.to(self.devices[0])
        self.checkpointing=checkpointing

    def shard_input(self,target):
        if tuple(target.shape[-3:])!=self.base.input_shape:
            raise ValueError('input does not match native model geometry')
        cuts=list(balanced_cuts(self.base.padded_shape[1],len(self.devices)))
        cuts[-1]=target.shape[3]
        if any(a>=b for a,b in zip(cuts,cuts[1:])):
            raise ValueError('native padding cannot remove an entire shard')
        return LatitudeVolume.from_tensor(target,self.devices,cuts)

    def operation(self,fn,volume):
        return checkpoint_volume(fn,volume,self.training and self.checkpointing)

    def stage(self,fn,volume):
        return checkpoint_volume(fn,volume,self.training and self.checkpointing)

    def block(self,module,volume):
        def run(x):
            h=global_group_norm(module.norm1,x).map(lambda part,i:F.silu(part))
            h=convolve(module.conv1,h)
            h=global_group_norm(module.norm2,h).map(lambda part,i:F.silu(part))
            h=h.map(lambda part,i:F.dropout(part,module.dropout.p,self.training))
            h=convolve(module.conv2,h)
            shortcut=x
            if module.in_channels!=module.out_channels:
                shortcut=convolve(module.conv_shortcut if module.use_conv_shortcut else module.nin_shortcut,x)
            return shortcut.add(h)
        return self.operation(run,volume)

    def encode(self,volume):
        encoder=self.base.encoder
        volume=LatitudeVolume(volume.parts,self.base.padded_shape)
        h=self.operation(lambda x:convolve(encoder.conv_in,x),volume)
        for level in range(encoder.num_resolutions):
            def run(x,level=level):
                for block in encoder.down[level].block:
                    x=self.block(block,x)
                if level!=encoder.num_resolutions-1:
                    down=encoder.down[level].downsample
                    if not down.with_conv:
                        raise ValueError('spatial prototype requires convolutional downsampling')
                    x=convolve(down.conv,x)
                return x
            h=self.stage(run,h)
        h=self.stage(lambda x:self.block(encoder.mid.block_2,self.block(encoder.mid.block_1,x)),h)
        h=self.operation(lambda x:convolve(encoder.conv_out,global_group_norm(encoder.norm_out,x).map(lambda part,i:F.silu(part))),h)
        return h.map(lambda part,i:self.base.apply_latent_saturation(part))

    def decode(self,z):
        decoder=self.base.decoder
        h=self.operation(lambda x:convolve(decoder.conv_in,x),z)
        h=self.stage(lambda x:self.block(decoder.mid.block_2,self.block(decoder.mid.block_1,x)),h)
        for level in reversed(range(decoder.num_resolutions)):
            def run(x,level=level):
                if hasattr(self.base,'surface_fields'):
                    field=self.base.surface_fields
                    if field.shape[-2:]!=x.shape[-2:]:
                        field=F.interpolate(field.float(),size=x.shape[-2:],mode=decoder.cond_interp_mode)
                    field=field.to(x.parts[0].dtype)[:,:,None].expand(x.shape[0],-1,x.shape[2],-1,-1)
                    cond=LatitudeVolume.from_tensor(field,self.devices,x.cuts)
                    x=x.add(convolve(decoder.cond_proj[level],cond))
                for block in decoder.up[level].block:
                    x=self.block(block,x)
                if level!=0:
                    up=decoder.up[level].upsample
                    if not up.with_conv:
                        raise ValueError('spatial prototype requires convolutional upsampling')
                    x=convolve(up.conv,x,up.scale_factor)
                return x
            h=self.stage(run,h)
        h=self.operation(lambda x:convolve(decoder.conv_out,global_group_norm(decoder.norm_out,x).map(lambda part,i:F.silu(part))),h)
        return h.crop(self.base.input_shape)

    def forward(self,target,latent_noise_std=0.):
        z=self.encode(target)
        noisy=z.map(lambda part,i:part+torch.randn_like(part)*latent_noise_std) if self.training and latent_noise_std else z
        return self.decode(noisy),z


def _scalar_sum(values,device):
    return sum(value.to(device) for value in values)


def spatial_objective(prediction,target,latitude,settings):
    """DJ loss including cross-shard spatial differences and Laplacian halos."""
    target=target.repartition(prediction.cuts)
    b,c,t,h,w=prediction.shape
    primary=prediction.parts[0].device
    with torch.no_grad():
        count=b*t*h*w
        means=_scalar_sum([x.float().sum((0,2,3,4)) for x in target.parts],primary)/count
        variance=_scalar_sum([(x.float()-means.to(x.device).view(1,c,1,1,1)).square().sum((0,2,3,4)) for x in target.parts],primary)/count
    lat=torch.as_tensor(latitude,dtype=torch.float32)
    weights=torch.cos(torch.deg2rad(lat)).clamp_min(0)
    denominator=weights.sum().item()*b*c*t*w
    pieces=[]
    chunk=settings.get('loss_channel_chunk',4)
    for first in range(0,c,chunk):
        last=min(first+chunk,c)
        channels=slice(first,last)
        for pred,truth,lo,hi in zip(prediction.parts,target.parts,prediction.cuts,prediction.cuts[1:]):
            device=pred.device
            local_weights=weights[lo:hi].to(device).view(1,1,1,-1,1)
            scale=variance[first:last].to(device).view(1,-1,1,1,1)+.01
            def local_loss(x,y,local_weights=local_weights,scale=scale):
                x=x.float()
                mse=((x-y).square()/scale*local_weights).sum()/max(denominator,1e-12)
                dx=(x.diff(dim=4)-y.diff(dim=4)).square().sum()/(b*c*t*h*(w-1))
                dt=(x.diff(dim=2)-y.diff(dim=2)).square().sum()/(b*c*(t-1)*h*w)
                return mse+settings['spatial_weight']*dx/2+settings['temporal_weight']*dt
            args=(pred[:,channels],truth[:,channels])
            value=checkpoint_recompute(local_loss,*args)
            pieces.append(value)
            end=min(hi,h-1)
            if lo<end:
                rows=torch.arange(lo,end+1)
                a=prediction.rows(rows,device,channels)
                y=target.rows(rows,device,channels)
                def dy_loss(x,y):
                    return (x.float().diff(dim=3)-y.diff(dim=3)).square().sum()/(b*c*t*(h-1)*w)
                value=checkpoint_recompute(dy_loss,a,y)
                pieces.append(settings['spatial_weight']*value/2)
            start,end=max(lo,1),min(hi,h-1)
            if start<end and w>=3:
                rows=torch.arange(start-1,end+1)
                a=prediction.rows(rows,device,channels)
                y=target.rows(rows,device,channels)
                def lap_loss(x,y):
                    def lap(v):
                        return v[...,2:,1:-1]+v[...,:-2,1:-1]+v[...,1:-1,2:]+v[...,1:-1,:-2]-4*v[...,1:-1,1:-1]
                    return (lap(x.float())-lap(y)).square().sum()/(b*c*t*(h-2)*(w-2))
                value=checkpoint_recompute(lap_loss,a,y)
                pieces.append(settings.get('laplacian_weight',.05)*value)
    return _scalar_sum(pieces,primary)
