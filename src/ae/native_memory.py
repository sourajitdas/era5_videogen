"""Memory execution policy for the native AE; parameter names/shapes are unchanged.

Convolution strips include their exact halos. Normalization is still global;
this is not patch training or independently normalized spatial tiling.
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .native import BoundaryConv3d
from .model import Upsample3D


class StripedBoundaryConv3d(BoundaryConv3d):
    """Perform the same boundary convolution without a global padded volume."""
    tile_rows = 32
    virtual_shape = None

    def forward(self,x,source_scale=(1,1,1)):
        if any(int(s)!=s or s<1 for s in source_scale):
            raise ValueError('source_scale must contain positive integers')
        ts,hs,ws=map(int,source_scale)
        time,height,width = self.virtual_shape or tuple(n*s for n,s in zip(x.shape[-3:],source_scale))
        pt,ph,pw = self.padding
        st,sh,sw = self.stride
        dt,dh,dw = self.dilation
        kt,kh,kw = self.kernel_size
        out_height = (height+2*ph-dh*(kh-1)-1)//sh+1
        # Clip to the virtual padded grid first, then implement native padding.
        # Native extra latitude/time rows replicate, extra longitude wraps.
        time_indices = torch.arange(-pt,time+pt,device=x.device).clamp(0,time-1).div(ts,rounding_mode='floor').clamp(max=x.shape[2]-1)
        lon_indices = torch.arange(-pw,width+pw,device=x.device).remainder(width).div(ws,rounding_mode='floor').remainder(x.shape[4])
        result=None
        for first in range(0,out_height,self.tile_rows):
            last=min(out_height,first+self.tile_rows)
            lower=first*sh-ph
            upper=(last-1)*sh-ph+dh*(kh-1)+1
            lat_indices=torch.arange(lower,upper,device=x.device).clamp(0,height-1).div(hs,rounding_mode='floor').clamp(max=x.shape[3]-1)
            strip=x.index_select(3,lat_indices).index_select(2,time_indices).index_select(4,lon_indices)
            piece=F.conv3d(strip,self.weight,self.bias,self.stride,0,self.dilation,self.groups)
            if result is None:
                result=piece.new_empty((piece.shape[0],piece.shape[1],piece.shape[2],out_height,piece.shape[4]))
            # CopySlices preserves gradients when grad mode is enabled. Under
            # outer checkpoint forward/no-grad it needs no graph or second
            # complete output, unlike a retained strip list followed by cat.
            result[...,first:last,:].copy_(piece)
            del strip,piece
        return result


def streamed_upsample_forward(self,x):
    if not self.with_conv:
        return F.interpolate(x,scale_factor=self.scale_factor,mode='nearest')
    # Integer nearest-neighbor replication is gathered only inside each halo.
    # Never materialize the complete upsampled feature volume before convolution.
    return self.conv(x,source_scale=self.scale_factor)


def _operation(module,fn,*args):
    if module.training and module.gradient_checkpointing:
        return checkpoint(fn,*args,use_reentrant=False)
    return fn(*args)


def _stage(module,fn,x):
    if module.training and module.gradient_checkpointing:
        # Outer stage discards block-boundary activations during forward. On
        # backward, the existing inner block checkpoints bound recomputation.
        return checkpoint(fn,x,use_reentrant=True)
    return fn(x)


def encoder_forward(self,x):
    h=_operation(self,self.conv_in,x)
    for level in range(self.num_resolutions):
        def run(hidden,level=level):
            for block in self.down[level].block:
                hidden=self._run_block(block,hidden)
            if level!=self.num_resolutions-1:
                hidden=self.down[level].downsample(hidden)
            return hidden
        h=_stage(self,run,h)
    def middle(hidden):
        hidden=self._run_block(self.mid.block_1,hidden)
        return self._run_block(self.mid.block_2,hidden)
    h=_stage(self,middle,h)
    return _operation(self,lambda hidden:self.conv_out(F.silu(self.norm_out(hidden))),h)


def decoder_forward(self,z,cond2d=None):
    h=_operation(self,self.conv_in,z)
    def middle(hidden):
        hidden=self._run_block(self.mid.block_1,hidden)
        return self._run_block(self.mid.block_2,hidden)
    h=_stage(self,middle,h)
    for level in reversed(range(self.num_resolutions)):
        def run(hidden,level=level):
            if cond2d is not None:
                cond=self._expand_cond(cond2d,hidden)
                hidden=hidden+self.cond_proj[level](cond)
            for block in self.up[level].block:
                hidden=self._run_block(block,hidden)
            if level!=0:
                hidden=self.up[level].upsample(hidden)
            return hidden
        h=_stage(self,run,h)
    return _operation(self,lambda hidden:self.conv_out(F.silu(self.norm_out(hidden))),h)


def configure_native_memory(model,policy):
    """Enable explicit execution options; no model parameters are added/removed."""
    tile_rows=policy.get('conv_tile_rows',32)
    if tile_rows<1:
        raise ValueError('conv_tile_rows must be positive')
    def replace(module):
        for name,child in list(module.named_children()):
            if isinstance(child,BoundaryConv3d):
                new=StripedBoundaryConv3d(child.in_channels,child.out_channels,child.kernel_size,
                    stride=child.stride,padding=child.padding,dilation=child.dilation,
                    groups=child.groups,bias=child.bias is not None)
                new.weight,new.bias=child.weight,child.bias
                new.tile_rows=tile_rows
                setattr(module,name,new)
            else:
                replace(child)
    replace(model)
    if policy.get('stream_upsample',True):
        for module in model.modules():
            if isinstance(module,Upsample3D):
                module.forward=MethodType(streamed_upsample_forward,module)
    if policy.get('virtual_input_padding',True):
        model.virtual_input_padding=True
        model.encoder.conv_in.virtual_shape=model.padded_shape
    if policy.get('checkpoint_stages',True):
        model.encoder.forward=MethodType(encoder_forward,model.encoder)
        model.decoder.forward=MethodType(decoder_forward,model.decoder)
    return model
