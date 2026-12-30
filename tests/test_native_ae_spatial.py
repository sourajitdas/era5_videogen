import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from ae.native import BoundaryConv3d, NativeAutoencoder, reconstruction_objective
from ae.native_offload import CPUAccumulatedAdamW
from ae.native_spatial import LatitudeVolume, SpatialAutoencoder, checkpoint_recompute, convolve, global_group_norm, spatial_objective
import test_native_ae as fixtures


DEVICES=('cpu',)*4


def gather(volume):
    # Test-only assembly. Production never gathers a complete volume.
    return torch.cat(volume.parts,dim=3)


class SpatialNativeTests(unittest.TestCase):
    def test_checkpointed_ae_cpu_optimizer_matches_accumulated_adamw(self):
        base=NativeAutoencoder(input_shape=(2,17,32),in_channels=1,out_ch=1,**fixtures.NativeAETests().model_config()).double()
        reference=SpatialAutoencoder(base,DEVICES,checkpointing=True)
        actual=SpatialAutoencoder(copy.deepcopy(base),DEVICES,checkpointing=True)
        optimizer=torch.optim.AdamW(reference.parameters(),lr=.0005,betas=(.9,.95),weight_decay=0.,foreach=False)
        offloaded=CPUAccumulatedAdamW(actual.named_parameters(),lr=.0005,betas=(.9,.95))
        for _ in range(2):
            data=torch.randn(1,1,2,17,32,dtype=torch.float64)
            a,_=reference(reference.shard_input(data)); (gather(a).square().mean()/2).backward()
            b,_=actual(actual.shard_input(data)); (gather(b).square().mean()/2).backward()
            offloaded.accumulate()
        torch.nn.utils.clip_grad_norm_(reference.parameters(),5.,error_if_nonfinite=True,foreach=False)
        optimizer.step(); offloaded.step(5.)
        for (name,p),(_,q) in zip(reference.named_parameters(),actual.named_parameters()):
            torch.testing.assert_close(p,q,atol=1e-12,rtol=1e-12,msg=name)

    def test_parameter_gradients_with_data_only_checkpoint_inputs(self):
        parameter=torch.nn.Parameter(torch.randn(5,dtype=torch.float64))
        data=torch.randn(5,dtype=torch.float64)
        output=checkpoint_recompute(lambda x:(x*parameter).square().sum(),data)
        output.backward()
        torch.testing.assert_close(parameter.grad,2*data.square()*parameter.detach())
        self.assertIsNone(data.grad)

    def test_all_spatial_model_and_loss_checkpoints_are_reentrant(self):
        from torch.utils.checkpoint import checkpoint as reference_checkpoint
        base=NativeAutoencoder(input_shape=(2,17,32),in_channels=1,out_ch=1,**fixtures.NativeAETests().model_config())
        model=SpatialAutoencoder(base,DEVICES,checkpointing=True)
        target=model.shard_input(torch.randn(1,1,2,17,32))
        settings=dict(objective='dj',spatial_weight=.05,temporal_weight=.05,laplacian_weight=.05,loss_channel_chunk=1)
        with mock.patch('ae.native_spatial.checkpoint',wraps=reference_checkpoint) as checkpoints:
            prediction,_=model(target)
            loss=spatial_objective(prediction,target,torch.linspace(90,-90,17),settings)
            loss.backward()
        self.assertGreater(checkpoints.call_count,10)
        self.assertTrue(all(call.kwargs.get('use_reentrant') is True for call in checkpoints.call_args_list))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_halo_convolution_and_upsampling_gradients(self):
        for stride,scale in (((1,1,1),(1,1,1)),((2,2,2),(1,1,1)),((1,1,1),(2,2,2))):
            with self.subTest(stride=stride,scale=scale):
                a=BoundaryConv3d(2,3,3,stride=stride,padding=1).double()
                b=copy.deepcopy(a)
                x=torch.randn(1,2,3,17,9,dtype=torch.float64,requires_grad=True)
                y=x.detach().clone().requires_grad_(True)
                expected=a(F.interpolate(x,scale_factor=scale,mode='nearest'))
                actual=gather(convolve(b,LatitudeVolume.from_tensor(y,DEVICES),scale))
                torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
                expected.square().mean().backward(); actual.square().mean().backward()
                torch.testing.assert_close(x.grad,y.grad,atol=1e-12,rtol=1e-12)
                for p,q in zip(a.parameters(),b.parameters()):
                    torch.testing.assert_close(p.grad,q.grad,atol=1e-12,rtol=1e-12)

    def test_virtual_native_padding(self):
        a=BoundaryConv3d(1,2,3,stride=2,padding=1).double(); b=copy.deepcopy(a)
        x=torch.randn(1,1,3,17,11,dtype=torch.float64,requires_grad=True)
        y=x.detach().clone().requires_grad_(True)
        padded=F.pad(F.pad(x,(0,1,0,0,0,0),mode='circular'),(0,0,0,3,0,1),mode='replicate')
        volume=LatitudeVolume.from_tensor(y,DEVICES,cuts=(0,5,10,15,17))
        volume.logical_shape=(4,20,12)
        expected=a(padded); actual=gather(convolve(b,volume))
        torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
        expected.sum().backward(); actual.sum().backward()
        torch.testing.assert_close(x.grad,y.grad,atol=1e-12,rtol=1e-12)

    def test_global_group_norm_matches_full_volume_and_gradients(self):
        a=torch.nn.GroupNorm(4,8).double(); b=copy.deepcopy(a)
        x=torch.randn(2,8,3,17,9,dtype=torch.float64,requires_grad=True)
        # Different shard means make local GroupNorm produce a wrong answer.
        with torch.no_grad(): x[...,12:,:]+=10
        y=x.detach().clone().requires_grad_(True)
        expected=a(x); actual=gather(global_group_norm(b,LatitudeVolume.from_tensor(y,DEVICES)))
        torch.testing.assert_close(actual,expected,atol=1e-11,rtol=1e-10)
        expected.square().mean().backward(); actual.square().mean().backward()
        torch.testing.assert_close(x.grad,y.grad,atol=1e-11,rtol=1e-10)
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p.grad,q.grad,atol=1e-11,rtol=1e-10)

    def compare_ae(self,base):
        base=base.double()
        spatial=SpatialAutoencoder(copy.deepcopy(base),DEVICES,checkpointing=True)
        x=torch.randn(1,1,2,17,32,dtype=torch.float64)
        base.eval(); spatial.eval()
        with torch.no_grad():
            a,za=base(x); b,zb=spatial(spatial.shard_input(x))
        torch.testing.assert_close(gather(b),a,atol=1e-10,rtol=1e-9)
        torch.testing.assert_close(gather(zb),za,atol=1e-10,rtol=1e-9)
        base.train(); spatial.train()
        a,_=base(x); a.square().mean().backward()
        b,_=spatial(spatial.shard_input(x)); gather(b).square().mean().backward()
        for (name,p),(other,q) in zip(base.named_parameters(),spatial.base.named_parameters()):
            self.assertEqual(name,other)
            self.assertIsNotNone(p.grad,name); self.assertIsNotNone(q.grad,name)
            torch.testing.assert_close(q.grad,p.grad,atol=1e-9,rtol=1e-8,msg=name)

    def test_complete_ae_values_and_parameter_gradients(self):
        base=NativeAutoencoder(input_shape=(2,17,32),in_channels=1,out_ch=1,**fixtures.NativeAETests().model_config())
        self.compare_ae(base)

    def test_conditioned_ae_values_and_parameter_gradients(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); fixtures.NativeAETests().make_data(root)
            with h5py.File(root/'train/static.h5','a') as handle:
                handle['geopotential_at_surface']=np.ones((17,32),dtype='f4')
            np.savez(root/'normalize_mean.npz',temperature=[270.],land_sea_mask=[.5],geopotential_at_surface=[0.])
            np.savez(root/'normalize_std.npz',temperature=[10.],land_sea_mask=[.5],geopotential_at_surface=[1.])
            base=NativeAutoencoder(input_shape=(2,17,32),in_channels=1,out_ch=1,
                cond_variables=['land_sea_mask','geopotential_at_surface'],data_root=root,**fixtures.NativeAETests().model_config())
            for projection in base.decoder.cond_proj:
                torch.nn.init.normal_(projection.weight,std=.01)
            self.compare_ae(base)

    def test_sharded_loss_matches_dj_loss_and_cross_boundary_gradients(self):
        x=torch.randn(1,3,3,17,11,dtype=torch.float64,requires_grad=True)
        y=x.detach().clone().requires_grad_(True)
        target=torch.randn_like(x)
        latitude=torch.linspace(90,-90,17)
        settings=dict(objective='dj',spatial_weight=.05,temporal_weight=.05,laplacian_weight=.05,loss_channel_chunk=2)
        expected=reconstruction_objective(x,target,latitude,settings)
        pred=LatitudeVolume.from_tensor(y,DEVICES,cuts=(0,5,9,13,17))
        truth=LatitudeVolume.from_tensor(target,DEVICES)
        actual=spatial_objective(pred,truth,latitude,settings)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
        expected.backward(); actual.backward()
        torch.testing.assert_close(x.grad,y.grad,atol=1e-7,rtol=2e-5)

    def test_checkpointing_preserves_sharded_dropout_and_noise(self):
        cfg=fixtures.NativeAETests().model_config(); cfg['dropout']=.1
        base=NativeAutoencoder(input_shape=(2,17,32),in_channels=1,out_ch=1,**cfg).double()
        a=SpatialAutoencoder(base,DEVICES,checkpointing=False)
        b=SpatialAutoencoder(copy.deepcopy(base),DEVICES,checkpointing=True)
        x=torch.randn(1,1,2,17,32,dtype=torch.float64)
        torch.manual_seed(123); first,_=a(a.shard_input(x),latent_noise_std=.02)
        gather(first).square().mean().backward()
        torch.manual_seed(123); second,_=b(b.shard_input(x),latent_noise_std=.02)
        gather(second).square().mean().backward()
        torch.testing.assert_close(gather(first),gather(second),atol=1e-12,rtol=1e-12)
        for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
            torch.testing.assert_close(p.grad,q.grad,atol=1e-11,rtol=1e-10,msg=name)


if __name__=='__main__':
    unittest.main()
