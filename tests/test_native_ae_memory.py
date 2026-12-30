import copy
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from ae.native import BoundaryConv3d, NativeAutoencoder
from ae.native_memory import StripedBoundaryConv3d, configure_native_memory
from unittest import mock
import test_native_ae as fixtures


class NativeMemoryTests(unittest.TestCase):
    def test_streamed_integer_upsample_outputs_and_gradients(self):
        for scale in ((1,2,2),(2,2,2),(2,1,1)):
            with self.subTest(scale=scale):
                reference=BoundaryConv3d(2,3,3,padding=1).double()
                striped=StripedBoundaryConv3d(2,3,3,padding=1).double()
                striped.tile_rows=2
                striped.load_state_dict(reference.state_dict())
                x=torch.randn(1,2,3,5,7,dtype=torch.float64,requires_grad=True)
                y=x.detach().clone().requires_grad_(True)
                a=reference(F.interpolate(x,scale_factor=scale,mode='nearest'))
                b=striped(y,source_scale=scale)
                torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
                a.square().mean().backward(); b.square().mean().backward()
                torch.testing.assert_close(x.grad,y.grad,atol=1e-12,rtol=1e-12)
                for p,q in zip(reference.parameters(),striped.parameters()):
                    torch.testing.assert_close(p.grad,q.grad,atol=1e-12,rtol=1e-12)

    def test_striped_output_does_not_concatenate_full_volume(self):
        conv=StripedBoundaryConv3d(1,1,3,padding=1).double()
        conv.tile_rows=2
        x=torch.randn(1,1,2,7,8,dtype=torch.float64,requires_grad=True)
        with mock.patch('ae.native_memory.torch.cat',side_effect=AssertionError('full concatenation')):
            output=conv(x)
            output.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_striped_convolution_outputs_and_gradients(self):
        for stride in ((1,1,1),(2,2,2),(1,2,1)):
            with self.subTest(stride=stride):
                reference=BoundaryConv3d(2,3,3,stride=stride,padding=1).double()
                striped=StripedBoundaryConv3d(2,3,3,stride=stride,padding=1).double()
                striped.tile_rows=2
                striped.load_state_dict(reference.state_dict())
                x=torch.randn(1,2,3,7,11,dtype=torch.float64,requires_grad=True)
                y=x.detach().clone().requires_grad_(True)
                a,b=reference(x),striped(y)
                torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
                a.square().mean().backward(); b.square().mean().backward()
                torch.testing.assert_close(x.grad,y.grad,atol=1e-12,rtol=1e-12)
                for p,q in zip(reference.parameters(),striped.parameters()):
                    torch.testing.assert_close(p.grad,q.grad,atol=1e-12,rtol=1e-12)

    def test_virtual_native_padding_matches_materialized_padding(self):
        reference=BoundaryConv3d(2,3,3,stride=2,padding=1).double()
        striped=StripedBoundaryConv3d(2,3,3,stride=2,padding=1).double()
        striped.load_state_dict(reference.state_dict())
        striped.virtual_shape=(4,8,12); striped.tile_rows=2
        x=torch.randn(1,2,3,7,11,dtype=torch.float64,requires_grad=True)
        y=x.detach().clone().requires_grad_(True)
        padded=F.pad(F.pad(x,(0,1,0,0,0,0),mode='circular'),(0,0,0,1,0,1),mode='replicate')
        a,b=reference(padded),striped(y)
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
        a.square().mean().backward(); b.square().mean().backward()
        torch.testing.assert_close(x.grad,y.grad,atol=1e-12,rtol=1e-12)

    def compare_models(self,reference):
        # Double precision separates execution-policy correctness from normal
        # shape-dependent floating-point rounding in convolution libraries.
        reference=reference.double()
        optimized=copy.deepcopy(reference)
        configure_native_memory(optimized,dict(conv_tile_rows=3,checkpoint_stages=True,virtual_input_padding=True))
        self.assertEqual(set(reference.state_dict()),set(optimized.state_dict()))
        x=torch.randn(1,1,2,17,32,dtype=torch.float64)
        reference.eval(); optimized.eval()
        with torch.no_grad():
            a,za=reference(x); b,zb=optimized(x)
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-9)
        torch.testing.assert_close(za,zb,atol=1e-10,rtol=1e-9)
        reference.train(); optimized.train()
        torch.manual_seed(123)
        a,_=reference(x,latent_noise_std=.02)
        a.square().mean().backward()
        torch.manual_seed(123)
        b,_=optimized(x,latent_noise_std=.02)
        b.square().mean().backward()
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-9)
        for (name,p),(other,q) in zip(reference.named_parameters(),optimized.named_parameters()):
            self.assertEqual(name,other)
            self.assertIsNotNone(p.grad,name)
            self.assertIsNotNone(q.grad,name)
            torch.testing.assert_close(p.grad,q.grad,atol=1e-10,rtol=1e-9,msg=name)

    def test_hierarchical_checkpointing_preserves_dropout_noise_and_gradients(self):
        cfg=fixtures.NativeAETests().model_config(); cfg['dropout']=.1
        model=NativeAutoencoder(input_shape=(2,17,32),in_channels=1,out_ch=1,**cfg)
        self.compare_models(model)

    def test_conditioned_decoder_checkpoint_gradients(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); fixtures.NativeAETests().make_data(root)
            with h5py.File(root/'train/static.h5','a') as handle:
                handle['geopotential_at_surface']=np.ones((17,32),dtype='f4')
            np.savez(root/'normalize_mean.npz',temperature=[270.],land_sea_mask=[.5],geopotential_at_surface=[0.])
            np.savez(root/'normalize_std.npz',temperature=[10.],land_sea_mask=[.5],geopotential_at_surface=[1.])
            cfg=fixtures.NativeAETests().model_config(); cfg['dropout']=.1
            model=NativeAutoencoder(input_shape=(2,17,32),in_channels=1,out_ch=1,data_root=root,
                cond_variables=['land_sea_mask','geopotential_at_surface'],**cfg)
            for projection in model.decoder.cond_proj:
                torch.nn.init.normal_(projection.weight,std=.01)
            self.compare_models(model)


if __name__=='__main__':
    unittest.main()
