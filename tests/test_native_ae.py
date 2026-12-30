import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import torch
import yaml

from ae.native import NativeAutoencoder,NativeWindows,BoundaryConv3d,native_loss,output_directory_lock


class NativeAETests(unittest.TestCase):
    def test_directory_lock_excludes_another_process_and_releases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            # Old advisory-lock files from the failed launcher are harmless.
            (root/'.run.lock').touch()
            command=[sys.executable,'-c',
                     'import sys; from ae.native import output_directory_lock; '
                     'with_lock = output_directory_lock(sys.argv[1]); with_lock.__enter__()',str(root)]
            with output_directory_lock(root):
                owner=json.loads((root/'.run.lock.d/owner.json').read_text())
                self.assertEqual(owner['pid'],os.getpid())
                result=subprocess.run(command,capture_output=True,text=True,timeout=30)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('output directory is locked',result.stderr)
                self.assertTrue((root/'.run.lock.d').exists())
            self.assertFalse((root/'.run.lock.d').exists())
            with output_directory_lock(root):
                pass

    def test_directory_lock_releases_on_failure_but_never_steals_stale_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            with self.assertRaisesRegex(ValueError,'test failure'):
                with output_directory_lock(root):
                    raise ValueError('test failure')
            self.assertFalse((root/'.run.lock.d').exists())
            (root/'.run.lock.d').mkdir()
            with self.assertRaisesRegex(RuntimeError,'owning job'):
                with output_directory_lock(root):
                    pass
            self.assertTrue((root/'.run.lock.d').exists())

    def make_data(self,root):
        np.save(root/'lat.npy',np.linspace(90,-90,17))
        np.save(root/'lon.npy',np.arange(32)*360/32)
        np.savez(root/'normalize_mean.npz',temperature=np.array([270.]))
        np.savez(root/'normalize_std.npz',temperature=np.array([10.]))
        for split,year in [('train',2018),('val',2019)]:
            (root/split).mkdir()
            with h5py.File(root/split/'static.h5','w') as handle:
                handle['land_sea_mask']=np.zeros((17,32))
            for i in range(4):
                with h5py.File(root/split/f'{year}_{i:04d}.h5','w') as handle:
                    group=handle.create_group('input')
                    group['time']=np.bytes_(str(np.datetime64(f'{year}-01-01')+np.timedelta64(6*i,'h')))
                    group['temperature']=np.random.default_rng(i).normal(270,10,(17,32)).astype('f4')

    def model_config(self):
        return dict(hid_channels=[4,8],hid_blocks=[1,1],z_channels=4,
                    downsample_strides=[[2,2,2]],gradient_checkpointing=True,decoder_extra_blocks=0)

    def test_native_odd_grid_reconstruction_and_gradient(self):
        model=NativeAutoencoder(input_shape=(2,17,32),in_channels=1,out_ch=1,**self.model_config())
        x=torch.randn(1,1,2,17,32)
        prediction,z=model(x)
        self.assertEqual(prediction.shape,x.shape)
        self.assertEqual(z.shape[1:],model.latent_shape)
        loss,_=native_loss(prediction,x,torch.linspace(90,-90,17))
        loss.backward()
        self.assertTrue(torch.isfinite(model.encoder.conv_in.weight.grad).all())

    def test_periodic_convolution(self):
        conv=BoundaryConv3d(1,1,3,padding=1,bias=False)
        with torch.no_grad():
            conv.weight.fill_(1.)
        x=torch.zeros(1,1,2,3,8)
        x[...,-1]=1
        self.assertTrue((conv(x)[...,0]>0).all())

    def test_full_native_geometry(self):
        config=yaml.safe_load(Path('configs/native_ae.yaml').read_text())
        model=NativeAutoencoder(input_shape=(4,721,1440),in_channels=69,out_ch=69,**config['model'])
        self.assertEqual(model.padded_shape,(4,728,1440))
        self.assertEqual(model.latent_shape,(32,2,91,180))

    def test_filename_gaps_do_not_form_windows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); self.make_data(root)
            (root/'train/2018_0001.h5').unlink()
            dataset=NativeWindows(root,'train',['temperature'],2,(17,32))
            self.assertEqual(len(dataset),1)
            self.assertEqual(dataset.windows[0][0].name,'2018_0002.h5')

    def test_sequences_ignore_static_and_reject_bad_times(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); self.make_data(root)
            dataset=NativeWindows(root,'train',['temperature'],2,(17,32))
            self.assertEqual(len(dataset),3)
            self.assertEqual(dataset[0].shape,(1,2,17,32))
            with h5py.File(root/'train/2018_0001.h5','a') as handle:
                del handle['input/time']
                handle['input/time']=np.bytes_('2018-01-01T07:00:00')
            with self.assertRaisesRegex(ValueError,'six-hour'):
                dataset[0]

    def test_training_resume_and_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); self.make_data(root)
            (root/'variables.yaml').write_text('variables: [temperature]\n')
            cfg=dict(variables_config=str(root/'variables.yaml'),seed=42,frames=2,native_shape=[17,32],
                     model=self.model_config(),training=dict(epochs=2,steps_per_epoch=1,accumulation=1,
                     val_windows=1,learning_rate=0.001,spatial_weight=0.05,temporal_weight=0.05,checkpoint_every=1))
            config=root/'config.yaml'; config.write_text(yaml.safe_dump(cfg))
            command=[sys.executable,'scripts/train_native_ae.py','--config',str(config),'--data-root',str(root),
                     '--output-dir',str(root/'out'),'--device','cpu','--precision','fp32']
            result=subprocess.run(command,capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            history=[json.loads(line) for line in (root/'out/history.jsonl').read_text().splitlines()]
            self.assertEqual([r['epoch'] for r in history],[1,2])
            # Exercise resumption from an optimizer-step checkpoint before epoch validation.
            state=torch.load(root/'out/last.pt',weights_only=False)
            state['epoch'],state['step']=1,1
            torch.save(state,root/'out/last.pt')
            result=subprocess.run(command+['--resume'],capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            result=subprocess.run(command+['--resume','--evaluate-only'],capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            report=json.loads((root/'out/reconstruction_validation.json').read_text())
            self.assertTrue(np.isfinite(report['loss']))


if __name__=='__main__':
    unittest.main()
