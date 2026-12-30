import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np
import torch
import yaml

from ae.native import NativeAutoencoder, NativeWindows, reconstruction_objective, training_order
from ae.train import autoencoder_loss
import test_native_ae as fixtures


class FullNativeTests(unittest.TestCase):
    def test_submission_creates_logs_and_serial_dependencies(self):
        script=Path('scripts/submit_native_ae_full_nersc.sh').resolve()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'bin').mkdir()
            fake=root/'bin/sbatch'
            fake.write_text('#!'+sys.executable+'\n'
                'import json,os,sys\nfrom pathlib import Path\n'
                'root=Path(os.environ["ERA5_VIDEOGEN_REPO_DIR"])\n'
                'assert (root/"logs/native_ae/full32_dj").is_dir()\n'
                'path=root/"submitted.jsonl"\n'
                'n=len(path.read_text().splitlines()) if path.exists() else 0\n'
                'with path.open("a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
                'print(100+n)\n')
            fake.chmod(0o755)
            env={**os.environ,'ERA5_VIDEOGEN_REPO_DIR':str(root),'PATH':str(root/'bin')+os.pathsep+os.environ['PATH']}
            result=subprocess.run(['bash',str(script),'3','outputs/test'],env=env,capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            submissions=[json.loads(row) for row in (root/'submitted.jsonl').read_text().splitlines()]
            self.assertFalse(any(arg.startswith('--dependency') for arg in submissions[0]))
            self.assertIn('--dependency=afterok:100',submissions[1])
            self.assertIn('--dependency=afterok:101',submissions[2])

    def test_full_dj_configuration_native_meta_geometry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'train').mkdir()
            with h5py.File(root/'train/static.h5','w') as handle:
                handle['land_sea_mask']=np.zeros((721,1440),dtype='f4')
                handle['geopotential_at_surface']=np.zeros((721,1440),dtype='f4')
            np.savez(root/'normalize_mean.npz',land_sea_mask=[.5],geopotential_at_surface=[0.])
            np.savez(root/'normalize_std.npz',land_sea_mask=[.5],geopotential_at_surface=[1.])
            cfg=yaml.safe_load(Path('configs/native_ae_full.yaml').read_text())
            with torch.device('meta'):
                model=NativeAutoencoder(input_shape=(32,721,1440),in_channels=69,out_ch=69,data_root=root,**cfg['model'])
            self.assertEqual(model.padded_shape,(32,724,1440))
            self.assertEqual(model.latent_shape,(128,8,181,360))
            self.assertGreater(sum(x.numel() for x in model.parameters()),400000000)
            self.assertLess(sum(x.numel() for x in model.parameters()),500000000)

    def test_complete_archive_has_58409_cross_year_windows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            fixtures.NativeAETests().make_data(root)
            files=[]
            for year in range(1979,2019):
                days=int((np.datetime64(f'{year+1}-01-01')-np.datetime64(f'{year}-01-01'))/np.timedelta64(1,'D'))
                files.extend(root/'train'/f'{year}_{i:04d}.h5' for i in range(days*4))
            with mock.patch.object(Path,'glob',return_value=files):
                dataset=NativeWindows(root,'train',['temperature'],32,(17,32),cross_year_windows=True)
            self.assertEqual(dataset.dynamic_frames,58440)
            self.assertEqual(len(dataset),58409)
            self.assertTrue(any(window[0].name[:4]!=window[-1].name[:4] for window in dataset.windows))

    def test_cross_year_windows_have_actual_six_hour_continuity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); fixtures.NativeAETests().make_data(root)
            (root/'train/2017_0000.h5').touch()  # establishes the filename index origin
            with h5py.File(root/'train/2017_1459.h5','w') as handle:
                group=handle.create_group('input')
                group['time']=np.bytes_('2017-12-31T18:00:00')
                group['temperature']=np.full((17,32),270,dtype='f4')
            dataset=NativeWindows(root,'train',['temperature'],2,(17,32),cross_year_windows=True)
            self.assertEqual(len(dataset),4)
            self.assertEqual(dataset[0].shape,(1,2,17,32))

    def test_full_order_is_permutation_and_restart_suffix_is_exact(self):
        settings=dict(epoch_mode='full')
        first=training_order(53,42,0,settings)
        self.assertEqual(sorted(first),list(range(53)))
        self.assertNotEqual(first,training_order(53,42,1,settings))
        self.assertEqual(first[17:],training_order(53,42,0,settings)[17:])

    def test_chunked_dj_loss_and_gradients_match_original(self):
        pred=torch.randn(1,3,2,5,8,requires_grad=True)
        target=torch.randn_like(pred)
        latitude=torch.linspace(-90,90,5)
        settings=dict(objective='dj',spatial_weight=.05,temporal_weight=.05,laplacian_weight=.05,loss_channel_chunk=1)
        actual=reconstruction_objective(pred,target,latitude,settings)
        weights=torch.cos(torch.deg2rad(latitude)).clamp_min(0).view(1,1,1,-1,1)
        expected,_=autoencoder_loss(pred,target,weights=weights,train_cfg=dict(variance_normalized_mse=True,
            variance_epsilon=.01,spatial_gradient_loss_weight=.05,temporal_difference_loss_weight=.05,laplacian_loss_weight=.05))
        torch.testing.assert_close(actual,expected)
        ga=torch.autograd.grad(actual,pred,retain_graph=True)[0]
        ge=torch.autograd.grad(expected,pred)[0]
        torch.testing.assert_close(ga,ge,atol=1e-6,rtol=1e-5)

    def test_surface_conditioning_is_native_and_checkpointed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); fixtures.NativeAETests().make_data(root)
            with h5py.File(root/'train/static.h5','a') as handle:
                handle['geopotential_at_surface']=np.ones((17,32),dtype='f4')
            np.savez(root/'normalize_mean.npz',temperature=[270.],land_sea_mask=[.5],geopotential_at_surface=[0.])
            np.savez(root/'normalize_std.npz',temperature=[10.],land_sea_mask=[.5],geopotential_at_surface=[1.])
            cfg=fixtures.NativeAETests().model_config()
            model=NativeAutoencoder(input_shape=(2,17,32),in_channels=1,out_ch=1,
                cond_variables=['land_sea_mask','geopotential_at_surface'],data_root=root,**cfg)
            pred,z=model(torch.randn(1,1,2,17,32))
            self.assertEqual(pred.shape,(1,1,2,17,32))
            self.assertEqual(model.surface_fields.shape,(1,2,18,32))
            self.assertIn('surface_fields',model.state_dict())
            pred.square().mean().backward()
            self.assertTrue(torch.isfinite(model.decoder.cond_proj[0].weight.grad).all())

    def test_full_pass_partial_accumulation_archive_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); fixture=fixtures.NativeAETests(); fixture.make_data(root)
            (root/'variables.yaml').write_text('variables: [temperature]\n')
            model=fixture.model_config(); model['dropout']=0.1
            cfg=dict(variables_config=str(root/'variables.yaml'),seed=42,frames=2,native_shape=[17,32],
                memory=dict(conv_tile_rows=3,checkpoint_stages=True,virtual_input_padding=True),
                cross_year_windows=True,expected_train_frames=4,expected_train_windows=3,model=model,
                training=dict(epoch_mode='full',epochs=5,accumulation=2,val_windows=1,learning_rate=.001,
                    spatial_weight=.05,temporal_weight=.05,objective='dj',loss_channel_chunk=1,
                    latent_noise_std=.02,checkpoint_seconds=600,archive_every_epochs=5,log_every_steps=1))
            config=root/'full.yaml'; config.write_text(yaml.safe_dump(cfg))
            base=[sys.executable,'scripts/train_native_ae_full.py','--config',str(config),'--data-root',str(root),
                  '--device','cpu','--precision','fp32']
            def run(directory,options=()):
                result=subprocess.run(base+['--output-dir',str(root/directory)]+list(options),capture_output=True,text=True,timeout=120)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            run('preflight',['--preflight-only'])
            self.assertFalse((root/'preflight/last.pt').exists())
            run('reference')
            run('resumed',['--profile-steps','1'])
            state=torch.load(root/'resumed/last.pt',weights_only=False)
            self.assertEqual(state['cursor'],2)
            self.assertEqual(state['epoch'],0)
            self.assertTrue((root/'resumed/profile.json').exists())
            run('resumed',['--resume'])
            a=torch.load(root/'reference/last.pt',weights_only=False)
            b=torch.load(root/'resumed/last.pt',weights_only=False)
            self.assertEqual(b['epoch'],5)
            self.assertEqual(b['global_step'],10)  # ceil(3/2) updates per full epoch
            for name in a['weights']:
                torch.testing.assert_close(a['weights'][name],b['weights'][name],atol=0,rtol=0)
            self.assertEqual(a['scheduler'],b['scheduler'])
            archives=list((root/'resumed/checkpoints').glob('*.pt'))
            self.assertEqual([p.name for p in archives],['epoch_0005.pt'])
            self.assertTrue((root/'resumed/previous.pt').exists())
            rows=[json.loads(x) for x in (root/'resumed/history.jsonl').read_text().splitlines()]
            self.assertEqual([r['windows_seen'] for r in rows if r['phase']=='epoch_end'],[3]*5)
            run('resumed',['--evaluate-only'])
            self.assertTrue((root/'resumed/reconstruction_validation.json').exists())
            cfg['training'].update(learning_rate=0.,eta_min=0.,early_stopping_patience=1,early_stopping_min_delta=0.)
            stopping=root/'early.yaml'; stopping.write_text(yaml.safe_dump(cfg))
            run('early',['--config',str(stopping)])
            complete=json.loads((root/'early/TRAINING_COMPLETE.json').read_text())
            self.assertEqual(complete['reason'],'early_stopping')
            self.assertEqual(complete['completed_epochs'],2)


if __name__=='__main__':
    unittest.main()
