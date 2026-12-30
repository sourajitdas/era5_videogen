import copy
import unittest

import torch

from ae.native_offload import CPUAccumulatedAdamW


class CPUOffloadTests(unittest.TestCase):
    def test_three_updates_four_microbatches_match_adamw(self):
        torch.manual_seed(124)
        reference=torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.SiLU(),torch.nn.Linear(5,2)).double()
        actual=copy.deepcopy(reference)
        expected_optimizer=torch.optim.AdamW(reference.parameters(),lr=.003,betas=(.9,.95),weight_decay=0.,foreach=False)
        offloaded=CPUAccumulatedAdamW(actual.named_parameters(),lr=.003,betas=(.9,.95))
        for _ in range(3):
            expected_optimizer.zero_grad(set_to_none=True)
            for micro in range(4):
                data=torch.randn(7,3,dtype=torch.float64)
                truth=torch.randn(7,2,dtype=torch.float64)
                ((reference(data)-truth).square().mean()/4).backward()
                ((actual(data)-truth).square().mean()/4).backward()
                offloaded.accumulate()
                self.assertEqual(offloaded.microbatches,micro+1)
                self.assertTrue(all(p.grad is None for p in actual.parameters()))
                # Weights must remain unchanged until the entire global batch.
                for p,q in zip(reference.parameters(),actual.parameters()):
                    torch.testing.assert_close(p,q,atol=0,rtol=0)
            norm=torch.nn.utils.clip_grad_norm_(reference.parameters(),.1,error_if_nonfinite=True,foreach=False)
            expected_optimizer.step()
            actual_norm=offloaded.step(.1)
            torch.testing.assert_close(actual_norm,norm,atol=1e-14,rtol=1e-14)
            for p,q in zip(reference.parameters(),actual.parameters()):
                torch.testing.assert_close(p,q,atol=1e-14,rtol=1e-14)
            self.assertEqual(offloaded.microbatches,0)
            self.assertTrue(all(p.grad is None for p in offloaded.masters))
        self.assertTrue(all(value.device.type=='cpu'
            for state in offloaded.optimizer.state.values() for value in state.values()
            if isinstance(value,torch.Tensor)))

    def test_accumulation_owns_its_cpu_storage(self):
        p=torch.nn.Parameter(torch.tensor([2.]))
        optimizer=CPUAccumulatedAdamW([('weight',p)],lr=.001,betas=(.9,.95))
        gradient=torch.tensor([3.]); p.grad=gradient
        optimizer.accumulate(); gradient.zero_()
        torch.testing.assert_close(optimizer.masters[0].grad,torch.tensor([3.]))
        with torch.no_grad(): p.zero_()
        torch.testing.assert_close(optimizer.masters[0],torch.tensor([2.]))

    def test_missing_gradient_rejected_before_partial_offload(self):
        model=torch.nn.Linear(2,1)
        optimizer=CPUAccumulatedAdamW(model.named_parameters(),lr=.001,betas=(.9,.95))
        model.weight.grad=torch.ones_like(model.weight)
        with self.assertRaisesRegex(RuntimeError,'missing gradients'):
            optimizer.accumulate()
        self.assertIsNotNone(model.weight.grad)
        self.assertTrue(all(p.grad is None for p in optimizer.masters))

    def test_empty_step_and_nonfinite_gradients_rejected(self):
        p=torch.nn.Parameter(torch.tensor([2.]))
        optimizer=CPUAccumulatedAdamW([('weight',p)],lr=.001,betas=(.9,.95))
        with self.assertRaisesRegex(RuntimeError,'accumulate gradients'):
            optimizer.step(5.)
        p.grad=torch.tensor([float('nan')]); optimizer.accumulate()
        with self.assertRaises(RuntimeError):
            optimizer.step(5.)
        torch.testing.assert_close(p,torch.tensor([2.]))


if __name__=='__main__':
    unittest.main()
