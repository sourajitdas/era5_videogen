"""CPU gradient accumulation and AdamW for the spatial feasibility profile."""
import torch


OPTIMIZER_ENGINE = 'cpu_adamw_accumulation_v1'


class CPUAccumulatedAdamW:
    """Keep device weights, but accumulate and update CPU master parameters.

    Call accumulate() after EACH backward, then step() after the desired number
    of microbatches. The caller scales each loss by the accumulation count.
    Device gradients exist during backward, but are released before the next
    forward. Copies are blocking so no CPU update races an outstanding transfer.
    This profiling helper does not implement production checkpoint/resume.
    """

    def __init__(self, named_parameters, *, lr, betas, weight_decay=0.):
        self.parameters = [(name, p) for name, p in named_parameters if p.requires_grad]
        if not self.parameters:
            raise ValueError('CPU optimizer requires trainable parameters')
        self.masters = [torch.nn.Parameter(p.detach().to(
            device='cpu', dtype=torch.float64 if p.dtype == torch.float64 else torch.float32,
            copy=True)) for _, p in self.parameters]
        self.optimizer = torch.optim.AdamW(
            self.masters, lr=lr, betas=betas, weight_decay=weight_decay, foreach=False)
        self.microbatches = 0

    @torch.no_grad()
    def accumulate(self):
        missing = [name for name, p in self.parameters if p.grad is None]
        if missing:
            raise RuntimeError(f'parameters missing gradients: {missing[:8]}')
        for (_, parameter), master in zip(self.parameters, self.masters):
            gradient = parameter.grad.detach().to(device='cpu', dtype=master.dtype, copy=True)
            parameter.grad = None
            if master.grad is None:
                master.grad = gradient
            else:
                master.grad.add_(gradient)
        self.microbatches += 1

    @torch.no_grad()
    def step(self, max_norm):
        if not self.microbatches:
            raise RuntimeError('accumulate gradients before the CPU optimizer step')
        if any(p.grad is not None for _, p in self.parameters):
            raise RuntimeError('offload every backward before the CPU optimizer step')
        norm = torch.nn.utils.clip_grad_norm_(
            self.masters, max_norm, error_if_nonfinite=True, foreach=False)
        self.optimizer.step()
        for (_, parameter), master in zip(self.parameters, self.masters):
            parameter.copy_(master)
        self.optimizer.zero_grad(set_to_none=True)
        self.microbatches = 0
        return norm
