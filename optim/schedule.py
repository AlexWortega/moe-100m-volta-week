"""WSD learning-rate schedule + EMA wrapper.

WSD = Warmup → Steady → Decay.
  - warmup over [0, w_steps]: linear from 0 to peak_lr
  - steady over [w_steps, decay_start]: constant peak_lr
  - decay over [decay_start, total_steps]: 1/sqrt(progress), reaching min_lr
"""
import math
import torch


class WSDSchedule:
    def __init__(self, peak_lr: float, warmup_steps: int, total_steps: int,
                 decay_frac: float = 0.2, min_lr: float = 1e-5):
        self.peak_lr = peak_lr
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = total_steps
        self.decay_start = max(self.warmup_steps + 1, int(total_steps * (1 - decay_frac)))
        self.min_lr = min_lr

    def lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.peak_lr * (step / self.warmup_steps)
        if step < self.decay_start:
            return self.peak_lr
        # square-root decay over [decay_start, total_steps]
        progress = (step - self.decay_start) / max(1, self.total_steps - self.decay_start)
        progress = min(1.0, progress)
        # sqrt-style ramp from peak_lr at progress=0 to min_lr at progress=1
        lr = self.peak_lr * (1.0 - math.sqrt(progress)) + self.min_lr * math.sqrt(progress)
        return max(lr, self.min_lr)

    def is_in_decay(self, step: int) -> bool:
        return step >= self.decay_start


class EMA:
    """Exponential-moving-average shadow weights. Only updated when activated
    (plan: late-only). Lives on the same device as the model."""
    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {}
        self.activated = False
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = p.detach().clone()

    @torch.no_grad()
    def activate(self, model: torch.nn.Module):
        self.activated = True
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n].copy_(p.detach())

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        if not self.activated:
            return
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            s = self.shadow[n]
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def swap_into(self, model: torch.nn.Module):
        """Copy shadow into model, returning the original weights so they can be
        restored later."""
        backup = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                backup[n] = p.detach().clone()
                p.copy_(self.shadow[n])
        return backup
