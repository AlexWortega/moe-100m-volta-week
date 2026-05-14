import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class SwiGLUExpert(nn.Module):
    """SwiGLU FFN. Used both as the dense layer-0 FFN and as each MoE expert."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up   = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def make_dense_ffn(cfg: ModelConfig) -> nn.Module:
    return SwiGLUExpert(cfg.d_model, cfg.d_ff)
