import torch
import torch.nn as nn

from .attention import GQAAttention
from .config import ModelConfig
from .expert import make_dense_ffn
from .moe import MoEFFN
from .norm import RMSNorm


class Block(nn.Module):
    """Pre-norm decoder block. FFN is dense for layer index < moe_first_layer,
    else MoEFFN."""

    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.is_moe = layer_idx >= cfg.moe_first_layer
        if self.is_moe:
            self.ffn = MoEFFN(cfg)
        else:
            self.ffn = make_dense_ffn(cfg)

    def forward(self, x: torch.Tensor, attn_mask=None):
        x = x + self.attn(self.attn_norm(x), attn_mask=attn_mask)
        if self.is_moe:
            y, aux = self.ffn(self.ffn_norm(x))
            x = x + y
            return x, aux
        else:
            x = x + self.ffn(self.ffn_norm(x))
            return x, None
