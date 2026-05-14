"""MoE block: router + dispatch + shared expert.

For each token x:
  - shared_expert(x) is added unconditionally
  - router picks top-K of N_routed experts; their weighted outputs are summed
"""
import torch
import torch.nn as nn

from .config import ModelConfig
from .expert import SwiGLUExpert
from .router import SigmoidRouter

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))  # parent of model/
from moe.permute_bmm import moe_dispatch


class MoEFFN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.n_routed = cfg.n_routed_experts
        self.n_shared = cfg.n_shared_experts
        self.routed_experts = nn.ModuleList(
            [SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(self.n_routed)]
        )
        self.shared_expert = SwiGLUExpert(cfg.d_model, cfg.d_ff) if self.n_shared > 0 else None
        self.router = SigmoidRouter(
            d_model=cfg.d_model,
            n_experts=self.n_routed,
            top_k=cfg.top_k,
            z_coef=cfg.router_z_coef,
            aux_coef=cfg.router_aux_coef,
            bias_update_rate=cfg.bias_update_rate,
        )

    def forward(self, x: torch.Tensor):
        # x: (B, S, d_model)
        B, S, d = x.shape
        x_flat = x.reshape(B * S, d)
        topk_idx, topk_weight, aux = self.router(x_flat)

        # routed experts
        y_routed = moe_dispatch(x_flat, topk_idx, topk_weight, self.routed_experts,
                                backend=self.cfg.moe_backend)
        # shared expert (always-on)
        if self.shared_expert is not None:
            y_shared = self.shared_expert(x_flat)
            y = y_routed + y_shared
        else:
            y = y_routed
        return y.view(B, S, d), aux
