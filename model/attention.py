import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import QKNorm
from .rope import PartialRoPE
from .config import ModelConfig


def _fav_available() -> bool:
    try:
        import flash_attn_volta  # noqa: F401
        return True
    except Exception:
        return False


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # x: (B, S, H_kv, D) -> (B, S, H_kv*n_rep, D)
    if n_rep == 1:
        return x
    B, S, H, D = x.shape
    return x[:, :, :, None, :].expand(B, S, H, n_rep, D).reshape(B, S, H * n_rep, D)


class GQAAttention(nn.Module):
    """Grouped-query attention + QK-norm/gain + SmearGate + partial RoPE.

    - q/k/v projections in (B,S,d_model) → (B,S,H,D)
    - QKNorm (RMSNorm + per-head gain) on q and k
    - PartialRoPE on q and k (first rope_dim channels of each head)
    - SmearGate: per-head learned scalar gate applied to V before attention
    - backend selectable: FAV / SDPA / manual
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.n_q = cfg.n_q_heads
        self.n_kv = cfg.n_kv_heads
        self.d_h = cfg.head_dim
        assert self.n_q % self.n_kv == 0
        self.n_rep = self.n_q // self.n_kv
        d = cfg.d_model

        self.q_proj = nn.Linear(d, self.n_q * self.d_h, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv * self.d_h, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv * self.d_h, bias=False)
        self.o_proj = nn.Linear(self.n_q * self.d_h, d, bias=False)

        self.q_norm = QKNorm(self.n_q, self.d_h, eps=cfg.rms_eps)
        self.k_norm = QKNorm(self.n_kv, self.d_h, eps=cfg.rms_eps)

        self.rope = PartialRoPE(self.d_h, cfg.rope_partial, cfg.max_seq_len, cfg.rope_theta)

        if cfg.smear_gate:
            # one learned scalar per kv head, applied to V (broadcast across D)
            self.smear = nn.Parameter(torch.ones(self.n_kv))
        else:
            self.smear = None

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_q, self.d_h)
        k = self.k_proj(x).view(B, S, self.n_kv, self.d_h)
        v = self.v_proj(x).view(B, S, self.n_kv, self.d_h)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rope(q, k)

        if self.smear is not None:
            v = v * self.smear.view(1, 1, self.n_kv, 1)

        backend = self.cfg.attn_backend
        if backend == "fav" and _fav_available() and x.is_cuda and x.dtype == torch.float16:
            from flash_attn_volta import flash_attn
            # FAV kernel expects (B,S,H,D) with H_q == H_kv, so repeat_kv first.
            k_r = _repeat_kv(k, self.n_rep)
            v_r = _repeat_kv(v, self.n_rep)
            out = flash_attn(q.contiguous(), k_r.contiguous(), v_r.contiguous(), causal=True)
            out = out.contiguous().view(B, S, self.n_q * self.d_h)
        else:
            # SDPA path -- transpose to (B, H, S, D)
            qh = q.transpose(1, 2)
            kh = _repeat_kv(k, self.n_rep).transpose(1, 2)
            vh = _repeat_kv(v, self.n_rep).transpose(1, 2)
            out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=(attn_mask is None))
            out = out.transpose(1, 2).contiguous().view(B, S, self.n_q * self.d_h)
        return self.o_proj(out)
