"""Standalone single-file MoE model — for HF Hub publication.

Bundles the architecture from `model/*.py` + `moe/permute_bmm.py` into one
self-contained file that depends only on stdlib + torch + (optional)
flash_attn_volta. Drop into a HF repo as `model.py` and load with
`safetensors.torch.load_file(model.safetensors)` + `MoEModel.load_state_dict`.

The original training package keeps the modular layout under `model/`; this
file is the publication target only.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================ Config ============================

@dataclass
class MoEModelConfig:
    vocab_size: int = 48000
    d_model: int = 512
    n_layers: int = 12
    n_q_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    rope_partial: int = 32
    rope_theta: float = 10000.0
    d_ff: int = 1280
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    top_k: int = 2
    moe_first_layer: int = 1
    router_z_coef: float = 1e-3
    router_aux_coef: float = 1e-4
    bias_update_rate: float = 1e-3
    max_seq_len: int = 2048
    tie_embeddings: bool = True
    rms_eps: float = 1e-6
    init_std: float = 0.02
    mup_base_d: int = 512
    attn_backend: str = "sdpa"
    moe_backend: str = "bmm"
    smear_gate: bool = True

    def as_dict(self):
        return asdict(self)


def small_config(**overrides) -> MoEModelConfig:
    cfg = MoEModelConfig()
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(f"unknown config key: {k}")
        setattr(cfg, k, v)
    return cfg


# ============================ Norms ============================

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x32 = x.float()
        rms = x32.pow(2).mean(dim=-1, keepdim=True).add_(self.eps).rsqrt_()
        return (x32 * rms).to(dtype) * self.weight


class QKNorm(nn.Module):
    def __init__(self, n_heads, head_dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_heads, head_dim))
        self.gain = nn.Parameter(torch.ones(n_heads, 1))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x32 = x.float()
        rms = x32.pow(2).mean(dim=-1, keepdim=True).add_(self.eps).rsqrt_()
        out = (x32 * rms).to(dtype)
        return out * self.weight.view(1, 1, *self.weight.shape) * \
               self.gain.view(1, 1, *self.gain.shape)


# ============================ RoPE ============================

def _build_cos_sin(seq_len, dim, theta, device, dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().repeat_interleave(2, dim=-1)
    sin = freqs.sin().repeat_interleave(2, dim=-1)
    return cos.to(dtype), sin.to(dtype)


def _rotate_half_pairs(x):
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class PartialRoPE(nn.Module):
    def __init__(self, head_dim, rope_dim, max_seq_len, theta=10000.0):
        super().__init__()
        assert rope_dim <= head_dim and rope_dim % 2 == 0
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        cos, sin = _build_cos_sin(max_seq_len, rope_dim, theta, "cpu", torch.float32)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, q, k, position_ids=None):
        S = q.size(1)
        if position_ids is None:
            cos = self.cos_cached[:S].to(q.dtype)
            sin = self.sin_cached[:S].to(q.dtype)
        else:
            cos = self.cos_cached[position_ids].to(q.dtype)
            sin = self.sin_cached[position_ids].to(q.dtype)
        if cos.dim() == 2:
            cos = cos.view(1, S, 1, self.rope_dim)
            sin = sin.view(1, S, 1, self.rope_dim)
        else:
            cos = cos.view(cos.size(0), S, 1, self.rope_dim)
            sin = sin.view(sin.size(0), S, 1, self.rope_dim)
        def _apply(x):
            x_rot = x[..., :self.rope_dim]
            x_pass = x[..., self.rope_dim:]
            x_rot = x_rot * cos + _rotate_half_pairs(x_rot) * sin
            return torch.cat([x_rot, x_pass], dim=-1)
        return _apply(q), _apply(k)


# ============================ Attention ============================

def _repeat_kv(x, n_rep):
    if n_rep == 1: return x
    B, S, H, D = x.shape
    return x[:, :, :, None, :].expand(B, S, H, n_rep, D).reshape(B, S, H * n_rep, D)


class GQAAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_q, self.n_kv, self.d_h = cfg.n_q_heads, cfg.n_kv_heads, cfg.head_dim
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
            self.smear = nn.Parameter(torch.ones(self.n_kv))
        else:
            self.smear = None

    def forward(self, x, attn_mask=None):
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_q, self.d_h)
        k = self.k_proj(x).view(B, S, self.n_kv, self.d_h)
        v = self.v_proj(x).view(B, S, self.n_kv, self.d_h)
        q = self.q_norm(q); k = self.k_norm(k)
        q, k = self.rope(q, k)
        if self.smear is not None:
            v = v * self.smear.view(1, 1, self.n_kv, 1)
        qh = q.transpose(1, 2)
        kh = _repeat_kv(k, self.n_rep).transpose(1, 2)
        vh = _repeat_kv(v, self.n_rep).transpose(1, 2)
        out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=(attn_mask is None))
        out = out.transpose(1, 2).contiguous().view(B, S, self.n_q * self.d_h)
        return self.o_proj(out)


# ============================ Experts / Router / MoE ============================

class SwiGLUExpert(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up   = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class SigmoidRouter(nn.Module):
    def __init__(self, d_model, n_experts, top_k,
                 z_coef=1e-3, aux_coef=1e-4, bias_update_rate=1e-3):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.w = nn.Parameter(torch.zeros(n_experts, d_model))
        nn.init.normal_(self.w, std=0.02)
        self.register_buffer("bias", torch.zeros(n_experts))
        self.z_coef = z_coef
        self.aux_coef = aux_coef
        self.bias_update_rate = bias_update_rate

    def forward(self, x_flat):
        x32 = x_flat.float()
        logits = F.linear(x32, self.w.float())
        scores = torch.sigmoid(logits)
        sel_logits = logits + self.bias.float().unsqueeze(0)
        topk_sel, topk_idx = torch.topk(sel_logits, k=self.top_k, dim=-1)
        topk_weight = scores.gather(-1, topk_idx)
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-9)
        lse = torch.logsumexp(logits, dim=-1)
        z_loss = (lse ** 2).mean()
        with torch.no_grad():
            one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).sum(dim=1)
        p_i = scores.mean(dim=0)
        f_i_grad = one_hot.float().mean(dim=0)
        aux_loss = self.n_experts * (f_i_grad * p_i).sum()
        with torch.no_grad():
            counts = one_hot.sum(dim=0).float()
            cv = counts.std() / counts.mean().clamp_min(1.0)
            p_avg = scores.mean(dim=0).clamp_min(1e-9)
            p_avg = p_avg / p_avg.sum()
            entropy = -(p_avg * p_avg.log()).sum() / torch.log(torch.tensor(2.0, device=p_avg.device))
        return topk_idx, topk_weight, {"z_loss": z_loss, "aux_loss": aux_loss,
                                       "counts": counts, "router_cv": cv,
                                       "router_entropy_bits": entropy}

    @torch.no_grad()
    def step_bias_update(self, counts):
        target = counts.sum() / self.n_experts
        sign = torch.sign(target - counts.float())
        self.bias.add_(sign * self.bias_update_rate)


def _moe_dispatch_bmm(x, topk_idx, topk_weight, experts):
    N, K = topk_idx.shape
    flat_expert = topk_idx.reshape(-1)
    flat_weight = topk_weight.reshape(-1).to(x.dtype)
    flat_token  = torch.arange(N, device=x.device).repeat_interleave(K)
    order = torch.argsort(flat_expert, stable=False)
    flat_expert_s = flat_expert[order]
    flat_token_s  = flat_token[order]
    flat_weight_s = flat_weight[order]
    n_experts = len(experts)
    counts = torch.bincount(flat_expert_s, minlength=n_experts)
    offsets = torch.cumsum(counts, dim=0)
    out = torch.zeros_like(x)
    offsets_cpu = offsets.cpu().tolist()
    counts_cpu = counts.cpu().tolist()
    start = 0
    x_dust = x[:1]
    for e in range(n_experts):
        y_dust = experts[e](x_dust)
        out.index_add_(0, flat_token[:1], (y_dust * 0.0).to(out.dtype))
        end = offsets_cpu[e]
        if counts_cpu[e] == 0:
            start = end; continue
        tok_idx = flat_token_s[start:end]
        w = flat_weight_s[start:end].unsqueeze(-1)
        x_e = x.index_select(0, tok_idx)
        y_e = experts[e](x_e)
        out.index_add_(0, tok_idx, (y_e * w).to(out.dtype))
        start = end
    return out


class MoEFFN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_routed = cfg.n_routed_experts
        self.n_shared = cfg.n_shared_experts
        self.routed_experts = nn.ModuleList(
            [SwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(self.n_routed)]
        )
        self.shared_expert = SwiGLUExpert(cfg.d_model, cfg.d_ff) if self.n_shared > 0 else None
        self.router = SigmoidRouter(d_model=cfg.d_model, n_experts=self.n_routed,
                                    top_k=cfg.top_k, z_coef=cfg.router_z_coef,
                                    aux_coef=cfg.router_aux_coef,
                                    bias_update_rate=cfg.bias_update_rate)

    def forward(self, x):
        B, S, d = x.shape
        x_flat = x.reshape(B * S, d)
        topk_idx, topk_weight, aux = self.router(x_flat)
        y_routed = _moe_dispatch_bmm(x_flat, topk_idx, topk_weight, self.routed_experts)
        if self.shared_expert is not None:
            y = y_routed + self.shared_expert(x_flat)
        else:
            y = y_routed
        return y.view(B, S, d), aux


# ============================ Block ============================

class Block(nn.Module):
    def __init__(self, cfg, layer_idx):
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
            self.ffn = SwiGLUExpert(cfg.d_model, cfg.d_ff)

    def forward(self, x, attn_mask=None):
        x = x + self.attn(self.attn_norm(x), attn_mask=attn_mask)
        if self.is_moe:
            y, aux = self.ffn(self.ffn_norm(x))
            return x + y, aux
        else:
            return x + self.ffn(self.ffn_norm(x)), None


# ============================ Top-level model ============================

class MoEModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.mup_scale = math.sqrt(cfg.mup_base_d / cfg.d_model)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        cfg = self.cfg
        if isinstance(m, nn.Linear):
            with torch.no_grad():
                nn.init.orthogonal_(m.weight)
                fan_in = m.weight.size(1)
                m.weight.mul_(1.0 / math.sqrt(fan_in) * math.sqrt(m.weight.size(0)))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=cfg.init_std)

    def forward(self, input_ids, labels=None, return_aux=True):
        x = self.embed(input_ids)
        aux_total = {"z_loss": 0.0, "aux_loss": 0.0,
                     "router_cv_sum": 0.0, "router_entropy_sum": 0.0,
                     "n_moe": 0, "counts_per_layer": []}
        for blk in self.blocks:
            x, aux = blk(x)
            if aux is not None:
                aux_total["z_loss"] = aux_total["z_loss"] + aux["z_loss"]
                aux_total["aux_loss"] = aux_total["aux_loss"] + aux["aux_loss"]
                aux_total["router_cv_sum"] = aux_total["router_cv_sum"] + aux["router_cv"].detach()
                aux_total["router_entropy_sum"] = aux_total["router_entropy_sum"] + aux["router_entropy_bits"].detach()
                aux_total["n_moe"] += 1
                aux_total["counts_per_layer"].append(aux["counts"].detach())
        x = self.final_norm(x)
        if self.lm_head is None:
            logits = F.linear(x, self.embed.weight)
        else:
            logits = self.lm_head(x)
        logits = logits * self.mup_scale
        loss = None
        if labels is not None:
            V = logits.size(-1)
            lg = logits.reshape(-1, V)
            tg = labels.reshape(-1).long()
            n_total = tg.size(0)
            CHUNK = 4096
            loss = lg.new_zeros((), dtype=torch.float32)
            for i in range(0, n_total, CHUNK):
                lg_i = lg[i:i+CHUNK].float()
                tg_i = tg[i:i+CHUNK]
                w = (lg_i.size(0) / n_total)
                ce_i = F.cross_entropy(lg_i, tg_i, ignore_index=-100, reduction="mean")
                loss = loss + ce_i * w
        if return_aux:
            n_moe = max(1, aux_total["n_moe"])
            aux_total["router_cv"] = aux_total["router_cv_sum"] / n_moe
            aux_total["router_entropy_bits"] = aux_total["router_entropy_sum"] / n_moe
            return logits, loss, aux_total
        return logits, loss

    @torch.no_grad()
    def step_router_biases(self, counts_per_layer):
        i = 0
        for blk in self.blocks:
            if blk.is_moe:
                blk.ffn.router.step_bias_update(counts_per_layer[i])
                i += 1

    def num_parameters(self, only_active=False):
        if not only_active:
            return sum(p.numel() for p in self.parameters())
        total = 0
        for n, p in self.named_parameters():
            if "routed_experts" in n:
                total += int(p.numel() * self.cfg.top_k / self.cfg.n_routed_experts)
            else:
                total += p.numel()
        return total


if __name__ == "__main__":
    # quick standalone smoke
    cfg = small_config()
    m = MoEModel(cfg)
    print(f"params total {m.num_parameters()/1e6:.2f} M  active {m.num_parameters(only_active=True)/1e6:.2f} M")
    ids = torch.randint(0, cfg.vocab_size, (2, 64))
    logits, loss, aux = m(ids, labels=ids)
    print(f"logits {tuple(logits.shape)}  loss {loss.item():.3f}  router_cv {aux['router_cv'].item():.3f}")
