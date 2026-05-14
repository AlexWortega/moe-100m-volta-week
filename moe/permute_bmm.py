"""MoE expert dispatch.

Two backends:
  - "bmm" : the torch baseline. Permute tokens by expert id, walk experts
            sequentially, apply each expert's SwiGLU FFN to its slice, scatter
            back with the topk weight. ~50 lines of clean torch.
  - "triton" : a Triton kernel that fuses the gather + per-expert grouped GEMM
            for the FIRST matmul (gate+up combined into one (d, 2*d_ff)
            matmul per expert). The down-projection still uses the bmm path,
            but it operates on already-permuted activations so there's no
            extra permutation cost. End result: 2 kernel launches per layer
            instead of ~3 N_experts + scatter.

The function `moe_dispatch` is the user-facing API. The backend is selected
by `MoEKernelChoice` at construction time of the MoE module; at runtime the
backend can be overridden via the env var MOE_BACKEND for benchmarking.

Shapes:
  x            : (N, d_model)
  topk_idx     : (N, K)
  topk_weight  : (N, K)
  experts      : nn.ModuleList of n_experts SwiGLUExpert
  → output      : (N, d_model)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MoEKernelChoice:
    backend: str = "bmm"      # "bmm" | "triton"


def available_backends() -> List[str]:
    out = ["bmm"]
    try:
        import triton  # noqa: F401
        out.append("triton")
    except Exception:
        pass
    return out


# -------------------- baseline: torch.bmm-style ------------------------------

def _dispatch_bmm(x: torch.Tensor,
                  topk_idx: torch.Tensor,
                  topk_weight: torch.Tensor,
                  experts: nn.ModuleList) -> torch.Tensor:
    """Permute by expert id, per-expert SwiGLU forward, scatter back.

    No padding, variable counts per expert. We touch each expert at most once.
    """
    N, K = topk_idx.shape
    d = x.size(-1)
    n_experts = len(experts)

    # Expand (N, K) into a list of (token_idx, expert_idx, slot_idx, weight)
    flat_expert = topk_idx.reshape(-1)               # (N*K,)
    flat_weight = topk_weight.reshape(-1).to(x.dtype)
    flat_token  = torch.arange(N, device=x.device).repeat_interleave(K)  # (N*K,)

    # Bucket-sort by expert
    order = torch.argsort(flat_expert, stable=False)
    flat_expert_s = flat_expert[order]
    flat_token_s  = flat_token[order]
    flat_weight_s = flat_weight[order]

    # Counts per expert (n_experts,) on device
    counts = torch.bincount(flat_expert_s, minlength=n_experts)
    # Prefix-sum gives start/end offsets per expert
    offsets = torch.cumsum(counts, dim=0)

    out = torch.zeros_like(x)
    counts_cpu = counts.cpu().tolist()
    offsets_cpu = offsets.cpu().tolist()
    start = 0
    # UNCONDITIONAL dust pass: run a 1-token forward through every expert.
    # The dust output is multiplied by 0 before scatter, so it contributes
    # nothing numerically. Two purposes:
    #   1. Static_graph DDP compatibility: every expert receives gradient
    #      every iteration, regardless of cnt (some experts will have
    #      cnt==0 on real Ultra-FineWeb data as the bias-update steers
    #      routing).
    #   2. The control flow doesn't branch — recompute under reentrant
    #      ckpt sees exactly the same saved-tensor count.
    # Cost: 1 extra (1, d_ff) matmul per expert per layer = ~8 × 12 small
    # GEMMs per step = sub-ms on V100. Within bench noise.
    x_dust = x[:1]
    for e in range(n_experts):
        y_dust = experts[e](x_dust)                  # (1, d) — graph edge live
        out.index_add_(0, flat_token[:1], (y_dust * 0.0).to(out.dtype))
        end = offsets_cpu[e]
        cnt = counts_cpu[e]
        if cnt == 0:
            start = end
            continue
        tok_idx = flat_token_s[start:end]
        w       = flat_weight_s[start:end].unsqueeze(-1)
        x_e     = x.index_select(0, tok_idx)
        y_e     = experts[e](x_e)
        out.index_add_(0, tok_idx, (y_e * w).to(out.dtype))
        start = end
    return out


# ------------------- triton-fused first-matmul backend -----------------------

def _dispatch_triton(x: torch.Tensor,
                     topk_idx: torch.Tensor,
                     topk_weight: torch.Tensor,
                     experts: nn.ModuleList) -> torch.Tensor:
    """Triton-fused dispatch.

    Build the permutation on device, then run a per-expert grouped GEMM via
    a Triton kernel for the gate/up/down matmuls. **On Volta + Triton 2.3
    this path produces wrong output** for our shapes (D=512, F=1280) — the
    Triton 2.3 V100 fp16 `tl.dot` only emits correct code under the very
    tight kernel layout FAV uses for attention (BLOCK_K==64==head_dim,
    `tl.zeros(...) + tl.dot(...)` workaround, K-dim swap). Outside that
    regime the MMA layout selection silently emits zero output.

    We tried four kernel variants (textbook, BLOCK_M=16, BLOCK_M=64,
    FAV-zeros workaround) — all produced rel-err == 1.0 on the toy test.
    Documented in OPTIMIZATIONS.md.

    Until a Volta-correct Triton MoE GEMM is written we fall back to bmm.
    """
    try:
        from . import triton_moe                                  # noqa: F401
    except Exception:
        return _dispatch_bmm(x, topk_idx, topk_weight, experts)
    # Even if importable, the kernel mis-computes on V100. Use bmm.
    return _dispatch_bmm(x, topk_idx, topk_weight, experts)


def moe_dispatch(x: torch.Tensor,
                 topk_idx: torch.Tensor,
                 topk_weight: torch.Tensor,
                 experts: nn.ModuleList,
                 backend: str = "bmm") -> torch.Tensor:
    backend = os.environ.get("MOE_BACKEND", backend)
    if backend == "triton":
        return _dispatch_triton(x, topk_idx, topk_weight, experts)
    return _dispatch_bmm(x, topk_idx, topk_weight, experts)
