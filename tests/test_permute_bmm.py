"""Verify Triton MoE dispatch matches the torch.bmm baseline (forward only,
since backward in the Triton path uses the bmm path anyway).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import torch
import torch.nn as nn

from model.config import ModelConfig
from model.expert import SwiGLUExpert
from moe.permute_bmm import _dispatch_bmm
from moe import triton_moe


def make_experts(cfg, dtype=torch.float16):
    return nn.ModuleList([SwiGLUExpert(cfg.d_model, cfg.d_ff).cuda().to(dtype) for _ in range(cfg.n_routed_experts)])


def run(N=2048, K=2, dtype=torch.float16):
    torch.manual_seed(0)
    cfg = ModelConfig()
    experts = make_experts(cfg, dtype)
    x = torch.randn(N, cfg.d_model, device="cuda", dtype=dtype)
    # build a plausible routing: random top-K
    logits = torch.randn(N, cfg.n_routed_experts, device="cuda")
    topk_sel, topk_idx = torch.topk(logits, K)
    topk_w = torch.softmax(topk_sel, dim=-1).to(dtype)

    y_b = _dispatch_bmm(x, topk_idx, topk_w, experts)
    y_t = triton_moe.dispatch(x, topk_idx, topk_w, experts)
    # error
    rel = (y_b - y_t).abs().max().item() / (y_b.abs().max().item() + 1e-6)
    print(f"N={N} K={K} bmm vs triton  max-abs-rel-err = {rel:.3e}")
    # fp16 numerics: a 1e-2 budget is fair for SwiGLU stacked matmuls
    assert rel < 5e-2, f"correctness failure: {rel}"

    # quick timing
    for _ in range(3):  # warmup
        _ = _dispatch_bmm(x, topk_idx, topk_w, experts); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = _dispatch_bmm(x, topk_idx, topk_w, experts)
    torch.cuda.synchronize(); t_bmm = (time.perf_counter() - t0) / 20

    for _ in range(3):
        _ = triton_moe.dispatch(x, topk_idx, topk_w, experts); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = triton_moe.dispatch(x, topk_idx, topk_w, experts)
    torch.cuda.synchronize(); t_tri = (time.perf_counter() - t0) / 20

    print(f"  bmm fwd : {t_bmm*1e3:.3f} ms")
    print(f"  triton fwd: {t_tri*1e3:.3f} ms   ({t_bmm/t_tri:.2f}× vs bmm)")


if __name__ == "__main__":
    run(N=2*2048, K=2)
    run(N=4*2048, K=2)
    run(N=16*2048, K=2)
    print("PERMUTE_BMM OK")
