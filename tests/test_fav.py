"""Correctness + perf for FAV-backed attention vs SDPA at our model shapes."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from model.config import ModelConfig
from model.attention import GQAAttention


def cmp(B, S, dtype=torch.float16):
    torch.manual_seed(0)
    cfg = ModelConfig()
    attn_sdpa = GQAAttention(cfg).cuda().to(dtype)
    attn_fav = GQAAttention(cfg).cuda().to(dtype)
    attn_fav.load_state_dict(attn_sdpa.state_dict())

    x = torch.randn(B, S, cfg.d_model, device="cuda", dtype=dtype)
    attn_sdpa.cfg = type(cfg)(**{**cfg.as_dict(), "attn_backend": "sdpa"})
    attn_fav.cfg = type(cfg)(**{**cfg.as_dict(), "attn_backend": "fav"})
    y_sdpa = attn_sdpa(x)
    y_fav = attn_fav(x)
    err = (y_sdpa - y_fav).abs().max().item()
    rel = err / (y_sdpa.abs().max().item() + 1e-6)
    print(f"B={B} S={S}  max-abs={err:.3e}  rel={rel:.3e}")
    return rel


def bench(B, S, dtype=torch.float16):
    torch.manual_seed(0)
    cfg = ModelConfig()
    attn_sdpa = GQAAttention(cfg).cuda().to(dtype)
    attn_sdpa.cfg = type(cfg)(**{**cfg.as_dict(), "attn_backend": "sdpa"})
    attn_fav = GQAAttention(cfg).cuda().to(dtype)
    attn_fav.cfg = type(cfg)(**{**cfg.as_dict(), "attn_backend": "fav"})
    attn_fav.load_state_dict(attn_sdpa.state_dict())
    x = torch.randn(B, S, cfg.d_model, device="cuda", dtype=dtype, requires_grad=True)

    for _ in range(3):
        y = attn_sdpa(x); y.sum().backward(); x.grad = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        y = attn_sdpa(x); y.sum().backward(); x.grad = None
    torch.cuda.synchronize()
    t_sdpa = (time.perf_counter() - t0) / 20

    for _ in range(3):
        y = attn_fav(x); y.sum().backward(); x.grad = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        y = attn_fav(x); y.sum().backward(); x.grad = None
    torch.cuda.synchronize()
    t_fav = (time.perf_counter() - t0) / 20

    # Peak memory test
    for backend, mod in [("sdpa", attn_sdpa), ("fav", attn_fav)]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        x2 = torch.randn(B, S, cfg.d_model, device="cuda", dtype=dtype, requires_grad=True)
        y = mod(x2); y.sum().backward()
        peak = torch.cuda.max_memory_allocated() / 1e6
        print(f"  {backend}: {locals()[f't_{backend}']*1e3:.2f} ms / fwd+bwd  peak={peak:.0f} MB")
    speedup = t_sdpa / t_fav
    print(f"  speedup FAV vs SDPA: {speedup:.2f}×")
    return speedup


if __name__ == "__main__":
    print("== correctness ==")
    for (B, S) in [(2, 1024), (2, 2048), (4, 2048), (8, 2048)]:
        rel = cmp(B, S)
        assert rel < 0.05, "FAV vs SDPA mismatch"

    print("\n== bench (fwd+bwd) ==")
    for (B, S) in [(16, 2048), (8, 2048), (4, 2048)]:
        print(f"B={B} S={S}")
        bench(B, S)

    print("\nFAV ATTENTION OK")
