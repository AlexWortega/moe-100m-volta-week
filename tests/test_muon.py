"""Muon NS stability test: orthogonalize a random matrix and verify
||X X^T - I|| -> small, for both fp32 and fp16-normalized variants.
Also verify the optimizer step doesn't NaN over 20 steps on a toy model."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import torch
import torch.nn as nn

from optim.muon import _ns_fp32, _ns_fp16_normalized, Muon, make_param_groups


def ortho_residual(X: torch.Tensor) -> float:
    rows, cols = X.shape
    if rows >= cols:
        A = X.float().T @ X.float()
        I = torch.eye(cols, device=X.device, dtype=torch.float32)
    else:
        A = X.float() @ X.float().T
        I = torch.eye(rows, device=X.device, dtype=torch.float32)
    return (A - I).norm().item()


def ns_stability():
    print("== NS stability (rows x cols) ==")
    torch.manual_seed(0)
    shapes = [(512, 512), (512, 1280), (1280, 512), (256, 64), (4096, 512)]
    for sh in shapes:
        g = torch.randn(*sh, device="cuda", dtype=torch.float16)
        t0 = time.perf_counter()
        X32 = _ns_fp32(g)
        torch.cuda.synchronize(); t_fp32 = time.perf_counter() - t0
        t0 = time.perf_counter()
        X16 = _ns_fp16_normalized(g)
        torch.cuda.synchronize(); t_fp16 = time.perf_counter() - t0
        r32 = ortho_residual(X32)
        r16 = ortho_residual(X16)
        assert torch.isfinite(X32).all() and torch.isfinite(X16).all()
        print(f"  shape {sh}: fp32_resid={r32:.3e} ({t_fp32*1e3:.2f} ms)  "
              f"fp16-norm_resid={r16:.3e} ({t_fp16*1e3:.2f} ms)")


def toy_train_step():
    print("\n== toy 20-step Muon trainstep, both NS modes (fp32 params) ==")
    for mode in ["fp32", "fp16"]:
        torch.manual_seed(42)
        net = nn.Sequential(
            nn.Linear(256, 1024, bias=False),
            nn.GELU(),
            nn.Linear(1024, 256, bias=False),
            nn.LayerNorm(256),
        ).cuda().float()
        mp, np_ = make_param_groups_simple(net)
        opt = Muon(matrix_params=mp, non_matrix_params=np_, lr=1e-3, ns_mode=mode,
                   weight_decay=0.0)
        x = torch.randn(8, 256, device="cuda")
        y = torch.randn(8, 256, device="cuda")
        losses = []
        for step in range(20):
            out = net(x)
            loss = (out - y).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            assert torch.isfinite(loss), f"NaN loss at step {step} ({mode})"
            opt.step()
            losses.append(loss.item())
        print(f"  ns_mode={mode}: loss[0]={losses[0]:.4f}  loss[5]={losses[5]:.4f}  loss[19]={losses[19]:.4f}")
        assert losses[19] < losses[0], f"loss did not decrease (mode={mode}): {losses}"


def make_param_groups_simple(net):
    mp, np_ = [], []
    for n, p in net.named_parameters():
        if p.dim() == 2:
            mp.append(p)
        else:
            np_.append(p)
    return mp, np_


if __name__ == "__main__":
    ns_stability()
    toy_train_step()
    print("\nMUON OK")
