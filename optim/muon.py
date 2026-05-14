"""Muon optimizer with fp16-normalized Newton-Schulz, plus AdamW for the
non-matrix params (embed, router, head, biases, norms).

We expose a single Optimizer-like wrapper that holds both Muon and AdamW
internally; from the training-loop point of view it acts like one optimizer
with two param groups (so the LR schedule can scale both at once).

Newton-Schulz inner loop is the standard 5-step polynomial from Keller
Jordan's Muon:
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        A = X @ X.T
        X = a*X + b*(A @ X) + c*((A @ A) @ X)

In FP32 fallback we cast `X` to fp32 inside the loop. In the Dao Lab fp16-
normalized recipe we instead:
    1. Normalize: X = X / (||X||_2 + 1e-7)
    2. Apply a 1.02 safety factor on coefficients
    3. Keep X in fp16 throughout
After NS the orthogonalized direction is scaled by the spectral norm of the
original gradient (here approximated by ||grad||_2 / sqrt(min(rows,cols))).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn


# ---------------- Newton-Schulz orthogonalization ----------------

def _ns_fp32(grad: torch.Tensor, n_iters: int = 5) -> torch.Tensor:
    """Standard NS-5 in fp32, à la Keller Jordan.

    We transpose to put the longer dimension as rows so that A = X @ X.T is
    the smaller (cols × cols) intermediate, then transpose back.
    """
    transposed = grad.size(-2) > grad.size(-1)
    X = grad.float()
    if transposed:
        X = X.T
    norm = X.norm() + 1e-7
    X = X / norm
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(n_iters):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(grad.dtype)


def _ns_fp16_normalized(grad: torch.Tensor, n_iters: int = 5,
                        safety: float = 1.02) -> torch.Tensor:
    """Dao-Lab fp16-normalized NS recipe — keep computation in fp16 throughout,
    rely on the explicit per-iter norm and 1.02 coefficient safety factor."""
    transposed = grad.size(-2) > grad.size(-1)
    X = grad.to(torch.float16)
    if transposed:
        X = X.T
    norm32 = X.float().norm() + 1e-7
    X = (X.float() / norm32).to(torch.float16)
    a = 3.4445 / safety
    b = -4.7750 / safety
    c = 2.0315 / safety
    for _ in range(n_iters):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(grad.dtype)


def _orthogonalize(grad: torch.Tensor, mode: str = "fp32") -> torch.Tensor:
    if mode == "fp16":
        return _ns_fp16_normalized(grad)
    return _ns_fp32(grad)


# ---------------- Muon proper ----------------

class Muon:
    """Muon over 2-D weight matrices. AdamW for the rest.

    Caller passes already-split param lists. The matrix list goes through the
    momentum buffer + Newton-Schulz; the non-matrix list goes through AdamW.

    LR is interpreted as the *Muon* lr; AdamW gets `lr * adam_lr_scale`
    (defaults to 1.0 since the spec uses the same lr).

    A single `.step()` call advances both internal optimizers.
    """

    def __init__(self, matrix_params: Iterable[torch.nn.Parameter],
                 non_matrix_params: Iterable[torch.nn.Parameter],
                 lr: float = 3e-4,
                 momentum: float = 0.95,
                 ns_mode: str = "fp32",
                 ns_iters: int = 5,
                 weight_decay: float = 0.01,
                 betas: Tuple[float, float] = (0.9, 0.95),
                 eps: float = 1e-8,
                 adam_lr_scale: float = 1.0,
                 nesterov: bool = True):
        self.matrix_params: List[torch.nn.Parameter] = [p for p in matrix_params if p.requires_grad]
        self.non_matrix_params: List[torch.nn.Parameter] = [p for p in non_matrix_params if p.requires_grad]
        self.lr = lr
        self.momentum = momentum
        self.ns_mode = ns_mode
        self.ns_iters = ns_iters
        self.weight_decay = weight_decay
        self.nesterov = nesterov

        self._mu_state = {id(p): {"buf": torch.zeros_like(p, memory_format=torch.preserve_format)}
                          for p in self.matrix_params}

        # AdamW for the rest
        self.adam_lr_scale = adam_lr_scale
        self._adam = torch.optim.AdamW(self.non_matrix_params, lr=lr * adam_lr_scale,
                                       betas=betas, eps=eps, weight_decay=weight_decay)

    def zero_grad(self, set_to_none: bool = True):
        for p in self.matrix_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.detach_().zero_()
        self._adam.zero_grad(set_to_none=set_to_none)

    def set_lr(self, lr: float):
        self.lr = lr
        for g in self._adam.param_groups:
            g["lr"] = lr * self.adam_lr_scale

    @torch.no_grad()
    def step(self):
        # Muon over matrices
        for p in self.matrix_params:
            if p.grad is None:
                continue
            g = p.grad
            st = self._mu_state[id(p)]
            buf = st["buf"]
            buf.mul_(self.momentum).add_(g)
            if self.nesterov:
                d = g.add(buf, alpha=self.momentum)
            else:
                d = buf
            # Orthogonalize the direction
            d2 = _orthogonalize(d, mode=self.ns_mode)
            # Weight decay
            if self.weight_decay != 0:
                p.mul_(1.0 - self.lr * self.weight_decay)
            # Scale to match the spectral norm of an Adam-like update.
            # Moonlight/Dao-Lab recipe: scale = 0.2 * sqrt(max(rows, cols))
            rows, cols = d2.shape
            scale = 0.2 * math.sqrt(max(rows, cols))
            p.add_(d2, alpha=-self.lr * scale)
        # AdamW over the rest
        self._adam.step()

    def state_dict(self):
        return {"mu_state": {k: v["buf"].clone() for k, v in self._mu_state.items()},
                "adam": self._adam.state_dict(),
                "lr": self.lr, "ns_mode": self.ns_mode}

    def load_state_dict(self, sd):
        for k, buf in sd["mu_state"].items():
            self._mu_state[int(k)]["buf"].copy_(buf)
        self._adam.load_state_dict(sd["adam"])
        self.lr = sd["lr"]
        self.ns_mode = sd["ns_mode"]


def make_param_groups(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Split parameters into (matrix, non-matrix).

    Matrix params: 2-D weights of nn.Linear in attention/expert/MoE blocks.
    Non-matrix: embeddings, RMSNorm weights, QK gains, smear-gate, router.w
    (which is 2-D but is in the router — kept on AdamW since it's tiny and
    has its own statistics), biases (none in this model), final-norm.

    Returns two lists of `nn.Parameter`.
    """
    matrix, non_matrix = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_router = "router.w" in name
        is_embed = name.endswith("embed.weight")
        is_norm = name.endswith("_norm.weight") or name.endswith("final_norm.weight")
        is_qk = ".q_norm." in name or ".k_norm." in name
        is_smear = name.endswith(".smear")
        is_2d = (p.dim() == 2)
        if is_router or is_embed or is_norm or is_qk or is_smear or not is_2d:
            non_matrix.append(p)
        else:
            matrix.append(p)
    return matrix, non_matrix
