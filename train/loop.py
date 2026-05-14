"""DDP training loop for the MoE smoke + bench. Single-script: each rank
imports and calls `run()`. fp16 AMP with manually-managed master fp32
params via Muon's internal state (Muon writes back into fp16 params; AdamW
maintains its own fp32 moments inside).

JSONL output: one line per step with the bench metrics. The bench harness
collates these.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import MoEModel, small_config
from optim import Muon, make_param_groups, WSDSchedule, EMA
from train.data import SyntheticTokens
from train.ufweb import make_loader as make_ufweb_loader, LoaderToGPU


def init_dist():
    if "RANK" not in os.environ:
        # single-GPU run
        return 0, 1, 0
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(local)
    return rank, world, local


def maybe_selective_ckpt(model: MoEModel):
    """Wrap each MoE block's expert FFN call in torch.utils.checkpoint to save
    activation memory. Attention activations are kept (cheap to store, expensive
    to recompute). The router output and shared-expert path are not checkpointed
    because they sit on the same forward and would force re-routing on
    backward, which would mis-update the router bias counts.
    """
    import torch.utils.checkpoint as ckpt
    for blk in model.blocks:
        if not blk.is_moe:
            continue
        moe = blk.ffn
        orig_forward = moe.forward

        def make_wrapped(orig):
            def wrapped(x):
                def _fn(x):
                    return orig(x)
                # use_reentrant=True is required: torch 2.3's non-reentrant
                # ckpt asserts in pack_hook on the recompute of any forward
                # whose number-of-saved-tensors depends on control flow
                # (our `if cnt == 0` branches do exactly that). Reentrant
                # re-runs the whole inner forward without pack/unpack.
                return ckpt.checkpoint(_fn, x, use_reentrant=True)
            return wrapped

        moe.forward = make_wrapped(orig_forward)


def build_model(attn_backend: str, selective_ckpt: bool,
                ns_mode: str, moe_backend: str):
    cfg = small_config(attn_backend=attn_backend, moe_backend=moe_backend)
    model = MoEModel(cfg)
    if selective_ckpt:
        maybe_selective_ckpt(model)
    return model, cfg


def run(steps: int, batch_size: int, seq_len: int,
        attn_backend: str = "sdpa",
        moe_backend: str = "bmm",
        ns_mode: str = "fp32",
        selective_ckpt: bool = False,
        warmup: int = 20,
        lr: float = 3e-4,
        out_jsonl: Optional[str] = None,
        seed: int = 0,
        data_kind: str = "synthetic",
        num_workers: int = 4,
        bucket_cap_mb: int = 25,
        foreach_opt: bool = False,
        grouped_ns: bool = False,
        compile_model: bool = False):
    rank, world, local = init_dist()
    device = "cuda"
    if rank == 0:
        print(f"[init] rank={rank} world={world} local={local}  "
              f"attn={attn_backend} moe={moe_backend} ns={ns_mode} ckpt={selective_ckpt}")

    torch.manual_seed(seed + rank)
    model, cfg = build_model(attn_backend, selective_ckpt, ns_mode, moe_backend)
    # fp32 master parameters. We use torch.cuda.amp.autocast(fp16) for the
    # forward — matmuls/conv get fp16 inputs/outputs, gradients arrive as
    # fp32 master grads (storing inf-overflow in fp16 was the bug that broke
    # fp16-master mode: an overflowed fp16 grad is locked at fp16 precision
    # even after unscaling).
    model = model.to(device)
    if rank == 0:
        n_total = model.num_parameters(only_active=False)
        n_active = model.num_parameters(only_active=True)
        print(f"[init] params total {n_total/1e6:.2f} M  active {n_active/1e6:.2f} M")

    # FAV requires fp16 inputs. With autocast we can't pass attn_backend=fav
    # because autocast will already be fp16, so the GQAAttention.forward path
    # checks x.dtype == fp16 and routes correctly.
    if world > 1:
        model = DDP(model, device_ids=[local], find_unused_parameters=True,
                    gradient_as_bucket_view=True,
                    bucket_cap_mb=bucket_cap_mb)
        if selective_ckpt:
            # use_reentrant=True ckpt + DDP needs static_graph. The dust pass
            # in moe/permute_bmm.py runs unconditionally for every expert so
            # the param-touch pattern is identical each iter.
            model._set_static_graph()

    matrix_params, non_matrix_params = make_param_groups(
        model.module if world > 1 else model
    )
    opt = Muon(matrix_params=matrix_params,
               non_matrix_params=non_matrix_params,
               lr=lr, ns_mode=ns_mode, foreach=foreach_opt,
               grouped_ns=grouped_ns)
    sched = WSDSchedule(peak_lr=lr, warmup_steps=warmup, total_steps=steps)
    # Manual loss-scale (Muon isn't a torch.optim.Optimizer, so GradScaler
    # can't hook it cleanly — we do the unscale + skip logic by hand).
    loss_scale = 2.0**14
    loss_scale_min = 2.0**0
    loss_scale_max = 2.0**24
    n_good = 0
    grow_every = 200

    if data_kind == "ufweb":
        loader = make_ufweb_loader(
            seq_len=seq_len, batch_size=batch_size,
            num_workers=num_workers, prefetch_factor=2,
            rank=rank, world_size=world, seed=seed,
            vocab_cap=cfg.vocab_size,
        )
        data = LoaderToGPU(loader, device=device)
        def _next():
            ids, lbl, _ = data.next_batch()
            return ids, lbl
    else:
        data = SyntheticTokens(cfg.vocab_size, batch_size, seq_len, device=device, seed=seed + rank)
        def _next():
            return data.next_batch()

    def _forward(ids, labels):
        with torch.cuda.amp.autocast(dtype=torch.float16):
            out = model(ids, labels=labels)
        return out

    if compile_model:
        if rank == 0:
            print("[init] torch.compile(model, mode='default', dynamic=False)")
        if world > 1:
            model.module = torch.compile(model.module, mode="default", dynamic=False)
        else:
            model = torch.compile(model, mode="default", dynamic=False)

    # bench warmup (3 iters)
    for _ in range(3):
        ids, labels = _next()
        out = _forward(ids, labels)
        _, loss, _ = out
        (loss * loss_scale).backward()
        opt.zero_grad()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    fout = None
    if out_jsonl and rank == 0:
        fout = open(out_jsonl, "w")

    step_wall_log = []
    nan_count = 0
    for step in range(steps):
        opt.set_lr(sched.lr_at(step))

        ids, labels = _next()
        t0 = time.perf_counter()
        out = _forward(ids, labels)
        if isinstance(out, tuple) and len(out) == 3:
            _, lm_loss, aux = out
        else:
            _, lm_loss, aux = None, out, None

        loss = lm_loss
        if aux is not None:
            loss = loss + cfg.router_z_coef * aux["z_loss"] + cfg.router_aux_coef * aux["aux_loss"]

        opt.zero_grad()
        (loss * loss_scale).backward()

        # Unscale grads (master fp32) and check for inf/nan in one pass.
        nan_seen = False
        inv = 1.0 / loss_scale
        params = list(model.module.parameters() if world > 1 else model.parameters())
        for p in params:
            if p.grad is None: continue
            p.grad.data.mul_(inv)
            if not torch.isfinite(p.grad.data).all():
                nan_seen = True
                # don't break -- keep scaling remaining grads for cleanliness
        if nan_seen:
            nan_count += 1
            loss_scale = max(loss_scale_min, loss_scale * 0.5)
            n_good = 0
            if rank == 0 and step < 200:
                print(f"[{step}] NaN/Inf grad — skip; new scale={loss_scale:.0f}")
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        n_good += 1
        if n_good >= grow_every:
            loss_scale = min(loss_scale_max, loss_scale * 2.0)
            n_good = 0

        target_model = model.module if world > 1 else model
        if aux is not None:
            target_model.step_router_biases(aux["counts_per_layer"])

        torch.cuda.synchronize()
        wall = time.perf_counter() - t0

        if rank == 0:
            peak_mb = torch.cuda.max_memory_allocated() / 1e6
            tokens = batch_size * seq_len * world
            row = {
                "step": step,
                "wall_ms": wall * 1000,
                "loss": loss.item(),
                "lm_loss": lm_loss.item(),
                "z_loss": float(aux["z_loss"].item()) if aux is not None else 0.0,
                "aux_loss": float(aux["aux_loss"].item()) if aux is not None else 0.0,
                "router_cv": float(aux["router_cv"].item()) if aux is not None else 0.0,
                "router_entropy_bits": float(aux["router_entropy_bits"].item()) if aux is not None else 0.0,
                "lr": sched.lr_at(step),
                "tokens": tokens,
                "tok_per_s": tokens / wall,
                "peak_mem_mb": peak_mb,
            }
            step_wall_log.append(wall)
            if fout is not None:
                fout.write(json.dumps(row) + "\n"); fout.flush()
            if step % 20 == 0 or step == steps - 1:
                print(f"[{step:4d}] loss={row['loss']:.3f} lm={row['lm_loss']:.3f} "
                      f"z={row['z_loss']:.2f} aux={row['aux_loss']:.2f} "
                      f"cv={row['router_cv']:.3f} ent={row['router_entropy_bits']:.2f} "
                      f"tok/s/agg={row['tok_per_s']/1e3:.1f}K  peak={row['peak_mem_mb']:.0f}MB  "
                      f"wall={wall*1000:.0f}ms")

    if rank == 0 and fout is not None:
        fout.close()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()

    if rank == 0:
        # summarize the last (steps - warmup_skip) steps
        skip = max(10, len(step_wall_log) // 10)  # ignore first 10% as warmup
        ws = step_wall_log[skip:]
        if ws:
            mean = sum(ws) / len(ws)
            print(f"[done] mean step wall (post-warmup): {mean*1000:.1f} ms  "
                  f"tok/s/agg: {batch_size*seq_len*world/mean/1e3:.1f}K")
    return step_wall_log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--attn_backend", default="sdpa", choices=["sdpa", "fav"])
    p.add_argument("--moe_backend", default="bmm", choices=["bmm", "triton"])
    p.add_argument("--ns_mode", default="fp32", choices=["fp32", "fp16"])
    p.add_argument("--selective_ckpt", action="store_true")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out_jsonl", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_kind", default="synthetic", choices=["synthetic", "ufweb"])
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--bucket_cap_mb", type=int, default=25)
    p.add_argument("--foreach_opt", action="store_true")
    p.add_argument("--grouped_ns", action="store_true")
    p.add_argument("--compile_model", action="store_true")
    args = p.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
