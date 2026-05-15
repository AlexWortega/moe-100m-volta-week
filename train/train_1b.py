"""Full 1B-token pretrain driver — round-2 winning config, end-to-end.

What this script does that the bench harness doesn't:
  - full WSD schedule (warmup → stable → linear anneal)
  - EMA(β=0.9999) shadow weights, activated at start of anneal
  - periodic checkpoint every CKPT_EVERY steps + final + final_ema + best
  - resume from `--resume <path>` (model / opt / sched / ema / rng / step)
  - 32-batch eval slice every CKPT_EVERY steps (separate seed)
  - SIGTERM → save-checkpoint-then-exit handler

Throughput config is identical to the round-2 winner; we don't re-bench.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import MoEModel, small_config
from optim import Muon, make_param_groups, WSDSchedule, EMA
from train.ufweb import make_loader as make_ufweb_loader, LoaderToGPU


# -------- distributed bootstrap --------

def init_dist():
    if "RANK" not in os.environ:
        return 0, 1, 0
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(local)
    return rank, world, local


# -------- selective ckpt wrapper (same as bench loop) --------

def maybe_selective_ckpt(model: MoEModel):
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
                return ckpt.checkpoint(_fn, x, use_reentrant=True)
            return wrapped
        moe.forward = make_wrapped(orig_forward)


# -------- checkpoint i/o --------

def gather_rng_state():
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(state):
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_ckpt(path, model, opt, sched, ema, step, rng, cfg, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = {
        "model": (model.module if hasattr(model, "module") else model).state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "step": step,
        "rng": rng,
        "cfg": cfg.as_dict(),
    }
    if extra is not None:
        sd.update(extra)
    tmp = path + ".tmp"
    torch.save(sd, tmp)
    os.replace(tmp, path)


def load_ckpt(path, model, opt, sched, ema, device="cuda"):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    (model.module if hasattr(model, "module") else model).load_state_dict(sd["model"])
    opt.load_state_dict(sd["opt"])
    sched.load_state_dict(sd["sched"])
    if ema is not None and sd.get("ema") is not None:
        ema.load_state_dict(sd["ema"], device=device)
    return sd["step"], sd.get("rng")


def prune_ckpts(ckpt_dir, keep_last=3, special_keep=("best.pt", "final.pt", "final_ema.pt")):
    """Keep the last `keep_last` step_*.pt + the special names."""
    step_files = []
    for fn in os.listdir(ckpt_dir):
        if fn.startswith("step_") and fn.endswith(".pt"):
            try:
                n = int(fn[5:-3])
                step_files.append((n, fn))
            except ValueError:
                pass
    step_files.sort()
    to_drop = step_files[:-keep_last] if len(step_files) > keep_last else []
    for _, fn in to_drop:
        try:
            os.remove(os.path.join(ckpt_dir, fn))
        except OSError:
            pass


# -------- eval slice --------

@torch.no_grad()
def eval_slice(model, eval_loader, batches: int, device: str, world: int, rank: int):
    """Run `batches` mini-batches through the model on its eval shard.
    Returns mean LM loss (un-aggregated routing loss) as a float.
    Reduces across ranks.
    """
    model_was_training = model.training
    model.eval()
    total_loss = 0.0
    n = 0
    for _ in range(batches):
        try:
            ids, lbl, _ = eval_loader.next_batch()
        except StopIteration:
            break
        with torch.cuda.amp.autocast(dtype=torch.float16):
            out = (model.module if hasattr(model, "module") else model)(ids, labels=lbl, return_aux=False)
            if isinstance(out, tuple) and len(out) >= 2:
                _, loss = out[0], out[1]
            else:
                loss = out
        total_loss += float(loss.item())
        n += 1
    if model_was_training:
        model.train()
    if world > 1:
        t = torch.tensor([total_loss, float(n)], device=device)
        dist.all_reduce(t)
        total_loss, n = t[0].item(), t[1].item()
    return total_loss / max(1, n)


# -------- main loop --------

def run(args):
    rank, world, local = init_dist()
    device = "cuda"
    seed = args.seed
    torch.manual_seed(seed + rank)

    # ---- build model ----
    cfg = small_config(attn_backend="sdpa", moe_backend="bmm")
    model = MoEModel(cfg)
    maybe_selective_ckpt(model)
    model = model.to(device)
    if rank == 0:
        n_total = model.num_parameters(only_active=False)
        n_active = model.num_parameters(only_active=True)
        print(f"[init] params total {n_total/1e6:.2f} M  active {n_active/1e6:.2f} M", flush=True)

    if world > 1:
        model = DDP(model, device_ids=[local], find_unused_parameters=True,
                    gradient_as_bucket_view=True, bucket_cap_mb=args.bucket_cap_mb)
        model._set_static_graph()

    matrix_params, non_matrix_params = make_param_groups(
        model.module if world > 1 else model
    )
    opt = Muon(matrix_params=matrix_params, non_matrix_params=non_matrix_params,
               lr=args.peak_lr, ns_mode="fp32", foreach=True, grouped_ns=True)
    sched = WSDSchedule(peak_lr=args.peak_lr,
                        warmup_steps=args.warmup_steps,
                        total_steps=args.total_steps,
                        decay_steps=args.decay_steps,
                        decay_shape="linear",
                        min_lr=args.min_lr)

    # EMA buffer is built up-front so the state dict shape is fixed; it stays
    # un-activated until step >= ema_start.
    ema_base = model.module if world > 1 else model
    ema = EMA(ema_base, decay=args.ema_decay)

    # ---- compile (after DDP wrap, after EMA snapshot) ----
    if args.compile_model:
        if rank == 0:
            print("[init] torch.compile(model, mode='default', dynamic=False)", flush=True)
        if world > 1:
            model.module = torch.compile(model.module, mode="default", dynamic=False)
        else:
            model = torch.compile(model, mode="default", dynamic=False)

    # ---- data loaders ----
    train_loader = make_ufweb_loader(
        seq_len=args.seq_len, batch_size=args.batch_size,
        num_workers=args.num_workers, prefetch_factor=2,
        rank=rank, world_size=world, seed=seed,
        vocab_cap=cfg.vocab_size,
    )
    train_data = LoaderToGPU(train_loader, device=device)

    eval_loader = None
    eval_data = None
    if args.eval_every > 0:
        eval_loader = make_ufweb_loader(
            seq_len=args.seq_len, batch_size=args.batch_size,
            num_workers=2, prefetch_factor=2,
            rank=rank, world_size=world, seed=seed + 7919,
            vocab_cap=cfg.vocab_size,
        )
        eval_data = LoaderToGPU(eval_loader, device=device)

    # ---- loss scaling state ----
    loss_scale = 2.0**14
    loss_scale_min = 2.0**0
    loss_scale_max = 2.0**24
    n_good = 0
    grow_every = 200

    # ---- resume ----
    start_step = 0
    if args.resume:
        if rank == 0:
            print(f"[init] resuming from {args.resume}", flush=True)
        # NOTE: resume must happen *after* DDP/compile so the keys match.
        # The compile wrapper passes through state_dict to the inner module,
        # so loading into model.module is correct.
        target = model.module if world > 1 else model
        # When compiled, the wrapper still has .module pointing through; we
        # must load into the underlying nn.Module so the state_dict keys
        # match what was saved. The compiled wrapper's state_dict() returns
        # the wrapped module's state_dict by default in torch 2.3.
        sd = torch.load(args.resume, map_location="cpu", weights_only=False)
        target.load_state_dict(sd["model"])
        opt.load_state_dict(sd["opt"])
        sched.load_state_dict(sd["sched"])
        if sd.get("ema") is not None:
            ema.load_state_dict(sd["ema"], device=device)
        start_step = sd["step"] + 1
        if sd.get("rng") is not None:
            restore_rng_state(sd["rng"])
        if rank == 0:
            print(f"[init] resumed at step {start_step}", flush=True)
        # Fast-forward the dataloader by start_step batches so the resumed run
        # sees the same data ordering as the original. Streaming dataset with
        # deterministic shuffle(seed=...) makes this exact.
        if start_step > 0 and args.resume_skip_batches:
            if rank == 0:
                print(f"[init] ff-ing train loader by {start_step} batches...", flush=True)
            t_ff = time.time()
            for i in range(start_step):
                try:
                    _ = train_data.next_batch()
                except Exception as e:
                    if rank == 0:
                        print(f"[init] ff exception at {i}: {e}", flush=True)
                    break
                if rank == 0 and (i % 200 == 0 or i == start_step - 1):
                    print(f"[init] ff {i+1}/{start_step}  ({time.time()-t_ff:.1f}s)", flush=True)
            if rank == 0:
                print(f"[init] ff done in {time.time()-t_ff:.1f}s", flush=True)

    # ---- bench warmup (one step, only on fresh start) ----
    if start_step == 0:
        ids, lbl, _ = train_data.next_batch()
        with torch.cuda.amp.autocast(dtype=torch.float16):
            out = model(ids, labels=lbl)
        if isinstance(out, tuple) and len(out) == 3:
            _, lm_loss, _ = out
        else:
            _, lm_loss = out[0], out[1]
        (lm_loss * loss_scale).backward()
        opt.zero_grad()
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    # ---- SIGTERM handler: save and exit cleanly ----
    sigterm_received = {"flag": False}
    def _handle_sigterm(signum, frame):
        sigterm_received["flag"] = True
        if rank == 0:
            print(f"[sigterm] caught signum={signum}; will checkpoint at next step boundary", flush=True)
    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    # ---- log files (rank 0 only) ----
    train_log = None
    eval_log = None
    if rank == 0:
        train_log = open(args.train_log, "a")
        eval_log = open(args.eval_log, "a")

    # ---- training ----
    if rank == 0:
        print(f"[init] starting at step {start_step}, total={args.total_steps}", flush=True)

    nan_count = 0
    loss_window = []  # rolling mean for best-ckpt tracking
    best_rolling = float("inf")
    t_run_start = time.time()
    walls = []
    last_progress_t = time.time()

    for step in range(start_step, args.total_steps):
        # ---- LR + EMA gating ----
        cur_lr = sched.lr_at(step)
        opt.set_lr(cur_lr)
        # Activate EMA at the configured step (once).
        if (not ema.activated) and step >= args.ema_start:
            base = model.module if world > 1 else model
            # Strip the compile wrapper if present.
            base_inner = base._orig_mod if hasattr(base, "_orig_mod") else base
            ema.activate(base_inner)
            if rank == 0:
                print(f"[{step}] EMA activated (decay={ema.decay})", flush=True)

        # ---- forward / backward ----
        ids, lbl, _ = train_data.next_batch()
        t0 = time.perf_counter()
        with torch.cuda.amp.autocast(dtype=torch.float16):
            out = model(ids, labels=lbl)
        if isinstance(out, tuple) and len(out) == 3:
            _, lm_loss, aux = out
        else:
            _, lm_loss, aux = out[0], out[1], None

        loss = lm_loss
        if aux is not None:
            loss = loss + cfg.router_z_coef * aux["z_loss"] + cfg.router_aux_coef * aux["aux_loss"]

        opt.zero_grad()
        (loss * loss_scale).backward()

        # ---- unscale + NaN check ----
        nan_seen = False
        inv = 1.0 / loss_scale
        params = list((model.module if world > 1 else model).parameters())
        for p in params:
            if p.grad is None: continue
            p.grad.data.mul_(inv)
            if not torch.isfinite(p.grad.data).all():
                nan_seen = True
        if nan_seen:
            nan_count += 1
            loss_scale = max(loss_scale_min, loss_scale * 0.5)
            n_good = 0
            if rank == 0:
                print(f"[{step}] NaN/Inf grad — skip; new scale={loss_scale:.0f}", flush=True)
            if nan_count > 50:
                if rank == 0:
                    print(f"[{step}] >50 NaN steps — aborting", flush=True)
                break
            continue

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        # EMA update (cheap; only does work if activated)
        base = model.module if world > 1 else model
        base_inner = base._orig_mod if hasattr(base, "_orig_mod") else base
        ema.update(base_inner)
        n_good += 1
        if n_good >= grow_every:
            loss_scale = min(loss_scale_max, loss_scale * 2.0)
            n_good = 0

        target_model = base_inner
        if aux is not None:
            target_model.step_router_biases(aux["counts_per_layer"])

        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        walls.append(wall)

        if rank == 0:
            tokens = args.batch_size * args.seq_len * world
            row = {
                "step": step,
                "wall_ms": wall * 1000,
                "loss": float(loss.item()),
                "lm_loss": float(lm_loss.item()),
                "z_loss": float(aux["z_loss"].item()) if aux is not None else 0.0,
                "aux_loss": float(aux["aux_loss"].item()) if aux is not None else 0.0,
                "router_cv": float(aux["router_cv"].item()) if aux is not None else 0.0,
                "router_entropy_bits": float(aux["router_entropy_bits"].item()) if aux is not None else 0.0,
                "lr": cur_lr,
                "tokens": tokens,
                "tok_per_s": tokens / wall,
                "ema_active": int(ema.activated),
            }
            train_log.write(json.dumps(row) + "\n"); train_log.flush()
            if step % 20 == 0 or step == args.total_steps - 1:
                print(f"[{step:5d}] loss={row['loss']:.3f} lm={row['lm_loss']:.3f} "
                      f"cv={row['router_cv']:.3f} lr={cur_lr:.2e} "
                      f"tok/s={row['tok_per_s']/1e3:.1f}K  wall={wall*1000:.0f}ms  "
                      f"ema={row['ema_active']}", flush=True)
            loss_window.append(row["lm_loss"])
            if len(loss_window) > 100:
                loss_window.pop(0)
            if len(loss_window) == 100:
                rolling = sum(loss_window) / 100
                if rolling < best_rolling and step > args.warmup_steps:
                    best_rolling = rolling

        # ---- checkpoint? ----
        do_ckpt = (step + 1) in args.ckpt_steps
        wall_elapsed = time.time() - t_run_start
        wall_cap_hit = wall_elapsed > args.wall_cap_s and step + 1 < args.total_steps
        if sigterm_received["flag"] or wall_cap_hit:
            do_ckpt = True
        if do_ckpt:
            if world > 1:
                dist.barrier()
            if rank == 0:
                ck_path = os.path.join(args.ckpt_dir, f"step_{step+1}.pt")
                rng = gather_rng_state()
                save_ckpt(ck_path, model, opt, sched, ema, step, rng, cfg,
                          extra={"loss": row["loss"], "rolling100": (sum(loss_window)/len(loss_window)) if loss_window else 0.0})
                print(f"[ckpt] wrote {ck_path}", flush=True)
                # best-ckpt update (only after we have at least 100 samples)
                if len(loss_window) == 100:
                    rolling = sum(loss_window) / 100
                    best_path = os.path.join(args.ckpt_dir, "best.pt")
                    if (not os.path.exists(best_path)) or rolling < best_rolling + 1e-9:
                        save_ckpt(best_path, model, opt, sched, ema, step, rng, cfg,
                                  extra={"loss": row["loss"], "rolling100": rolling})
                        print(f"[ckpt] updated best.pt (rolling100={rolling:.4f})", flush=True)
                prune_ckpts(args.ckpt_dir, keep_last=3)
            if world > 1:
                dist.barrier()

        # ---- eval? ----
        if eval_data is not None and ((step + 1) % args.eval_every == 0 or step + 1 == args.total_steps):
            eval_loss = eval_slice(model, eval_data, batches=args.eval_batches,
                                   device=device, world=world, rank=rank)
            if rank == 0:
                ev_row = {"step": step, "eval_loss": eval_loss,
                          "tokens_seen": (step+1) * args.batch_size * args.seq_len * world}
                eval_log.write(json.dumps(ev_row) + "\n"); eval_log.flush()
                print(f"[eval] step={step} eval_loss={eval_loss:.4f}", flush=True)

        # ---- progress notify? ----
        if rank == 0 and (step + 1) % 1000 == 0:
            avg_wall = sum(walls[-1000:]) / max(1, len(walls[-1000:]))
            tok_per_s_agg = (args.batch_size * args.seq_len * world) / avg_wall
            # MFU estimate (approximate; 90 TFLOPS/V100 sustained ceiling × 4 GPUs)
            # FLOPs per step ≈ 6 * P * tokens for dense LM; for MoE active = 99.35 M
            # so FLOPs/step ≈ 6 * 99.35e6 * args.batch_size * args.seq_len * world
            flops = 6 * 99.35e6 * args.batch_size * args.seq_len * world
            mfu = (flops / avg_wall) / (90e12 * 4) * 100
            try:
                import subprocess
                subprocess.run(["bash", os.path.expanduser("~/.claude/skills/ml-intern/scripts/notify.sh"),
                                "progress",
                                f"step={step+1} loss={row['loss']:.3f} mfu={mfu:.1f}% tok/s={tok_per_s_agg/1e3:.1f}K"],
                               check=False, timeout=10)
            except Exception:
                pass

        if sigterm_received["flag"] or wall_cap_hit:
            if rank == 0:
                why = "sigterm" if sigterm_received["flag"] else "wall_cap"
                print(f"[exit] {why} at step {step+1}", flush=True)
            break

    # ---- final / final_ema ----
    if rank == 0:
        rng = gather_rng_state()
        ck_final = os.path.join(args.ckpt_dir, "final.pt")
        save_ckpt(ck_final, model, opt, sched, ema, step, rng, cfg,
                  extra={"final": True})
        print(f"[ckpt] wrote {ck_final}", flush=True)
        # final_ema: write the EMA shadow as a separate model.state_dict()
        if ema.activated:
            base = model.module if world > 1 else model
            base_inner = base._orig_mod if hasattr(base, "_orig_mod") else base
            backup = ema.swap_into(base_inner)
            ema_state = base_inner.state_dict()
            ema.restore(base_inner, backup)
            tmp = ck_final + ".ema.tmp"
            torch.save({"model": ema_state, "step": step, "cfg": cfg.as_dict(),
                        "from_ema": True}, tmp)
            os.replace(tmp, os.path.join(args.ckpt_dir, "final_ema.pt"))
            print(f"[ckpt] wrote final_ema.pt", flush=True)
        train_log.close()
        if eval_log: eval_log.close()

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch_size", type=int, default=20)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--total_steps", type=int, default=6100)
    p.add_argument("--warmup_steps", type=int, default=122)
    p.add_argument("--decay_steps", type=int, default=610)
    p.add_argument("--peak_lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=3e-5)
    p.add_argument("--ema_start", type=int, default=5490)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--bucket_cap_mb", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile_model", action="store_true", default=True)
    p.add_argument("--no_compile_model", action="store_false", dest="compile_model")
    p.add_argument("--ckpt_dir", default="ckpts")
    p.add_argument("--train_log", default="train.log")
    p.add_argument("--eval_log", default="eval.log")
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--eval_batches", type=int, default=32)
    p.add_argument("--ckpt_steps", type=str, default="1000,2000,3000,4000,5000,6000",
                   help="comma-separated step numbers to checkpoint at")
    p.add_argument("--wall_cap_s", type=float, default=4 * 3600.0)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--resume_skip_batches", action="store_true", default=True)
    p.add_argument("--no_resume_skip_batches", action="store_false", dest="resume_skip_batches")
    args = p.parse_args()
    args.ckpt_steps = set(int(s) for s in args.ckpt_steps.split(",") if s)
    return args


def main():
    args = parse_args()
    os.makedirs(args.ckpt_dir, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
