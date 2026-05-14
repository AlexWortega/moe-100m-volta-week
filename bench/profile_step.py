"""Profile a few timed steps with torch.profiler to find the wall-clock
top-3 hot spots in fwd + bwd + opt.

Usage:
  python3.10 -m torch.distributed.run --nproc_per_node=4 --standalone \
      bench/profile_step.py --steps=12 --warmup=4 --batch_size=16 \
      --seq_len=2048 --selective_ckpt --data_kind=ufweb --out_dir=prof/baseline

Only rank 0 dumps the trace; other ranks profile internally for symmetry but
discard their output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import profile, record_function, ProfilerActivity, schedule

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import MoEModel, small_config
from optim import Muon, make_param_groups, WSDSchedule
from train.data import SyntheticTokens
from train.loop import maybe_selective_ckpt, init_dist
from train.ufweb import make_loader as make_ufweb_loader, LoaderToGPU


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--attn_backend", default="sdpa")
    p.add_argument("--ns_mode", default="fp32")
    p.add_argument("--moe_backend", default="bmm")
    p.add_argument("--selective_ckpt", action="store_true")
    p.add_argument("--out_dir", default="prof/baseline")
    p.add_argument("--data_kind", default="ufweb", choices=["synthetic", "ufweb"])
    p.add_argument("--bucket_cap_mb", type=int, default=25)
    p.add_argument("--foreach_opt", action="store_true")
    args = p.parse_args()

    rank, world, local = init_dist()
    cfg = small_config(attn_backend=args.attn_backend, moe_backend=args.moe_backend)
    model = MoEModel(cfg).cuda()
    if args.selective_ckpt:
        maybe_selective_ckpt(model)
    if world > 1:
        model = DDP(model, device_ids=[local], find_unused_parameters=True,
                    gradient_as_bucket_view=True, bucket_cap_mb=args.bucket_cap_mb)
        if args.selective_ckpt:
            model._set_static_graph()

    matrix, non_matrix = make_param_groups(model.module if world > 1 else model)
    opt = Muon(matrix_params=matrix, non_matrix_params=non_matrix,
               lr=3e-4, ns_mode=args.ns_mode, foreach=args.foreach_opt)

    if args.data_kind == "ufweb":
        loader = make_ufweb_loader(seq_len=args.seq_len, batch_size=args.batch_size,
                                   num_workers=4, rank=rank, world_size=world)
        data = LoaderToGPU(loader)
        def _next():
            ids, lbl, _ = data.next_batch()
            return ids, lbl
    else:
        data = SyntheticTokens(cfg.vocab_size, args.batch_size, args.seq_len,
                               seed=rank)
        def _next():
            return data.next_batch()

    os.makedirs(args.out_dir, exist_ok=True)
    out_jsonl = os.path.join(args.out_dir, f"summary_rank{rank}.json")

    sched_obj = schedule(wait=1, warmup=args.warmup, active=args.steps, repeat=1)

    def trace_handler(prof_):
        if rank == 0:
            ev = prof_.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
            with open(os.path.join(args.out_dir, "top_kernels.txt"), "w") as fh:
                fh.write(ev)
            # also dump chrome trace
            prof_.export_chrome_trace(os.path.join(args.out_dir, "trace.json"))

    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    loss_scale = 2.0 ** 14
    fwd_times, bwd_times, opt_times = [], [], []
    with profile(activities=activities, schedule=sched_obj,
                 on_trace_ready=trace_handler,
                 with_stack=False, record_shapes=False) as prof_:
        for step in range(args.warmup + args.steps + 2):
            ids, labels = _next()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with record_function("fwd"):
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    out = model(ids, labels=labels)
            _, lm_loss, aux = out
            loss = lm_loss
            if aux is not None:
                loss = loss + cfg.router_z_coef * aux["z_loss"] + cfg.router_aux_coef * aux["aux_loss"]
            torch.cuda.synchronize(); t1 = time.perf_counter()
            with record_function("bwd"):
                opt.zero_grad()
                (loss * loss_scale).backward()
            torch.cuda.synchronize(); t2 = time.perf_counter()
            with record_function("opt"):
                inv = 1.0 / loss_scale
                params = list(model.module.parameters() if world > 1 else model.parameters())
                for pp in params:
                    if pp.grad is not None:
                        pp.grad.data.mul_(inv)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            torch.cuda.synchronize(); t3 = time.perf_counter()
            target_model = model.module if world > 1 else model
            if aux is not None:
                target_model.step_router_biases(aux["counts_per_layer"])
            if step >= args.warmup + 1:
                fwd_times.append(t1 - t0)
                bwd_times.append(t2 - t1)
                opt_times.append(t3 - t2)
                if rank == 0:
                    print(f"[step {step}] fwd={1000*(t1-t0):.1f}ms bwd={1000*(t2-t1):.1f}ms "
                          f"opt={1000*(t3-t2):.1f}ms loss={loss.item():.3f}")
            prof_.step()

    if rank == 0:
        import statistics as st
        summary = {
            "fwd_med_ms": 1000 * st.median(fwd_times) if fwd_times else None,
            "bwd_med_ms": 1000 * st.median(bwd_times) if bwd_times else None,
            "opt_med_ms": 1000 * st.median(opt_times) if opt_times else None,
            "step_med_ms": 1000 * st.median(a+b+c for a, b, c in zip(fwd_times, bwd_times, opt_times)),
            "n_timed": len(fwd_times),
            "config": vars(args),
        }
        with open(out_jsonl, "w") as fh:
            json.dump(summary, fh, indent=2)
        print(json.dumps(summary, indent=2))

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
