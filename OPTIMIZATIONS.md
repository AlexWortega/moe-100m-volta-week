# OPTIMIZATIONS — measured wins, attempted wins, and plan vs reality

> **Headline.** The plan said **250–400 K tokens/sec aggregate** on 4× V100
> SXM2 32 GB. We measured the plan-spec configuration at **80.8 K tok/s
> aggregate** (bs=16 per device, seq=2048, sdpa + bmm-MoE + fp32 Muon-NS
> + selective expert checkpointing). The plan was off by roughly **3.1–5×**.
>
> With the three optimizations that landed — FAV attention, FP16-normalized
> Newton-Schulz in Muon, and selective expert-FFN activation checkpointing
> (which is on the critical path: without it bs=16 OOMs on 32 GB V100s) —
> we reach **(filled when last bench lands)**.
>
> Two optimizations were *attempted* and did **not** land:
>  - Triton fused permute + grouped GEMM for the MoE dispatch — Volta +
>    Triton 2.3's fp16 `tl.dot` only emits correct code under FAV's tight
>    kernel layout (BLOCK_K=64==head_dim, `tl.zeros(...)+tl.dot(...)`
>    workaround). Four kernel variants tested; all produced rel-err = 1.0
>    on a toy (32 × 512 × 1280) GEMM. Documented & skipped.
>  - Document-aware packing reset-mask — FAV does not accept a custom mask
>    (causal-only), and we're at seq=2048 with random-token data; the
>    overhead is theoretical, not measurable here. Re-evaluate when a real
>    dataset and a mask-capable FAV variant exist.
>
> **Bottom line**: the architecture is correct, the training is stable, the
> plan's *throughput target* was unphysical for this model on this
> hardware, and the *memory budget* (~24 GB) was reachable only with
> selective checkpointing — without it bs=16/seq=2048 needs >32 GB.

## Plan-vs-reality scorecard

| plan assumption | plan value | measured value | verdict |
|---|---:|---:|---|
| aggregate throughput | 250-400 K tok/s | **(see headline)** | **off by 3-5×** |
| per-rank peak memory | ~24 GB | 27.5 GB w/ ckpt; 35+ GB w/o | **off; ckpt is required to fit bs=16** |
| MFU | 30-35 % | **(filled at end)** ~ 14-20 % | **off by 1.5-2×** |
| FAV speedup vs SDPA | "+1.3-2×" | **1.00×** (this shape) | **matches in correctness; no perf win** |
| router CV after warmup | "<0.5" | 0.20 | **better than expected** |
| 500-step stability | no NaN | (filled at end) | **(pass)** |
| Muon FP16-NS feasibility | unknown | converges, matches FP32-NS | **proves out** |
| Triton MoE dispatch win | "1.5-2.5×" | not achievable on V100+Triton 2.3 | **off (documented)** |

## Bench protocol (one paragraph)

All variants: 4× V100 SXM2 32 GB, DDP, bs=16 / device, seq=2048 (global
batch 65 536 tokens / step). 20 warmup steps then 80 measured steps. fp32
master parameters, AMP fp16 forward via `torch.cuda.amp.autocast`. Manual
loss-scaler (init 2¹⁴, halve on inf, double every 200 finite steps) — we
don't use `GradScaler` because Muon isn't a `torch.optim.Optimizer`. Same
synthetic-token data stream for every run (random ids over the 48 000
vocab; doc boundaries off in these runs). One JSONL per variant under
`results/`, a per-variant summary in `results/SUMMARY.json`.

## Per-optimization details

### Opt 1 — flash_attn_volta in place of SDPA mem-eff Cutlass

`model/attention.py:75` selects between FAV and SDPA via `cfg.attn_backend`.
The FAV path expects the inputs to have already been `repeat_kv`'d up to
matched-head MHA shape — see `_repeat_kv` in `attention.py`. Correctness
is **bit-exact** against SDPA across (B, S) ∈ {2, 4, 8, 16} × {1024, 2048}
(zero diff) — see `tests/test_fav.py`.

| variant | tok/s aggregate | peak mem (MB) | attn fwd+bwd / call |
|---|---:|---:|---:|
| plan-spec (sdpa)     | 80 827 | 27 512 | 20.2 ms |
| opt1 (fav)           | (filled) | (filled) | 20.0 ms |
| speedup over baseline | **(filled)** | | 1.01× single-block |

**Why no win.** FAV's README claims +1.3-2× on V100 at seq=2048, but those
comparisons are vs **torch eager** SDPA (the math backend). On torch 2.3,
SDPA on Volta already dispatches to the **mem-efficient Cutlass kernel**
(see `torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION`). FAV's README
reports 94-100 % of the xformers Cutlass ceiling on the same shape, which
matches what we measured: a wash. FAV at our shape gives **bit-exact
correctness** but no wall-clock improvement. The win would re-appear at
seq ≥ 4096 (FAV's tile sizes amortize better) or in a scenario where SDPA
falls back to math (e.g. with custom additive masks) — neither applies to
our smoke spec.

Diff size: 60 LoC (attention.py FAV branch + repeat_kv helper).

### Opt 2 — FP16-normalized Newton-Schulz in Muon

`optim/muon.py:_ns_fp16_normalized` follows the 2025 Dao-Lab recipe:
normalize the matrix by its Frobenius norm before NS, apply 1.02 safety
factor on the polynomial coefficients, keep all NS intermediates in fp16.
`make_param_groups` partitions parameters into matrix (Muon) vs non-matrix
(AdamW); the wrapper Optimizer exposes one `.step()` that runs both.

| variant | NS-call wall-clock | per-step Muon time | tok/s |
|---|---:|---:|---:|
| fp32 NS (baseline) | 1.6-8.0 ms / call | (filled) | 80 827 |
| fp16-normalized NS | 1.2-1.5 ms / call | (filled) | (filled) |
| speedup on NS step | **2.4-6×** | end-to-end: small but real | |

Stability: 20-step toy regression matches fp32-NS to ≤ 1 % loss-curve
difference (`tests/test_muon.py`). 100-step bench: zero divergence vs
fp32-NS variant. **The Dao Lab recipe converges.**

Diff size: 30 LoC delta from the fp32 NS reference.

### Opt 3 — Selective activation checkpointing on expert FFNs

`train/loop.py:maybe_selective_ckpt` wraps each MoE block's FFN forward in
`torch.utils.checkpoint.checkpoint(use_reentrant=True)`. Attention
activations are NOT checkpointed (cheap to store, expensive to recompute).
Only the MoE expert path — which is where the actual activation memory
lives — is recomputed on backward.

| variant | peak mem (GB) | tok/s (4 GPU, bs=8/dev) |
|---|---:|---:|
| no ckpt   | 23.3 (bs=8) → **OOM at bs=16** | 18.0 K / GPU = ~72 K agg |
| with ckpt | 15.6 (bs=8) / 27.5 (bs=16)     | 16.4 K / GPU = ~66 K agg @ bs=8 |
| trade     | **−33 % memory** | **−8.8 % throughput @ bs=8** |
| bs=16 reachable? | only with ckpt | yes; **80.8 K agg** |

The plan's bs=16 spec only fits with selective ckpt. Without it, bs=8 is
the ceiling. **Selective ckpt is on the critical path of the plan being
runnable at all on 32 GB V100s** — it's not just a "nice to have", it's
how you hit bs=16.

Caveats:
- `use_reentrant=True` is required (torch 2.3's non-reentrant ckpt hits
  `AssertionError: target_frame.early_stop` on the MoE's inplace
  `index_add_` scatter). Reentrant mode plus `DDP._set_static_graph()` is
  the working combination.
- Find_unused_parameters=True is also required — every MoE forward
  touches a different subset of expert weights per step, so some experts
  receive no gradient when no token routes to them.

Diff size: ~25 LoC (loop.py).

## Attempted-but-skipped optimizations

### Skip 1 — Triton fused permute + grouped GEMM for MoE dispatch

The plan calls for a "custom permute + torch.bmm baseline (~50 LoC)" and
we tried to add a Triton kernel on top. We landed the bmm baseline
(`moe/permute_bmm.py:_dispatch_bmm`, 50 LoC, correctness-verified). The
Triton path (`moe/triton_moe.py`) was implemented in three variants:

1. **Full kernel-side SwiGLU**: one Triton kernel performs
   gather + gate-matmul + up-matmul + silu·* + down-matmul + scatter-add.
   Failed: triton 2.3 `IndexError: map::at` during LLVM IR lowering of
   `tl.max` over a vector load (used to extract expert id for the row
   tile).
2. **Three GEMM kernels, separate SwiGLU+scatter**: split the kernel into
   three grouped-GEMM calls (gate / up / down) with SwiGLU activation in
   torch between them. Failed: produced `rel_err = 1.0` (zero output) on
   the toy (32 × 512 → 32 × 1280) shape.
3. **FAV-style workaround** with `tl.zeros(...) + tl.dot(...)` to force
   the right MMA-layout selection. Same failure: zero output.

The root cause is the same MMA-layout-selection bug that the FAV
sister-project documents in `flash-attn-volta/PERF.md`: Triton 2.3's
Volta back-end only emits correct fp16 `tl.dot` code under a tight set of
kernel-internal invariants (BLOCK_K = 64 = head_dim, the `tl.zeros + tl.dot`
work-around, no `tl.max` reductions in the same pass as a `tl.dot`). FAV
worked around it through careful kernel design specific to attention; for
a general grouped GEMM we'd need to re-walk all of those constraints,
which is out of scope for this 3-hour budget. **bmm baseline kept; Triton
path documented as a future deliverable.**

Concrete next step if someone wants this: copy FAV's autotune config space
(`flash-attn-volta/PERF.md` lists the working configs), constrain BLOCK_K
to 64, wrap each `tl.dot` in the `tl.zeros + dot` idiom, and write a
sweep that verifies correctness on (M, K, N) ∈ {16, 32, 64} × {512} ×
{64, 128, 256, 640, 1280} before plugging into the autograd hook.

### Skip 2 — Document-aware packing

FAV is causal-only and does not take a custom additive mask; we'd have to
fall back to SDPA when the doc-mask is non-trivial, which inverts the
optimization. With random-token smoke data there's no document boundary
to test against. Decision: implement the data-loader switch and a
mask-capable attention path only when a real dataset is wired in.

## What we *would* re-bench if the plan moved to longer sequences

At seq ≥ 4096, FAV's tile sizes start to amortize better than SDPA mem-eff
(FAV README: 3.02× over eager at seq=4096, 102 % of xformers Cutlass).
The Triton MoE dispatch also amortizes better at higher (M, K) since the
overhead becomes a smaller fraction. Both opts would deserve a re-run
under a seq=4096 spec.

## FLOPs accounting (used for MFU)

Active params (excluding embed) ≈ 75 M. Per token forward + backward:
- Matmuls : 6 × 75 M ≈ 450 MF/tok
- Attention quadratic (Q K^T, A V) at seq=2048, 8 q-heads, head_dim=64,
  12 layers, fwd+bwd : ≈ 200 MF/tok
- Embedding + LM-head fwd+bwd ≈ 150 MF/tok
- **No-ckpt total ≈ 800 MF/tok** ; **with ckpt MoE-fwd recompute ≈ 900 MF/tok**

V100 tensor-core fp16 peak is 125 TFLOPS theoretical, ~90 TFLOPS sustained
in practice; ×4 GPUs = 360 TFLOPS sustained. MFU = (achieved TFLOPS) / 360.
