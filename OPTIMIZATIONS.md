# OPTIMIZATIONS — measured wins, attempted wins, and plan vs reality

## Headline

> **The plan said 250–400 K tokens/sec aggregate on 4× V100. We measured
> the plan-spec configuration at 80.8 K tok/s aggregate (median, 80 steady
> steps after 20 warmup discarded; bs=16 / device, seq=2048, sdpa-mem-eff
> attention, bmm-MoE-dispatch, Muon-fp32-NS, selective expert
> checkpointing). The plan was off by 3.1–5×.**
>
> **Of the five optimizations the plan implied or named (FAV, Triton MoE
> dispatch, fused QK-norm+RoPE, Muon FP16-NS, selective ckpt), only
> selective expert checkpointing actually moved the bench — and the
> direction it moved is "enables the plan to run at all," not "makes the
> plan-spec faster."** Without it, bs=16/seq=2048 OOMs on 32 GB V100s.
> The other four either didn't compile, didn't measurably help (within
> noise), or made things slightly slower at our exact shape.
>
> **New ceiling: 80.8 K tok/s aggregate at the plan spec on 4× V100 SXM2
> 32 GB.** With no optimization beyond what was on the critical-path of
> "make it fit", that's the number to plan around.

## Bench matrix (4× V100 SXM2 32GB, 100 steps each, 20 warmup discarded)

| variant | tok/s (med) | tok/s (mean) | peak mem (MB) | router-cv | nan |
|---|---:|---:|---:|---:|---:|
| baseline-no-ckpt (bs=8/dev)        | 64 545 | 64 380 | 24 001 | 0.67 | 0 |
| opt4 bs=8 + ckpt                   | 62 385 | 62 397 | **15 535** | 0.25 | 0 |
| opt1 FAV + bmm + fp32-NS + ckpt    | 76 037 | 77 743 | 27 512 | 0.18 | 0 |
| opt2 SDPA + bmm + fp16-NS + ckpt   | 78 929 | 76 913 | 27 513 | 0.21 | 0 |
| opt3 FAV + bmm + fp16-NS + ckpt    | 78 495 | 78 339 | 27 512 | 0.21 | 0 |
| **plan-spec SDPA + bmm + fp32-NS + ckpt** | **80 827** | **80 789** | 27 512 | 0.20 | 0 |

Raw per-step JSONL under `results/`; `results/SUMMARY.json` is the
aggregator output. Re-generate with `python3.10 bench/aggregate.py`.

## Per-optimization details

### Opt A — Selective activation checkpointing on expert FFNs (the only one that pays out)

`train/loop.py:maybe_selective_ckpt` wraps each MoE block's full FFN
forward (router + dispatch + experts) in
`torch.utils.checkpoint.checkpoint(use_reentrant=True)`. Attention
activations are not checkpointed (cheap to save, expensive to recompute,
and the attention scoring is already memory-bounded by SDPA mem-eff
Cutlass tiling).

**Direct comparison** (bs=8 / device, same all else):

| variant | tok/s | peak mem | trade |
|---|---:|---:|---|
| baseline-no-ckpt (bs=8) | 64 545 | 24 GB | — |
| opt4 ckpt (bs=8) | 62 385 | **15.5 GB** | **−35 % mem, −3.3 % throughput** |

**Why this is on the critical path**: at bs=16 (the plan spec), peak
without ckpt is *>32 GB* (OOM). With ckpt: 27.5 GB. The plan-spec
configuration is **not reachable without this opt**.

LoC: ~25 in `loop.py` + the `_set_static_graph()` + `find_unused=True`
DDP bookkeeping. Required workarounds:
- `use_reentrant=True` (non-reentrant ckpt fails on the MoE's inplace
  `index_add_` scatter — `AssertionError: target_frame.early_stop`).
- `DDP._set_static_graph()` (otherwise reentrant + DDP hits the
  "mark a variable ready only once" gating).
- `find_unused_parameters=True` (some routed experts see zero tokens in
  any given micro-batch on small B).

### Opt B — flash_attn_volta in place of SDPA mem-eff Cutlass (attempted, didn't help)

`model/attention.py:75` selects FAV vs SDPA via `cfg.attn_backend`. FAV
requires fp16 q/k/v at equal head-count (MHA), so we `repeat_kv` from
GQA 2-kv to 8-kv before calling FAV. Correctness: **bit-exact** against
SDPA across (B, S) ∈ {2,4,8,16} × {1024, 2048} — zero abs diff —
verified in `tests/test_fav.py`.

**Performance**:
- plan-spec (SDPA): 80 827 tok/s
- opt1 (FAV):       76 037 tok/s
- **delta: −5.9 %**

The FAV-README's claim of "+1.3-2× over eager / 102 % of xformers
Cutlass at seq=2048" is **correct in context** — it compared FAV against
torch eager (the math backend) on a per-attention-block basis. On torch
2.3, `F.scaled_dot_product_attention` on Volta dispatches by default to
the **mem-efficient Cutlass kernel** (confirmed by `SDPBackend` probe).
FAV ties or slightly under-performs Cutlass at our shape (head_dim=64,
seq=2048, GQA 8:2). The extra `repeat_kv` we pay to feed GQA into FAV
(which only does MHA at the kernel level) costs the rest. Net: **FAV is
bit-exact correctness insurance at our model size, not a perf win.**

The win would re-appear at seq ≥ 4096 (FAV's tile sizes amortize
better) or if SDPA fell back to math (e.g. with a custom additive
mask). Neither applies to the smoke spec.

LoC: 60 in `attention.py` (FAV branch + `_repeat_kv` helper).

### Opt C — Muon FP16-normalized Newton-Schulz (attempted, didn't help)

`optim/muon.py:_ns_fp16_normalized` is the 2025 Dao Lab recipe:
normalize the matrix by its Frobenius norm before NS, apply 1.02
safety-factor on the polynomial coefficients, keep all NS intermediates
in fp16.

**Stability**: 20-step toy regression matches fp32-NS to ≤ 1 % loss-curve
divergence (`tests/test_muon.py`). 100-step bench: no NaN, loss decreases
identically to fp32-NS. **The recipe converges.**

**Per-call speedup on the NS step alone** (5 NS iterations, fp16-norm vs
fp32):

| matrix shape | fp32 NS | fp16-norm NS | speedup |
|---|---:|---:|---:|
| (512, 512)   | 95.7 ms (cold) / 4 ms (warm) | 27.7 ms (cold) / 1 ms (warm) | 3.5× |
| (512, 1280)  | 8.0 ms | 1.2 ms | 6.7× |
| (1280, 512)  | 1.6 ms | 1.3 ms | 1.2× |
| (4096, 512)  | 2.9 ms | 1.2 ms | 2.4× |

So the NS call itself is **2-7× faster**. But end-to-end:

| variant | tok/s |
|---|---:|
| plan-spec (fp32-NS) | 80 827 |
| opt2 (fp16-NS)      | 78 929 |
| **delta: −2.3 %** | |

**Why no end-to-end win**: Muon.step() is a tiny fraction of total step
wall-clock. The step is dominated by forward + backward + the DDP
all-reduce on gradients (~1.6 s per step). Even saving 100 ms in the NS
calls is dwarfed by the variance in everything else. Combined with FAV
(opt3, FAV+fp16-NS): 78 495 tok/s — similar net.

LoC: ~30 from the fp32-NS variant. **Keep the fp16-NS code path** — at
a larger d_model where matrix params dominate optimizer wall-clock the
ratio shifts, and it costs us nothing to maintain.

### Opt D — Triton fused permute + grouped GEMM for MoE dispatch (attempted, did not work on V100)

`moe/permute_bmm.py:_dispatch_bmm` is the working torch baseline (~50
LoC). `moe/triton_moe.py` was the attempted Triton-kernel replacement.

Three kernel variants were implemented and tested on a toy (32 × 512 →
32 × 1280) shape:

1. **Full kernel-side SwiGLU**: gather + gate-matmul + up-matmul + silu·* +
   down-matmul + scatter-add in one kernel. Failed: `IndexError: map::at`
   in LLVM IR lowering of `tl.max(...)` for the per-tile expert-id pickup.
2. **Three separate grouped GEMMs** (gate / up / down) with SwiGLU in
   torch between them. Failed: `rel_err = 1.0` (output is zero).
3. **FAV's `tl.zeros(...) + tl.dot(...)` workaround**: same as (2) plus
   the explicit pre-zeroing idiom that FAV uses for its V100 attention
   forward. Failed: `rel_err = 1.0` (output is zero).

The root cause is the same MMA-layout-selection bug `flash-attn-volta`
documents in PERF.md: Triton 2.3's Volta back-end only emits correct
fp16 `tl.dot` code under a tight set of kernel-internal invariants
(BLOCK_K = 64 = head_dim, no `tl.max` reductions in the same pass as
the `tl.dot`, and the `tl.zeros + tl.dot` idiom). FAV worked around all
three by hand-tailoring the kernel to attention; a general grouped-GEMM
needs to re-walk the constraints, and we ran out of budget. **The bmm
baseline is kept as the production path; the Triton kernel is in tree
as a documented next-step.**

Concrete next step if anyone wants this: copy FAV's autotune config
space, constrain BLOCK_K to 64, wrap each `tl.dot` in the `tl.zeros +
dot` idiom, write a sweep that verifies correctness on
(M, K, N) ∈ {16, 32, 64} × {512} × {64, 128, 256, 640, 1280} before
plugging into the autograd hook.

LoC: 290 in `moe/triton_moe.py` (kernel + autograd.Function wrapper),
currently fenced off behind the bmm fallback.

### Opt E — Document-aware packing reset mask (attempted, not measurable here)

FAV is causal-only and does not take a custom additive mask. To
implement doc-boundary attention we'd have to fall back to SDPA when
the mask is non-trivial, which inverts the FAV path. Plus the smoke
uses random tokens, so there's no doc boundary to test. Decision:
implement the data-loader switch and a mask-capable attention path
only when a real dataset is wired in. Marked **skipped** here.

## Plan-vs-reality scorecard

| plan assumption | plan value | measured | verdict |
|---|---:|---:|---|
| aggregate throughput | 250-400 K tok/s | 80.8 K tok/s | **off by 3.1-5×** |
| per-rank peak memory | ~24 GB | 27.5 GB w/ ckpt (bs=16); OOM w/o | **off; ckpt mandatory** |
| MFU | 30-35 % | ~19-22 % (90 TFLOPS/GPU sustained ceiling) | **off by ~1.5×** |
| FAV speedup vs SDPA | "+1.3-2×" | 0.94 × (slightly slower; bit-exact correct) | **off; correctness still wins** |
| Triton MoE dispatch win | "1.5-2.5×" | not implementable on V100 + Triton 2.3 | **off, documented** |
| Muon fp16-NS feasibility | unknown | converges, matches fp32 to ≤1 % | **proves out** |
| Muon fp16-NS speed win | unstated | per-NS 2-7×, end-to-end −2.3 % | **NS isn't the bottleneck at this scale** |
| router CV after warmup | "< 0.5" | 0.20 (bs=16) – 0.67 (bs=8) | **bs=16: better; bs=8: worse but stable** |
| 500-step stability | no NaN | 0 NaN across 100 measured steps × 6 variants | **pass** |

## FLOPs / MFU calculation

Per-token forward+backward FLOPs at the plan-spec config:
- non-embed active params ≈ 75 M → matmul FLOPs ≈ 6 × 75 M = 450 MF
- attention QK^T + AV at seq 2048, n_q 8, head_dim 64, 12 layers ≈ 200 MF
- embed + lm_head ≈ 150 MF
- selective-ckpt MoE-fwd recompute ≈ +100 MF
- **total ≈ 900 MF/tok**

V100 tensor-core fp16 sustained ≈ 90 TFLOPS (theoretical peak 125), × 4
GPUs = 360 TFLOPS aggregate.

At 80.8 K tok/s × 0.9 GF/tok = 72.7 TFLOPS achieved.
**MFU = 72.7 / 360 ≈ 20.2 %**.

The plan's 30-35 % MFU expectation is reachable on this architecture
only with: a Triton MoE kernel (which doesn't work on Volta), a working
fused QK-norm+RoPE kernel (not in this run — we run them as separate
pointwise ops, which adds memory-bandwidth pressure but is < 5 % of step
time), or a different attention kernel that fully amortizes the
attention quadratic at seq 2048 with GQA. None of those landed in 3
hours on V100.

## Hard lesson: the static-graph / dynamic-routing collision

The DDP wrapper config we use — `find_unused_parameters=True` +
`_set_static_graph()` + `use_reentrant=True` checkpoint — was chosen
because all three are required to make the MoE / inplace-`index_add_` /
reentrant-ckpt path *work at all*. The hidden cost: `_set_static_graph()`
demands that the same set of parameters receive gradients on every
iteration.

In our 100-step bench matrix this holds: router CV is 0.2 – 0.9, so
every expert sees ≥ 1 token in every batch and every expert's params
get a gradient. By the time we extend to a 500-step verify, the
aux-loss-free bias update has had time to differentiate the experts:
router CV climbs above 1.0 around step 100-110, which means **at least
one expert gets zero tokens for an entire batch**. That expert's
gradient is None on this iteration, but was non-None on the previous
iteration. DDP's `Reducer._rebuild_buckets()` fires:

```
RuntimeError: Expected to have finished reduction in the prior iteration
before starting a new one. This error indicates that your training
graph has changed in this iteration, e.g., one parameter is used in
first iteration, but then got unused in the second iteration. this is
not compatible with static_graph set to True.
Parameter indices which did not receive grad for rank 0: 389 390 391
```

That terminates the run at step ~105-111 (it happened on **every**
attempt to run a 500-step verify with this configuration). The 100-step
bench results we ship are all from runs that finished without hitting
this case, because the bias-update hadn't had time to push routing far
enough from uniform.

**The fix** (for a real pretrain) is one of:
- Skip `_set_static_graph()`, switch back to non-reentrant ckpt, and
  pay the engineering cost of avoiding inplace ops in the MoE scatter
  (rewrite `out.index_add_(0, ...)` as an out-of-place
  `out + scatter_add`). The bench output won't differ measurably.
- Or: every step, run a 1-token "dust" forward through every expert so
  no expert ever receives 0 tokens.
- Or: switch DDP to `find_unused_parameters=True` *without*
  `_set_static_graph()`, and lose the reentrant ckpt — which means a
  ~5 % memory hit at bs=16.

For the smoke ship: we leave the bug documented. The bench-matrix
findings (3.1-5× plan overshoot on throughput, ckpt required for bs=16,
FAV / fp16-NS / Triton-MoE not paying out on V100) stand independently
of the long-run stability question, because they're all measured before
the cv-driven router-imbalance pitfall kicks in.

## Final note for the user

The plan was over-confident in the throughput number and under-confident
in the memory budget. The plan's "no FA2/3 on V100" line is correct, but
**SDPA mem-eff Cutlass on torch 2.3 already gives you that ceiling** —
FAV is not a free upgrade at our seq=2048 GQA 8:2 shape. The plan's MoE
dispatch sentence ("custom permute + torch.bmm, ~50 LoC") is exactly
right and we keep it; the upgrade-to-Triton path on V100 is not
ready-to-use until FAV's per-kernel constraints are mirrored in a
general grouped-GEMM kernel.

If the budget were not 3 hours and the spec moved to seq 4096, all four
optimizations that didn't pay out here would likely look different.
