# PLAN — implementation roadmap

## 1. Sizing the architecture to "100M active"

Targets from the plan: **100M active**, 12 layers, d=512, GQA 8:2, vocab
48 000, 8 routed + 1 shared experts top-2, tied embeddings.

The plan does *not* fix `d_ff`. Working backwards from 100M active:

| component | params per layer | layers | total |
|---|---:|---:|---:|
| tied embedding (48 000 × 512) | — | — | 24.58 M |
| attention block (GQA 8:2, d=512, d_h=64) | 0.66 M | 12 | 7.86 M |
| **active** FFN per MoE layer (3 experts × SwiGLU(d=512, d_ff=1280)) | 5.90 M | 11 | 64.90 M |
| dense FFN layer 1 (1 SwiGLU(d=512, d_ff=1280)) | 1.97 M | 1 | 1.97 M |
| router + norms + gains | ~5 K | 12 | 0.05 M |
| **active total** | | | **~99.4 M** ✓ |

For "total" (all 8 routed + 1 shared experts materialized):

| component | total |
|---|---:|
| embedding (tied) | 24.58 M |
| 11 MoE layers × (attn + 9 experts × 1.97 M) | 202.36 M |
| 1 dense layer (attn + 1 expert) | 2.63 M |
| norms / router / gains | 0.05 M |
| **stored total** | **~229.6 M** |

Final `ModelConfig`:

```
vocab_size       = 48000
d_model          = 512
n_layers         = 12
n_q_heads        = 8
n_kv_heads       = 2
head_dim         = 64
rope_partial     = 32              # half of head_dim
d_ff             = 1280            # 8/3 d, rounded to multiple of 64
n_routed_experts = 8
n_shared_experts = 1
top_k            = 2
moe_first_layer  = 1               # layer 0 is dense
router_z_coef    = 1e-3
router_aux_coef  = 1e-4
bias_update_rate = 1e-3
max_seq_len      = 2048
tie_embeddings   = True
```

## 2. Throughput sanity check (matches my disagreement with the plan's headline)

FLOPs per token, active path:
- non-embed active params ≈ 75 M → matmul FLOPs ≈ 6 × 75 M = 450 MF/token (fwd+bwd)
- attention QK^T + AV at seq=2048, n_q=8, d_h=64, 12 layers → ≈ 240 MF/token
- **total ≈ 690 MF/token**

V100 peak fp16 = ~14 TFLOPS sustained matmul. 4 GPUs = 56 TFLOPS.
At 30 % MFU: 56 × 0.3 / 0.690 = **~24 K tok/s/GPU = ~96 K aggregate**.

The plan's headline **250-400 K tok/s aggregate is not physically reachable**
on 4× V100 for this active-flop count. Expected reality: **40-100 K
aggregate** depending on attention kernel and dispatch overhead. We will
measure and document the divergence.

## 3. Files

```
model/
  __init__.py
  config.py          # ModelConfig dataclass + factory
  rope.py            # partial RoPE
  norm.py            # RMSNorm + QK-norm w/ per-head gain
  attention.py       # GQA + QK-norm + QK-gain + SmearGate + partial RoPE
                     # + FAV path + SDPA fallback
  expert.py          # SwiGLU expert (used by dense + MoE)
  router.py          # sigmoid router + bias update + z-loss + aux
  moe.py             # MoE block: dispatch -> experts -> combine
  block.py           # decoder block (dense | MoE choice)
  model.py           # MoEModel top-level + tied embed/head + muP-output
moe/
  permute_bmm.py     # torch.bmm baseline + Triton kernel + auto-dispatch
optim/
  muon.py            # Muon w/ fp16-normalized NS + AdamW for non-matrix
  schedule.py        # WSD + EMA wrapper
train/
  loop.py            # DDP training loop, AMP, grad-accum, logging
  data.py            # constant-doc emitter (smoke) + (optional) FineWeb shim
bench/
  throughput.py      # 4-GPU bench harness, JSONL output
tests/
  test_smoke.py      # 1-GPU forward + backward, param count, no NaN
  test_router.py     # router balance + bias update + z-loss
  test_muon.py       # NS stability (fp16-normalized)
  test_fav.py        # FAV vs SDPA correctness in our attention shape
  test_permute_bmm.py# torch.bmm vs triton MoE dispatch correctness
```

## 4. Optimization plan (≥3 wins required)

| # | optimization | predicted win | measurement |
|---|---|---|---|
| 1 | **flash_attn_volta** in place of SDPA for attention | 1.3-2× attention wall-clock, less peak mem | bench attention-only + end-to-end step time |
| 2 | **Triton fused permute + grouped GEMM** for MoE dispatch | 1.5-2.5× expert-FFN wall-clock | bench MoE-only + end-to-end step time |
| 3 | **Selective activation checkpointing on expert FFNs only** (keep attention activations) | -3 to -6 GB peak mem at no/minor throughput cost | peak mem comparison |
| 4 | **FP16-normalized Newton-Schulz** in Muon (Dao Lab 2025) | Muon step time -30 %, no convergence drift | smoke run with both, compare loss curves |
| 5 | **Document-aware packing reset mask** | "free" if FAV ignores it well, otherwise measure | step time delta with reset enabled |
| 6 | **tc_volta.compile_layers on the dense/expert FFNs** | inductor fusion of RMSNorm + GLU + linear, ~5-15 % | bench step time |

We will land the top 3 before declaring done. The plan budget asks for **3+**;
we aim for FAV + Triton-permute + selective-ckpt, with Muon-fp16-NS and
tc_volta as stretch.

## 5. Throughput-bench protocol

For each variant:
- 4-GPU DDP, batch=16 per device, seq=2048, grad accum=1.
- 50 warmup steps (caches + autotune), then 500 measured steps.
- Per step JSONL: `step, loss, lm_loss, z_loss, aux_loss, router_cv,
  router_entropy_bits, tok_per_s, peak_mem_mb, wall_ms`.
- Sanity gates after warmup: `loss != loss` → abort with `error`; router
  entropy < 0.5 bit / cv > 4 → log "router_collapsing" but continue.

## 6. Success criteria

- Param count 100 M ± 10 % (≥ 90 M, ≤ 110 M).
- Smoke: 500 steps without NaN.
- Loss decreases monotonically on a smoothed window (no plateau at init).
- For each landed optimization: bench moves in the predicted direction, and
  the OPTIMIZATIONS.md row is filled with real numbers.
- VERIFY.md: every section verdict is `pass`, except generation quality
  which is N/A on a 500-step smoke (we say so explicitly).
