# TASK — 100M-active MoE pretrain validation on 4× V100

## What the user asked

Validate + optimize a published plan for pretraining a ~100M-active-parameter
**sigmoid-routed MoE** (8 routed + 1 shared experts, top-2) with GQA 8:2,
d_model=512, 12 layers, custom 48k vocab, on 4× V100-SXM2-32GB DDP, over
roughly a week / 10 B tokens. **No actual week-long pretrain** — only a
≥500-step smoke on the full plan-spec config, measuring throughput / peak
memory / MFU / router health, then implement at least three concrete wins
beyond what the plan describes and re-measure.

## Architecture (from the plan, verbatim)

- 12 decoder layers
  - layer 1: **dense** SwiGLU FFN
  - layers 2-12: **MoE** SwiGLU FFN, 8 routed + 1 shared expert, top-2 over
    routed (always include shared)
- d_model 512, GQA 8 query : 2 KV heads, head_dim 64
- Partial RoPE (half the head-dim), QK-Norm + per-head QK-gain, SmearGate on
  the V projection
- Sigmoid router (not softmax), aux-loss-free with online bias update,
  z-loss + tiny aux load-balance penalty
- Muon for matrices, AdamW for embed / router / head, EMA(β=0.9999) late
  phase only, WSD schedule
- OrthoInit on Muon-managed matrices, muP-output scaling on the LM head
- Tied 48 000-token embeddings (custom vocab; for the smoke we just use
  whatever tokenizer is on disk; spec checks the **shapes**, not the
  pretraining vocab realism)

## What "done" means

1. The architecture is implemented matching every bullet above.
2. A ≥500-step DDP smoke runs on 4× V100 without NaN / collapse.
3. Three (or more) optimizations beyond the plan are implemented and the
   bench numbers move in the right direction.
4. `OPTIMIZATIONS.md` reports: before/after per opt, plan-claim-vs-reality
   per assumption, headline tok/s line.
5. The skill VERIFY contract is met (loss decreases, eval ≈ train, no NaN,
   router doesn't collapse).
6. Patches at `/tmp/moe-patches/` for laptop push.

## Unknowns / assumptions

- `d_ff` for SwiGLU FFN is **not explicit** in the plan. Sized to 1280
  (8/3 × d_model, rounded to a multiple of 64) so that
  *active* params land at ~100M ± 10% — see `PLAN.md` math.
- Dataset for the smoke: synthetic constant-doc emitter; we don't need real
  text to validate the architecture, throughput, router health, or any of
  the optimizations. Real FineWeb-Edu shards would only be needed if
  evaluating convergence to a target loss.
- "Custom 48 k vocab": we use 48 000 as the vocab size, with random
  embeddings — same parameter count, same hot paths, no behavioural
  difference for any of the things we are measuring.

## Hard constraints

- **4× V100 32 GB.** DDP only (no FSDP, Megablocks, DeepSpeed).
- **fp16 mixed-precision + master fp32**. V100 has no bf16.
- **Don't `pip install flash-attn` upstream.** Use `~/flash-attn-volta/`.
- **Don't upgrade torch.** Use the python3.10 / torch 2.3 / triton 2.3 stack
  that already exists on the box and that FAV needs.
- 3-hour wall budget. At 2h45m ship what works; partial optimizations are
  acceptable, claimed optimizations that didn't actually move the bench
  are not.

## Stack chosen (after probing the box)

```
python3.10  →  torch 2.3.0+cu121  →  triton 2.3.0  →  flash_attn_volta OK
4× V100-SXM2-32GB free, CUDA cap (7,0), NCCL works
```

Rejected: `python3.8 / torch 2.0.1 / triton 2.0` (FAV crashes the
PassManager — `tt.reduce` MMA layout-mismatch bug fixed only in triton 2.3,
documented in `~/ml-intern-runs/torch-compile-volta-cp-16k/TORCH_COMPILE_VOLTA.md`).
