# RESEARCH — sources consulted for the spec

These are the building-blocks we'll need, with where to look them up rather
than full re-derivations. We're rebuilding pieces that already exist
elsewhere; the value here is in stitching them together for V100 and
measuring the deviations.

## MoE routing — sigmoid + aux-loss-free + z-loss

- **DeepSeek-V3 paper** (arXiv 2412.19437) — origin of the "aux-loss-free"
  bias update: maintain a per-expert bias `b_i` that is **added to the
  router logit** for top-k selection but **excluded from the routing-weight
  computation**. Online update: increment by `u` on under-loaded experts,
  decrement by `u` on over-loaded ones. We use sigmoid + bias, not softmax
  + bias, on the router logits as the plan calls out.
- **z-loss** — Switch Transformer / ST-MoE: `((logsumexp(logits, dim=-1)) ** 2).mean() * z_coef`. Forces
  the un-normalized router logits to stay near unit scale, which is the
  thing that actually NaNs in fp16 if you don't bound it.
- Tiny aux-loss (per ST-MoE Eq. 4): `aux = n_experts * sum(f_i * p_i)` where
  `f_i` = fraction of tokens routed to expert i and `p_i` = mean
  routing-weight at expert i. Coefficient ≪ z-loss coefficient.

## GQA + QK-norm + QK-gain + SmearGate + partial RoPE

- **GQA** — Ainslie et al. arXiv 2305.13245. Standard repeat_kv before
  attention matmul.
- **QK-norm**: Henry et al. arXiv 2010.04245 / Gemma-2; multiplicative
  `gain` parameter is the variant from Pile/MosaicML "training tricks".
  RMSNorm applied to Q and K **per-head** before scoring.
- **SmearGate**: the per-head learned scalar on V before attention output —
  acts like a per-head gate. Empirically stabilizes attention at depth on
  small models (open-DeepMind / Gemma observations).
- **Partial RoPE**: apply RoPE to first `head_dim // 2` channels, leave the
  rest unrotated. Standard in GPT-NeoX / Gemma.

## Muon — orthogonalized momentum + Newton-Schulz

- **Keller Jordan's Muon**: orthogonalize the momentum buffer with five
  steps of Newton-Schulz on `M @ Mᵀ` polynomial → use the orthogonalized
  matrix as the update. AdamW for everything not a 2-D weight matrix
  (embed, router, biases, head, norms, scalars).
- **Dao-Lab FP16 NS recipe (2025)**: instead of casting to fp32 inside NS,
  normalize the matrix `G = G / (‖G‖₂ + 1e-7)` and apply a 1.02 safety
  factor on the NS polynomial coefficients — this keeps the iteration
  numerically stable in fp16 and saves wall-clock. This is one of the
  optimizations we validate.

## WSD schedule

- Warmup → constant → square-root decay (per "WSD" / DeepSeek schedule).
  Concretely: warmup over `w_steps`, hold at peak for the bulk, decay over
  the final 10-20% by `1 / sqrt(progress)`. EMA only active during decay.

## Flash-Attention on V100

- `~/flash-attn-volta/` — sister project. Triton 2.3 forward + backward,
  drop-in for SDPA. README claims 1.85× at seq=4096 on Qwen2.5-0.5B
  prefill. We validate at our shape (seq=2048, GQA 8:2, head_dim 64).

## Triton MoE dispatch

- The standard "permute + grouped GEMM" pattern (vLLM, Megablocks,
  fused-moe in HuggingFace candle): bucket-sort tokens by expert, run a
  batched matmul where each expert sees only its assigned tokens, then
  scatter-add back. Triton kernel fuses the gather into the matmul tile
  load, saving the explicit permute pass. We measure the Triton variant
  against a torch.bmm baseline.

## Sister projects

- `~/flash-attn-volta/` — kernel + HF patches. README + REAL_MODEL.md.
- `~/ml-intern-runs/torch-compile-volta-cp-16k/` — `tc_volta` torch.compile
  wrapper that knows about Volta's quirks (forbids `reduce-overhead`,
  shims triton runtime API drift). Documented in TORCH_COMPILE_VOLTA.md.
  We measure `tc_volta.compile_layers` on our model.
