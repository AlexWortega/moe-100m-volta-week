# 1B-token full pretrain plan

Round 3: take the round-2 winning bench config off the bench harness and
run it through a complete WSD pretrain pipeline on real Ultra-FineWeb (en).
The goal is not a new throughput number; it is to exercise every part of
the plan that wasn't exercised in rounds 1/2.

## Config (matches RESULTS_R2.md round-2 winner — verbatim)

- Model: `small_config()`, 99.35 M active / 229 M total
  - 12 layers (1 dense + 11 MoE)
  - d_model=512, GQA 8/2, head_dim=64, partial RoPE 32, QK-Norm, smear-gate
  - 8 routed + 1 shared expert, top-2, layer-1 first MoE
  - SwiGLU experts d_ff=1280
  - tied embed, vocab=48 000
- Optim: Muon (matrices, fp32-NS, grouped) + AdamW (rest, foreach=True)
- DDP: bucket_cap_mb=100, `find_unused=True`, `gradient_as_bucket_view=True`,
  `_set_static_graph()`
- Env: `NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_NSOCKS_PERTHREAD=4`
- Precision: fp16 AMP + fp32 master, manual loss scale, fp32 NS, fp32 CE
- Wrappers: `torch.compile(model, mode="default", dynamic=False)`, selective
  ckpt on MoE FFN with `use_reentrant=True`
- Batch: **bs=20 × 4 ranks × seq=2048 = 163 840 tokens/step**, no grad accum

## Token budget

- 6 100 steps × 163 840 tokens/step = **1.0 B tokens**
- Expected wall: 6 100 × ~1.7 s/step ≈ 10 400 s ≈ **2 h 53 m**
- Hard cap: 4 h (if wall hits 4 h and step < 6 000 → save + abort)

## WSD schedule (linear)

- Warmup 122 steps (2 %), linear 0 → 3e-4
- Stable 5 368 steps (88 %), constant 3e-4
- Anneal 610 steps (10 %), **linear** 3e-4 → 3e-5
- EMA on from step 5 490 (start of anneal), β=0.9999

## Data

- `openbmb/Ultra-FineWeb`, split=`en`, column=`content`
- streaming=True via existing `train/ufweb.py`
- num_workers=4, pin_memory=True, prefetch_factor=2, persistent_workers=True
- per-rank shard via `datasets.distributed.split_dataset_by_node`

## Eval

- 32-batch held-out slice every 1000 steps
- separate seed (`seed + 7919`), separate shuffle buffer
- writes `eval.log`: `step=N eval_loss=L tokens=T`

## Checkpoints

`ckpts/step_<N>.pt` at {1 000, 2 000, 3 000, 4 000, 5 000, 6 000} plus
`ckpts/final.pt` + `ckpts/final_ema.pt` + `ckpts/best.pt` (rolling-mean
champion). Each ckpt: `model`, `opt`, `sched`, `ema`, `step`, `rng`.
Retention: last 3 step-ckpts + best + final + final_ema.

## Resume safety check

After step 1 000 ckpt lands → SIGTERM → relaunch from ckpt → verify
step 1 001 loss is within fp16 noise (≤0.05) of the pre-kill trajectory.
If it fails, document and continue with periodic ckpt as the safety net.

## Files

- `train/train_1b.py` — full pipeline driver (this file is the binary)
- `train/eval_slice.py` — eval helper (importable from train_1b)
- `train/gen.py` — generation helper for EMA sanity
- `optim/schedule.py` — extended WSD with explicit linear anneal mode
- `ckpts/`, `eval.log`, `train.log` produced at run time
- `VERIFY_1B.md`, `RESULTS_1B.md`, `PUBLISHED.md` at end

## Notify cadence

- `plan_ready` — at PLAN_1B.md commit
- `code_ready` — after 10-step smoke clean
- `train_started` — when warmup completes (step 122) — i.e. stable starts
- `progress` — every 1000 steps with `step=N loss=L mfu=X tok/s=Y`
- `train_done` — at step 6100 with `final_loss=L final_eval=E`
- `published` — when HF Hub URL is in PUBLISHED.md
- `error` — on NaN, OOM, divergence (>1 % rolling-mean increase), or wall
  cap hit

## Done conditions (VERIFY contract)

1. 0 NaN across 6100 steps
2. Train loss monotone-ish: no rolling-mean(100) increase > 1 % over any
   500-step window after step 200
3. `|eval - train| < 0.5` by step 5000
4. EMA gen sanity: "Once upon a time", "The", "" produce recognizable
   English
5. Router CV after warmup < 1.0
6. HF push: `<HF_USER>/ml-intern-moe100m-ufweb-en-1B-<stamp>` exists with
   `model.safetensors`, `config.json`, `model.py`, full bundle
7. `RESULTS_1B.md` written
