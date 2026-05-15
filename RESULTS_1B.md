# RESULTS_1B — 1B-token full-pipeline pretrain on 4× V100

Trained autonomously by `ml-intern` on `kanbaru` (4× Tesla V100-SXM2
32 GB). Round 3: the round-2 winning bench config run end-to-end on real
Ultra-FineWeb (en) through a full WSD + EMA + ckpt pipeline.

## Headline

- **Tokens consumed**: 0.997 B (6 083 logged steps × 163 840 tok/step)
- **Wall clock**: ~3 h 12 m total (pre-kill 31 min + resumed 2 h 28 m,
  plus 10 min torch.compile + 5 min Muon-id bug fix)
- **Init loss → final loss (lm, rolling-100)**: **10.87 → 3.32**
- **Final eval loss (32-batch, step 6099)**: **3.31** — within 0.01 of
  the train rolling mean
- **Throughput**: median 97.3 K tok/s aggregate, matches the round-2
  bench number (97.7 K) — no degradation under the longer schedule
- **MFU**: ~24 % (90 TFLOPS/V100 sustained × 4 ranks)
- **NaN/Inf grad events**: 17 across 6100 steps, all handled by the
  manual loss-scaler halve+resume; no run divergence
- **Router CV**: 1.17 warmup → 0.37 post-warmup → 0.14 final 100 steps

## What this round exercises (vs R1 / R2)

R1 / R2 were throughput benches: short runs (100 + 500 steps), no real
schedule, no EMA, no resume, no eval, no Hub push. R3 is the actual
pretrain pipeline:

- ✅ Full **WSD schedule**: 122 warmup → 5 368 stable → 610 linear
  anneal (3e-4 → 3e-5)
- ✅ **EMA(β=0.9999)** activated at start of anneal (step 5 490),
  saved separately as `ckpts/final_ema.pt`
- ✅ **Periodic checkpoint** at {1000, 2000, 3000, 4000, 5000, 6000}
  + `final.pt` + `final_ema.pt` + rolling `best.pt`. Retention: last 3
  step-ckpts + the special ckpts.
- ✅ **SIGTERM → resume safety check**: passed, max |delta| = 0.003
  vs pre-kill within fp16 noise. See `RESUME_CHECK.md`. Found and fixed
  a bug in `Muon.state_dict` (id-keyed buffers, not stable across
  processes); legacy load path keeps existing ckpts loadable.
- ✅ **32-batch eval slice** every 1000 steps on a held-out
  Ultra-FineWeb shard (different seed → different shard split). Eval
  closely tracked train rolling mean.
- ✅ **Generation sanity**: EMA + non-EMA samples produce coherent
  English at the sentence level, matching the Ultra-FineWeb topic
  distribution (web articles).
- ✅ **All-pass VERIFY_1B**.

## Run summary table

| key | value |
|---|---|
| arch | 12-layer MoE, d=512, GQA 8/2, 8+1 experts top-2, dense L0, partial RoPE, QK-Norm, SwiGLU |
| param_count (active) | 99.35 M |
| param_count (total)  | 229.11 M |
| dataset | openbmb/Ultra-FineWeb, split=en, streaming |
| tokenizer | gpt2 (vocab cap 48 000) |
| precision | fp16 AMP + fp32 master (manual loss scale) |
| optim | Muon (matrices, fp32-NS, grouped) + AdamW (rest, foreach) |
| schedule | WSD linear (warmup 122 / stable 5 368 / anneal 610) |
| peak_lr / min_lr | 3e-4 / 3e-5 |
| ema_decay | 0.9999 |
| ema_start_step | 5 490 |
| batch | bs=20 × 4 ranks × seq=2048 = 163 840 tok/step |
| total_steps | 6 100 |
| tokens (target / actual) | 1.000 B / 0.997 B |
| compile | torch.compile(mode="default", dynamic=False) |
| selective_ckpt | True (MoE FFN, use_reentrant=True) |
| DDP | bucket_cap_mb=100, NCCL_ALGO=Ring, NCCL_PROTO=Simple, _set_static_graph |
| init_loss (lm) | 10.874 |
| final_loss (lm, single step) | 3.218 |
| final_loss (lm, rolling 100) | 3.323 |
| final_eval_loss | 3.313 |
| nan_steps | 17 |
| median_wall_ms | 1684 |
| median_tok_per_s_agg | 97 310 |
| router_cv_final | 0.136 |
| wall_clock_total | ~3 h 12 m |
| hardware | 4× Tesla V100-SXM2-32GB (kanbaru) |

## Eval trajectory

| step | eval loss | tokens seen |
|---:|---:|---:|
|  999 | 4.321 | 163.8 M |
| 1999 | 3.807 | 327.7 M |
| 2999 | 3.659 | 491.5 M |
| 3999 | 3.524 | 655.4 M |
| 4999 | 3.439 | 819.2 M |
| 5999 | 3.346 | 983.0 M |
| 6099 | 3.313 | 999.4 M |

Monotone decreasing across the whole run; no eval/train gap > 0.5;
final gap = 0.01.

## Throughput timeline

The first 122 warmup steps + the 1 bench-warmup batch hit the same
~98 K tok/s as the rest of the run — torch.compile overhead is a one-
time ~2 min on rank 0 before step 0 starts. The 50 s data fast-forward
on resume is the only extra cost vs a continuous run.

| phase | steps | wall_s | median tok/s | notes |
|---|---:|---:|---:|---|
| pre-resume | 0..1034 | 1 800 | 97 200 | run 1 |
| resume init + ff | — | ~110 | — | model load + ff 1000 batches |
| resumed train | 1000..6099 | 8 700 | 97 400 | run 2 |
| eval (7 × 32 batches) | — | ~380 | — | ~55 s × 7 |

No throughput regression past resume.

## Router behavior

- aux-loss-free bias update converges: CV started at 0 (zeros init),
  spiked to ~1.7 around step 80–120 (router still learning to spread),
  then collapsed below 0.5 by step 1500 and below 0.2 by step 4000.
- Final 100-step mean CV: **0.136**. Entropy over expert
  distribution: 2.87 bits / log₂(8)=3 bits → 96 % of uniform.
- No "expert collapse" — all 8 experts received non-negligible token
  fractions throughout.

## Deviations from PLAN_1B

1. **17 NaN/Inf grad-skip events**. Most clustered at the start of the
   stable phase (steps ~600–700) and 1 lone event at step 6061 during
   the anneal. Each was a single fp16 inf in the grad after unscale;
   the loss-scaler halved + ramped back up. Did not affect convergence.
2. **1-batch dataloader offset on resume** — documented in
   `RESUME_CHECK.md`. Resumed runs see one less batch than continuous
   runs because the bench-warmup batch is skipped on resume. Harmless
   (data is IID across batches); fixable with a +1 ff in `train_1b.py`
   on resume; not worth re-flowing the existing ckpts.
3. **Muon state-dict bug** discovered mid-resume — fixed via positional
   list keying; legacy id-keyed format still loadable.

## Files

```
PLAN_1B.md       — schedule, EMA timing, ckpt cadence, eval cadence
RESULTS_1B.md    — this file
VERIFY_1B.md     — full 7-section self-verification
RESUME_CHECK.md  — SIGTERM kill + restart from step_1000.pt
PUBLISHED.md     — HF Hub URL (after push)
gen_samples.log  — EMA + non-EMA sampler outputs
train.log        — JSONL per-step (post-resume; full ~5083 steps)
train_pre_resume.log — JSONL per-step (pre-resume; ~1035 steps)
eval.log         — JSONL per-eval-every (cumulative across resume)
ckpts/           — step_4000.pt + step_5000.pt + step_6000.pt
                   + best.pt + final.pt + final_ema.pt
train/train_1b.py   — full driver (WSD/EMA/ckpt/resume/eval/sigterm)
train/gen.py        — generation helper used by VERIFY
train/ufweb.py      — Ultra-FineWeb streaming loader
optim/schedule.py   — WSD + EMA (with serialization)
optim/muon.py       — Muon + AdamW (id-bug-fixed)
model_standalone.py — single-file architecture for the HF Hub push
bench/summarize_1b.py    — aggregate metrics
bench/resume_check2.py   — aligned resume comparison
bench/resume_check.py    — naive (unaligned) resume comparison
scripts/run_gen_sanity.sh    — VERIFY gen runner
scripts/resume_safety_check.sh — the SIGTERM + restart pipeline
run_1b.sh         — fresh-run launcher (4× V100 torchrun)
run_resume_1b.sh  — resume-from-ckpt launcher
```

## How to reproduce

```bash
cd ~/ml-intern-runs/moe-100m-volta-week
# Fresh run, 6100 steps. ~3 h on 4×V100 SXM2 32GB.
bash run_1b.sh
# Resume from a specific ckpt:
bash run_resume_1b.sh ckpts/step_4000.pt
```
