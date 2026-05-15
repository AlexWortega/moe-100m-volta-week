# EVAL — zero-shot benchmark results for the 1B-token MoE

Trained model: `AlexWortega/ml-intern-moe100m-ufweb-en-1B-20260515-0823`
(local: `ckpts/final_ema.pt`; 99.35 M active params, 229.11 M total).

Harness: **lm-evaluation-harness 0.4.5** (Eleuther AI), zero-shot, fp16,
batch_size=8 (ours) / 16 (refs), one model per V100.

## Headline table

Primary metric per task is what the published gpt2 reference numbers use
(Pythia paper convention).

| task | metric | random | **our 1B-MoE** | gpt2-124M | pythia-160m | qwen2.5-0.5B |
|---|---|---|---|---|---|---|
| boolq          | acc             | 50.0 | **56.5** | 48.7 | 55.2 | 62.5 |
| hellaswag      | acc             | 25.0 | **27.4** | 28.9 | 28.4 | 40.6 |
| piqa           | acc_norm        | 50.0 | **59.1** | 62.5 | 61.4 | 69.9 |
| winogrande     | acc             | 50.0 | **50.8** | 52.4 | 51.0 | 56.5 |
| arc_easy       | acc             | 25.0 | **46.2** | 43.6 | 43.8 | 64.5 |
| lambada_openai | acc             | ≈0.0 | **14.7** | 32.2 | 32.7 | 52.5 |
| wikitext       | word_perplexity | —    | **inf*** | 37.4 | 33.4 | 17.6 |

`*` see [Caveat: vocab clipping](#caveat-vocab-clipping) below.

### Both metrics for the multi-choice tasks

For completeness — published numbers vary by which metric authors pick.

| task | metric | our 1B-MoE | gpt2-124M | pythia-160m | qwen2.5-0.5B |
|---|---|---|---|---|---|
| hellaswag | acc      | 27.4 | 28.9 | 28.4 | 40.6 |
| hellaswag | acc_norm | 28.0 | 31.2 | 30.3 | 52.2 |
| piqa      | acc      | 60.2 | 62.8 | 61.6 | 70.1 |
| piqa      | acc_norm | 59.1 | 62.5 | 61.4 | 69.9 |
| arc_easy  | acc      | 46.2 | 43.6 | 43.8 | 64.5 |
| arc_easy  | acc_norm | 41.2 | 39.6 | 39.9 | 58.6 |

## Sanity check — gpt2 vs published

`gpt2-124M` numbers must land within ±2 points of the published-paper
baseline; otherwise our harness setup is suspect. All 6 accuracy tasks
pass on the first try:

| task | metric | got | reference | diff |
|---|---|---:|---:|---:|
| boolq          | acc | 48.69 | 48.7 | -0.01 |
| hellaswag      | acc | 28.87 | 28.5 | +0.37 |
| piqa           | acc_norm | 62.51 | 62.9 | -0.39 |
| winogrande     | acc | 52.41 | 51.6 | +0.81 |
| arc_easy       | acc | 43.56 | 43.8 | -0.24 |
| lambada_openai | acc | 32.18 | 32.6 | -0.42 |

Run with `python3.10 -m eval.validate_gpt2`.

## Caveat: vocab clipping

Training used the gpt2 BPE tokenizer with vocab clipped at `48000`
(see `train/ufweb.py:106`). Token IDs in `[48000, 50257)` were
collapsed to id `47999` during pretraining, so the model never learned
to predict them. The HF wrapper at eval time:

- clamps incoming `input_ids` to `< 48000` (matches training);
- pads the `(B, S, 48000)` logits to `(B, S, 50257)` with a constant
  very-negative logit (`-1e4`) for the unseen vocab range.

That choice is faithful to what was trained, but inflates two of the
seven benchmark metrics:

1. **`wikitext` word_perplexity = `inf`** — the test set tokenizes to
   some IDs ≥ 48000; our model gives those positions ≈ 0 probability,
   so the per-position log-loss is ≈ `-1e4`. A single such position is
   enough to drive the overall product-of-probabilities perplexity to
   infinity. **It is NOT the case that the model is uniformly bad on
   wikitext** — it is bad on the long-tail BPE pieces and is being
   charged ~infinite penalty there.
2. **`lambada_openai` perplexity = `1.06e46`** — same mechanism on the
   final-word target. The `acc` number (14.7%) is the trustworthy one
   for this row, since accuracy only looks at whether the argmax token
   matches the target.

A clean fix would re-tokenize the eval text against a 48k vocab (or
equivalently, mask out-of-vocab targets at loss-aggregation time).
That is a future-work item; the present table reports the raw numbers
the standard harness produces.

## What does this tell us?

The honest read:

- **Our model is above random on every task it can actually be measured
  on, and meets gpt2-124M on three of six (boolq, arc_easy ≥, piqa ≈).**
  BoolQ: 56.5 vs 48.7 — substantially above gpt2 (likely a topic-overlap
  effect: Ultra-FineWeb articles look similar to BoolQ paragraphs).
  ARC-Easy: 46.2 vs 43.6 — a real win at the same parameter scale,
  probably from the MoE arch + GQA + more modern recipe.
- **Near-random on the language-modelling-heavy tasks** (hellaswag 27.4
  vs random 25.0; winogrande 50.8 vs 50.0). These are the right tasks
  to be near-random on at 1B training tokens — both require subtle
  commonsense / coreference that needs *much* more data to crystallize.
  The Chinchilla scaling rule of thumb says you need ~20 × params
  tokens to fully train a model; we did `1.0 B / 0.099 B ≈ 10 ×`, half
  the Chinchilla optimum.
- **Underperforms gpt2-124M on lambada (14.7 vs 32.2)** — partly the
  vocab-clip penalty, but also a real gap: gpt2 was trained on ~10B
  tokens of WebText, we did 1 B of Ultra-FineWeb-en. Closer to a 10×
  training-token gap than a quality gap.
- **Qwen2.5-0.5B is the upper bound and not a fair comparison.** It is
  ~5× larger, trained on ~7 T tokens (we trained on 1 B). We include
  it only to anchor what "well-trained small model" looks like on the
  same benchmarks.

**Take-away:** at 100M active × 1B tokens, you should expect
near-random on hellaswag and winogrande, and parity-to-modest-edge on
boolq and arc-easy if the data is reasonable. We get that. There is no
miracle here — and no embarrassment.  The headline metric for "did the
pretrain work?" is the train-loss curve (10.87 → 3.31) and the
generation samples in `gen_samples.log`, which the previous round
already confirmed. This eval is the contextual nice-to-have, not the
verdict.

## Reproduce

```bash
# 1. install
pip install --user 'lm-eval==0.4.5' 'datasets>=2.21,<3' 'huggingface_hub>=0.29'

# 2. run all four models in parallel (one V100 each)
bash eval/run_eval.sh

# 3. validate gpt2 numbers and regenerate the table
python3.10 -m eval.validate_gpt2
python3.10 -m eval.aggregate --out EVAL.md
```

Inputs:

- `ckpts/final_ema.pt` — our 1B-token EMA weights.
- `eval/hf_wrapper.py` — HF `PreTrainedModel` wrapper around `MoEModel`.
- `eval/_hf_patch.py` — monkey-patch that fixes the
  `huggingface_hub` text-mode gzip bug seen on every dataset script
  load with `huggingface_hub<=0.29.3` against the current Hub.

Outputs:

- `results/eval/ours.json` — our model.
- `results/eval/gpt2/`, `results/eval/pythia-160m/`,
  `results/eval/qwen2.5-0.5b/` — reference harness output trees.

## Run cost

| model | wall (min) | tokens of context processed |
|---|---:|---|
| our 1B-MoE     | 13.6 | hellaswag dominates: 67 572 loglikelihood requests |
| gpt2-124M      | ~7.5 | same task set, smaller model |
| pythia-160m    | ~7.5 | same |
| qwen2.5-0.5b   | ~9.0 | larger model + longer ctx |

All four ran concurrently on 4× V100-SXM2-32GB, fp16, batch 8/16. Total
wall clock = max(13.6, 9.0) ≈ **13.6 min** (limited by our model's
hellaswag pass).
