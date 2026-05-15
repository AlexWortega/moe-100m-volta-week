#!/usr/bin/env bash
# Generate samples from the final EMA ckpt for VERIFY.
set -uo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH:-}:$HOME/flash-attn-volta:$(pwd)"

ckpt="${1:-ckpts/final_ema.pt}"
out="${2:-gen_samples.log}"
ckpt_nonema="${3:-ckpts/final.pt}"

> "$out"
echo "===== EMA: $ckpt =====" >> "$out"
for prompt in "Once upon a time," "The" ""; do
  echo "----- prompt: '$prompt' -----" >> "$out"
  python3.10 -m train.gen --ckpt "$ckpt" --prompt "$prompt" --max_new 100 \
    --temperature 0.8 --top_k 40 --seed 42 >> "$out" 2>&1
  echo >> "$out"
done

echo "===== NON-EMA: $ckpt_nonema =====" >> "$out"
for prompt in "Once upon a time," "The"; do
  echo "----- prompt: '$prompt' -----" >> "$out"
  python3.10 -m train.gen --ckpt "$ckpt_nonema" --prompt "$prompt" --max_new 100 \
    --temperature 0.8 --top_k 40 --seed 42 >> "$out" 2>&1
  echo >> "$out"
done

echo "wrote $out"
