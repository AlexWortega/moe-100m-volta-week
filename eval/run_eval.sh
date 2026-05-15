#!/usr/bin/env bash
# Parallel zero-shot eval driver — runs our 1B-MoE + three reference models
# on the same task set, one model per V100.
#
# Usage:
#   bash eval/run_eval.sh           # full run (~15-20 min on 4×V100 fp16)
#   LIMIT=200 bash eval/run_eval.sh # quick check on 200 samples per task
set -uo pipefail

cd "$(dirname "$0")/.."

TASKS=${TASKS:-"boolq,hellaswag,piqa,winogrande,arc_easy,lambada_openai,wikitext"}
BS_OUR=${BS_OUR:-8}
BS_REF=${BS_REF:-16}
LIMIT_ARG=""
if [[ -n "${LIMIT:-}" ]]; then LIMIT_ARG="--limit $LIMIT"; fi

export PYTHONPATH="${PYTHONPATH:-}:$HOME/flash-attn-volta:$(pwd)"
export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false

mkdir -p results/eval

# --- our 1B MoE on GPU 0 -----------------------------------------------------
(
  CUDA_VISIBLE_DEVICES=0 \
  python3.10 eval/run_our.py \
    --ckpt ckpts/final_ema.pt \
    --device cuda:0 \
    --dtype float16 \
    --batch_size "$BS_OUR" \
    --tasks "$TASKS" \
    --output_path results/eval/ours.json \
    ${LIMIT:+--limit "$LIMIT"} \
    > results/eval/ours.log 2>&1
  echo "[ours] exit=$?"
) &
PID_OURS=$!

# --- reference: gpt2 (124M) on GPU 1 -----------------------------------------
(
  CUDA_VISIBLE_DEVICES=1 \
  python3.10 -m eval.lm_eval_cli \
    --model hf \
    --model_args "pretrained=gpt2,dtype=float16" \
    --tasks "$TASKS" \
    --batch_size "$BS_REF" \
    --device cuda:0 \
    --output_path results/eval/gpt2 \
    $LIMIT_ARG \
    > results/eval/gpt2.log 2>&1
  echo "[gpt2] exit=$?"
) &
PID_GPT2=$!

# --- reference: pythia-160m on GPU 2 -----------------------------------------
(
  CUDA_VISIBLE_DEVICES=2 \
  python3.10 -m eval.lm_eval_cli \
    --model hf \
    --model_args "pretrained=EleutherAI/pythia-160m,dtype=float16" \
    --tasks "$TASKS" \
    --batch_size "$BS_REF" \
    --device cuda:0 \
    --output_path results/eval/pythia-160m \
    $LIMIT_ARG \
    > results/eval/pythia-160m.log 2>&1
  echo "[pythia-160m] exit=$?"
) &
PID_PYTHIA=$!

# --- reference: Qwen2.5-0.5B on GPU 3 ----------------------------------------
(
  CUDA_VISIBLE_DEVICES=3 \
  python3.10 -m eval.lm_eval_cli \
    --model hf \
    --model_args "pretrained=Qwen/Qwen2.5-0.5B,dtype=float16,trust_remote_code=True" \
    --tasks "$TASKS" \
    --batch_size "$BS_REF" \
    --device cuda:0 \
    --output_path results/eval/qwen2.5-0.5b \
    $LIMIT_ARG \
    > results/eval/qwen2.5-0.5b.log 2>&1
  echo "[qwen2.5-0.5b] exit=$?"
) &
PID_QWEN=$!

echo "Launched: ours=$PID_OURS gpt2=$PID_GPT2 pythia=$PID_PYTHIA qwen=$PID_QWEN"

wait $PID_OURS  && echo "[ours] done"
wait $PID_GPT2  && echo "[gpt2] done"
wait $PID_PYTHIA && echo "[pythia-160m] done"
wait $PID_QWEN  && echo "[qwen2.5-0.5b] done"

echo "All eval runs finished."
