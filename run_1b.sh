#!/usr/bin/env bash
# 1B-token full pretrain — 4× V100. Round-2 winner config; WSD; EMA; ckpt.
#
# Usage:
#   bash run_1b.sh                         # fresh run, 6100 steps
#   bash run_1b.sh --resume ckpts/step_1000.pt
#   STEPS=10 SMOKE=1 bash run_1b.sh        # 10-step smoke
#
# Env knobs:
#   STEPS         override --total_steps (default 6100)
#   WARMUP        override --warmup_steps
#   CKPT_STEPS    override --ckpt_steps   (e.g. "5,10")
#   EVAL_EVERY    override --eval_every   (default 1000)
#   WALL_CAP_S    override --wall_cap_s   (default 14400 = 4h)
#   RESUME        override --resume
set -uo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH="${PYTHONPATH:-}:$HOME/flash-attn-volta:$(pwd)"
export NCCL_ALGO=Ring
export NCCL_PROTO=Simple
export NCCL_NSOCKS_PERTHREAD=4
export OMP_NUM_THREADS=8
# Silence the tokenizer's "Token indices sequence length" warning at import.
export TRANSFORMERS_VERBOSITY=error
unset TORCH_LOGS

STEPS=${STEPS:-6100}
WARMUP=${WARMUP:-122}
DECAY=${DECAY:-610}
EMA_START=${EMA_START:-5490}
EVAL_EVERY=${EVAL_EVERY:-1000}
EVAL_BATCHES=${EVAL_BATCHES:-32}
CKPT_STEPS=${CKPT_STEPS:-1000,2000,3000,4000,5000,6000}
WALL_CAP_S=${WALL_CAP_S:-14400}
RESUME=${RESUME:-}
TRAIN_LOG=${TRAIN_LOG:-train.log}
EVAL_LOG=${EVAL_LOG:-eval.log}
SEED=${SEED:-0}

extra_args=()
if [ -n "$RESUME" ]; then extra_args+=(--resume "$RESUME"); fi

mkdir -p ckpts

exec python3.10 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  train/train_1b.py \
  --batch_size 20 --seq_len 2048 \
  --total_steps "$STEPS" --warmup_steps "$WARMUP" --decay_steps "$DECAY" \
  --peak_lr 3e-4 --min_lr 3e-5 \
  --ema_start "$EMA_START" --ema_decay 0.9999 \
  --num_workers 4 --bucket_cap_mb 100 --seed "$SEED" \
  --ckpt_dir ckpts --train_log "$TRAIN_LOG" --eval_log "$EVAL_LOG" \
  --eval_every "$EVAL_EVERY" --eval_batches "$EVAL_BATCHES" \
  --ckpt_steps "$CKPT_STEPS" --wall_cap_s "$WALL_CAP_S" \
  "${extra_args[@]}"
