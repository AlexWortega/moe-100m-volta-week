#!/usr/bin/env bash
# Resume helper — pass the ckpt path. Continues to total_steps=6100.
# Variant of run_1b.sh that takes --resume on the command line.
set -uo pipefail
cd "$(dirname "$0")"

ckpt="${1:?usage: run_resume_1b.sh <ckpt-path>}"
shift

export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH="${PYTHONPATH:-}:$HOME/flash-attn-volta:$(pwd)"
export NCCL_ALGO=Ring
export NCCL_PROTO=Simple
export NCCL_NSOCKS_PERTHREAD=4
export OMP_NUM_THREADS=8
export TRANSFORMERS_VERBOSITY=error
unset TORCH_LOGS

mkdir -p ckpts

exec python3.10 -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
  train/train_1b.py \
  --batch_size 20 --seq_len 2048 \
  --total_steps 6100 --warmup_steps 122 --decay_steps 610 \
  --peak_lr 3e-4 --min_lr 3e-5 \
  --ema_start 5490 --ema_decay 0.9999 \
  --num_workers 4 --bucket_cap_mb 100 --seed 0 \
  --ckpt_dir ckpts --train_log train.log --eval_log eval.log \
  --eval_every 1000 --eval_batches 32 \
  --ckpt_steps 1000,2000,3000,4000,5000,6000 --wall_cap_s 14400 \
  --resume "$ckpt" \
  "$@"
