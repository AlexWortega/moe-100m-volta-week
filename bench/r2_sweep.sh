#!/usr/bin/env bash
# Round-2 optimization sweep. Each variant runs 60 steps (10 warmup) of the
# 4-GPU DDP MoE on Ultra-FineWeb. Output JSONLs under results/r2/.
set -euo pipefail
cd "$(dirname "$0")/.."

RESULTS=results/r2
mkdir -p "$RESULTS"

COMMON="--steps=60 --batch_size=16 --seq_len=2048 --warmup=10 \
  --attn_backend=sdpa --ns_mode=fp32 --selective_ckpt --data_kind=ufweb \
  --num_workers=4"

run() {
  local label="$1"; shift
  local env_prefix="$1"; shift
  local extra="$1"; shift
  echo "=== $label ==="
  env $env_prefix python3.10 -m torch.distributed.run --nproc_per_node=4 --standalone \
      train/loop.py $COMMON $extra --out_jsonl="$RESULTS/$label.jsonl" 2>&1 | tail -8
}

# Variant key: bucket_cap_mb=BCK foreach=FORE compile=COMP nccl=NCCL
run baseline               ""                                                              ""
run bucket100              ""                                                              "--bucket_cap_mb=100"
run bucket100-foreach      ""                                                              "--bucket_cap_mb=100 --foreach_opt"
run bucket100-foreach-nccl "NCCL_NSOCKS_PERTHREAD=4 NCCL_SOCKET_NTHREADS=4 NCCL_ALGO=Ring NCCL_PROTO=Simple" \
                                                                                          "--bucket_cap_mb=100 --foreach_opt"

# Aggregate
python3.10 bench/r2_aggregate.py
