#!/usr/bin/env bash
# Reproducer: run the smoke + bench on a 4× V100 box with python3.10 +
# torch 2.3 + triton 2.3 + flash_attn_volta on PYTHONPATH.
#
# Assumes ~/flash-attn-volta is present (sibling clone) and that
# python3.10 has torch 2.3.0 + triton 2.3.0 already installed.
set -euo pipefail

cd "$(dirname "$0")"

export PYTHONPATH="${PYTHONPATH:-}:$HOME/flash-attn-volta:$(pwd)"

echo "== 1. param-count + 1-GPU smoke =="
CUDA_VISIBLE_DEVICES=0 python3.10 tests/test_smoke.py

echo "== 2. router-balance test =="
CUDA_VISIBLE_DEVICES=0 python3.10 tests/test_router.py

echo "== 3. Muon NS stability =="
CUDA_VISIBLE_DEVICES=0 python3.10 tests/test_muon.py

echo "== 4. FAV vs SDPA at our attention shape =="
CUDA_VISIBLE_DEVICES=0 python3.10 tests/test_fav.py

echo "== 5. permute_bmm correctness =="
CUDA_VISIBLE_DEVICES=0 python3.10 tests/test_permute_bmm.py

echo "== 6. 4-GPU DDP bench matrix (~25 min) =="
python3.10 bench/throughput.py --steps 100

echo
echo "All bench results in results/. Summary in results/SUMMARY.json."
echo "Open OPTIMIZATIONS.md for the headline + per-opt numbers."
