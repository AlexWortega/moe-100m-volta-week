#!/usr/bin/env bash
set -u
export NVM_DIR=$HOME/.nvm
. $NVM_DIR/nvm.sh
nvm use 22 >/dev/null
export CUDA_VISIBLE_DEVICES=0,1,2,3
mkdir -p $HOME/ml-intern-runs/moe-100m-volta-week
cd "$HOME/ml-intern-runs/moe-100m-volta-week"
exec claude -p --permission-mode bypassPermissions \
  --output-format stream-json --include-partial-messages --verbose \
  --add-dir "$HOME/.claude/skills/ml-intern" \
  --add-dir "$HOME/flash-attn-volta" \
  --add-dir "$HOME/ml-intern-runs/torch-compile-volta-cp-16k" \
  < prompt.txt
