#!/usr/bin/env bash
# Resume safety check pipeline.
# Assumes:
#   - main run is currently running (writing to train.log + train.stdout)
#   - ckpts/step_1000.pt exists
#   - step 1020 has been logged in train.log
# Procedure:
#   1. SIGTERM all train_1b.py processes; wait for handler to save + exit.
#   2. Preserve train.log → train_pre_resume.log; preserve train.stdout → train_pre_resume.stdout.
#   3. Launch a fresh resume from ckpts/step_1000.pt to total_steps=6100.
#   4. Wait until step 1020 has been logged in the new train.log.
#   5. Run bench/resume_check.py over 1000..1020 between the two logs.
# The new run continues to step 6100 once the comparison is done.
set -uo pipefail
cd "$(dirname "$0")/.."

# -- step 1: SIGTERM
echo "[$(date +%T)] sending SIGTERM to train_1b.py procs..."
pkill -SIGTERM -f train_1b.py || true

# Wait for processes to drain. Trainer should save then exit.
n_alive=4
for i in $(seq 1 60); do
  n_alive=$(pgrep -c -f train_1b.py || true)
  if [ "$n_alive" = "0" ]; then break; fi
  sleep 2
done
echo "[$(date +%T)] processes alive after wait: $n_alive"
if [ "$n_alive" != "0" ]; then
  echo "[$(date +%T)] hard kill remaining..."
  pkill -SIGKILL -f train_1b.py || true
  sleep 3
fi

# -- step 2: preserve logs
mv train.log train_pre_resume.log
mv train.stdout train_pre_resume.stdout
# eval.log is small — keep cumulative
cp eval.log eval_pre_resume.log 2>/dev/null || true

echo "[$(date +%T)] preserved logs. now launching resume from ckpts/step_1000.pt"
ls -la ckpts/

# -- step 3: launch resume in background
nohup bash run_resume_1b.sh ckpts/step_1000.pt > train.stdout 2>&1 &
RESUME_PID=$!
echo "[$(date +%T)] resume launched, PID=$RESUME_PID"
echo "$RESUME_PID" > .resume_pid.txt

# -- step 4: wait for step 1020 in new train.log
echo "[$(date +%T)] waiting for step 1020 in fresh train.log..."
for i in $(seq 1 300); do
  if [ -f train.log ] && grep -q '"step": 1020' train.log; then
    break
  fi
  sleep 5
done

# -- step 5: compare
echo "[$(date +%T)] comparing losses 1000..1020"
python3.10 bench/resume_check.py train_pre_resume.log train.log 1000 1020 | tee RESUME_CHECK.md
echo "[$(date +%T)] done."
