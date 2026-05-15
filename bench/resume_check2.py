"""Resume-check with the 1-batch offset correction.

Pre-resume run consumed:
  - 1 batch in bench warmup (only on fresh start)
  - 1 batch per training step
Total batches by step N = N + 1.

Resumed run consumed:
  - 0 batches in bench warmup
  - start_step batches in fast-forward (= ckpt step)
  - 1 batch per training step thereafter
Total batches by step N = N (when N >= start_step).

So pre-resume step N corresponds to resumed step N+1 (same input batch).

This script compares pre-resume[N] with resumed[N+1].
"""
from __future__ import annotations
import json, sys
from pathlib import Path


def loss_at(log_path, lo, hi):
    out = {}
    for line in Path(log_path).read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if lo <= r["step"] <= hi:
            out[r["step"]] = r["lm_loss"]
    return out


def main():
    if len(sys.argv) < 5:
        print("usage: resume_check2.py <pre-resume.log> <resumed.log> <lo_step> <hi_step>")
        sys.exit(2)
    pre = loss_at(sys.argv[1], int(sys.argv[3]), int(sys.argv[4]))
    post = loss_at(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) + 1)
    rows = []
    max_abs = 0.0
    for k in sorted(pre.keys()):
        # pre[k] corresponds to post[k+1] (1-batch offset due to bench warmup)
        if (k + 1) not in post:
            continue
        d = post[k+1] - pre[k]
        rows.append((k, pre[k], post[k+1], d))
        max_abs = max(max_abs, abs(d))
    print(f"pre.step | pre.lm  | post.step | post.lm | delta  (1-batch aligned)")
    for k, a, b, d in rows:
        print(f"  {k:5d}  | {a:7.4f} |   {k+1:5d}   | {b:7.4f} | {d:+.4f}")
    print(f"max |delta| = {max_abs:.4f}")
    if max_abs < 0.05:
        print("VERDICT: pass (within fp16 noise)")
    elif max_abs < 0.3:
        print("VERDICT: pass-marginal (within stochasticity bounds)")
    else:
        print("VERDICT: FAIL — too much drift")


if __name__ == "__main__":
    main()
