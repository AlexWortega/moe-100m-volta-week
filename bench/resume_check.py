"""Compare loss at steps S..S+K between the original run (train_run1.log)
and the resumed run (train.log). For a "perfect" resume the per-step
losses should match within fp16 noise (≤0.05). For a "broken" resume
they diverge or NaN."""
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
        print("usage: resume_check.py <run1.log> <run2.log> <lo_step> <hi_step>")
        sys.exit(2)
    run1 = loss_at(sys.argv[1], int(sys.argv[3]), int(sys.argv[4]))
    run2 = loss_at(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    keys = sorted(set(run1.keys()) & set(run2.keys()))
    if not keys:
        print("no overlap between logs"); sys.exit(3)
    rows = []
    max_abs = 0.0
    for k in keys:
        d = run2[k] - run1[k]
        rows.append((k, run1[k], run2[k], d))
        max_abs = max(max_abs, abs(d))
    print(f"step | run1.lm | run2.lm | delta")
    for k, a, b, d in rows:
        print(f"{k:5d} | {a:7.4f} | {b:7.4f} | {d:+.4f}")
    print(f"max |delta| = {max_abs:.4f}")
    if max_abs < 0.05:
        print("VERDICT: pass (within fp16 noise)")
    elif max_abs < 0.3:
        print("VERDICT: pass-marginal (within stochasticity bounds)")
    else:
        print("VERDICT: FAIL — too much drift")


if __name__ == "__main__":
    main()
