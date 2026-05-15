"""Compute aggregates over the 1B-token run for VERIFY_1B / RESULTS_1B."""
from __future__ import annotations
import json, statistics, sys
from pathlib import Path


def main():
    base = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    pre = base / "train_pre_resume.log"
    cur = base / "train.log"
    paths = [p for p in (pre, cur) if p.exists()]
    rows = []
    for p in paths:
        for line in p.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    # de-dupe by step (resume overlap)
    by_step = {}
    for r in rows:
        by_step[r["step"]] = r
    rows = [by_step[k] for k in sorted(by_step.keys())]
    print(f"merged rows: {len(rows)}")
    if not rows:
        return

    nan_count = sum(1 for r in rows if r["lm_loss"] != r["lm_loss"])
    print(f"NaN lm_loss count: {nan_count}")

    # Initial vs final losses
    init = rows[0]
    final = rows[-1]
    print(f"init step={init['step']} lm={init['lm_loss']:.4f}")
    print(f"final step={final['step']} lm={final['lm_loss']:.4f}")

    # Rolling mean of last 100 steps
    last100 = [r["lm_loss"] for r in rows[-100:]]
    print(f"rolling100 lm: mean={statistics.mean(last100):.4f} median={statistics.median(last100):.4f}")

    # Rolling mean of last 200 steps
    last200 = [r["lm_loss"] for r in rows[-200:]]
    print(f"rolling200 lm: mean={statistics.mean(last200):.4f} median={statistics.median(last200):.4f}")

    # Throughput stats (post-warmup, skip first 200 steps to be safe)
    walls = [r["wall_ms"] for r in rows[200:] if r["wall_ms"] > 0]
    if walls:
        med_wall = statistics.median(walls)
        tokens_per_step = rows[0]["tokens"]
        print(f"median wall_ms: {med_wall:.0f}")
        print(f"median tok/s (agg): {tokens_per_step / med_wall * 1000:.0f}")

    # Total tokens consumed
    tot_tokens = sum(r["tokens"] for r in rows)
    print(f"total tokens (steps × tokens/step): {tot_tokens:,} = {tot_tokens/1e9:.3f} B")

    # Router stats
    cvs = [r["router_cv"] for r in rows if r.get("router_cv", 0) > 0]
    if cvs:
        # cv after warmup (step >= 200)
        cv_post_warm = [r["router_cv"] for r in rows if r["step"] >= 200 and r.get("router_cv", 0) > 0]
        print(f"router CV: warmup_mean={statistics.mean(cvs[:100]):.3f}  post_warm_mean={statistics.mean(cv_post_warm):.3f}  final_mean(last100)={statistics.mean([r['router_cv'] for r in rows[-100:]]):.3f}")

    # 500-step rolling-mean divergence check: any 500-step window after step 200
    # where the rolling mean increased more than 1 %?
    lms = [r["lm_loss"] for r in rows]
    n = len(lms)
    if n > 500 + 200:
        max_pct_up = 0.0
        worst_at = -1
        # cumulative sum for fast windowed mean
        cums = [0.0]
        for v in lms: cums.append(cums[-1] + v)
        for s in range(200, n - 500):
            a = (cums[s+100] - cums[s]) / 100
            b = (cums[s+500] - cums[s+400]) / 100  # rolling mean 400 steps later
            if a > 0:
                pct = (b - a) / a
                if pct > max_pct_up:
                    max_pct_up = pct; worst_at = s
        print(f"worst 100-vs-400-step-later rolling-mean rise: {max_pct_up*100:.2f}% (at step {worst_at})")


if __name__ == "__main__":
    main()
