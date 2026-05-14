"""Summarize the 500-step verify run into VERIFY-friendly numbers."""
import json
import statistics as stats
import sys


def main():
    path = "results/verify-500-plan-spec.jsonl"
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    print(f"# Total measured steps: {n}")

    # Drop first 20 as warmup
    warm = rows[:20]
    bench = rows[20:]
    tok = [r["tok_per_s"] for r in bench]
    loss = [r["loss"] for r in bench]
    cv = [r["router_cv"] for r in bench]
    z = [r["z_loss"] for r in bench]
    aux = [r["aux_loss"] for r in bench]
    mem = [r["peak_mem_mb"] for r in bench]

    print(f"# Throughput (post-warmup) tok/s/aggregate")
    print(f"  median  : {stats.median(tok):.0f}")
    print(f"  p10/p90 : {sorted(tok)[int(0.1*len(tok))]:.0f} / {sorted(tok)[int(0.9*len(tok))]:.0f}")
    print(f"  mean    : {stats.mean(tok):.0f}")
    print(f"# Peak memory (MB): max {max(mem):.0f}")
    print(f"# Loss")
    print(f"  step 0   loss = {rows[0]['loss']:.4f}")
    for s in (50, 100, 250, 499):
        if s < len(rows):
            print(f"  step {s} loss = {rows[s]['loss']:.4f}")
        else:
            print(f"  step {s} loss = (not reached; only {len(rows)} steps)")
    print(f"  step {len(rows)-1} (final) loss = {rows[-1]['loss']:.4f}")
    print(f"  first-10 mean = {stats.mean([r['loss'] for r in rows[:10]]):.4f}")
    print(f"  last-10  mean = {stats.mean([r['loss'] for r in rows[-10:]]):.4f}")
    print(f"# Router CV")
    print(f"  median post-warmup = {stats.median(cv):.3f}")
    print(f"  end-of-run         = {rows[-1]['router_cv']:.3f}")
    print(f"# z_loss   end = {rows[-1]['z_loss']:.4f}  (weighted contribution {1e-3 * rows[-1]['z_loss']:.4f})")
    print(f"# aux_loss end = {rows[-1]['aux_loss']:.4f} (weighted contribution {1e-4 * rows[-1]['aux_loss']:.4f})")
    print(f"# NaN count    = {sum(1 for r in rows if r['loss'] != r['loss'])}")
    print(f"# Total tokens consumed = {sum(r['tokens'] for r in rows):,}")


if __name__ == "__main__":
    main()
