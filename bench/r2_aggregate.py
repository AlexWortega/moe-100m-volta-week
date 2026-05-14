"""Round-2 bench aggregator. Reads results/r2/*.jsonl and prints a one-line
summary per variant, writes results/r2/SUMMARY.json.
"""
import json
import os
import statistics as st
import sys

V100_FP16_PEAK_TFLOPS = 125.0
V100_FP16_SUSTAINED_TFLOPS = 90.0    # observed Cutlass mem-eff ceiling
PER_TOKEN_FLOPS = 0.9e9               # fwd+bwd, from R1 OPTIMIZATIONS.md


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    if len(rows) < 12:
        return None
    warm = rows[10:]
    tok = [r["tok_per_s"] for r in warm if r["loss"] == r["loss"]]
    if not tok:
        return None
    med = st.median(tok); mean = st.mean(tok)
    p90 = sorted(tok)[int(0.9 * (len(tok)-1))]
    mem = max(r["peak_mem_mb"] for r in warm)
    cvs = [r["router_cv"] for r in warm]
    loss = [r["loss"] for r in rows]
    n_nan = sum(1 for r in rows if r["loss"] != r["loss"])
    achieved_tflops_per_gpu = med * PER_TOKEN_FLOPS / 4 / 1e12
    mfu = achieved_tflops_per_gpu / V100_FP16_SUSTAINED_TFLOPS
    return {
        "label": os.path.splitext(os.path.basename(path))[0],
        "tok_per_s_med": med,
        "tok_per_s_mean": mean,
        "tok_per_s_p90": p90,
        "peak_mem_mb": mem,
        "loss_first10_mean": st.mean(loss[:10]),
        "loss_last10_mean": st.mean(loss[-10:]),
        "router_cv_last10_mean": st.mean(cvs[-10:]),
        "n_steady_steps": len(warm),
        "n_nan": n_nan,
        "tflops_per_gpu": achieved_tflops_per_gpu,
        "mfu_v100_sustained": mfu,
    }


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results/r2"
    paths = sorted([os.path.join(d, f) for f in os.listdir(d) if f.endswith(".jsonl")])
    summaries = []
    for p in paths:
        s = summarize(p)
        if s is None:
            continue
        summaries.append(s)
    with open(os.path.join(d, "SUMMARY.json"), "w") as fh:
        json.dump(summaries, fh, indent=2)

    print(f"{'label':<35} {'tok/s med':>10} {'mean':>8} {'p90':>8} "
          f"{'mem MB':>8} {'MFU%':>6} {'loss-Δ':>8} {'cv':>6} {'NaN':>4}")
    print("-" * 105)
    for s in summaries:
        loss_d = s["loss_first10_mean"] - s["loss_last10_mean"]
        print(f"{s['label']:<35} {s['tok_per_s_med']/1000:>9.1f}K "
              f"{s['tok_per_s_mean']/1000:>7.1f}K {s['tok_per_s_p90']/1000:>7.1f}K "
              f"{s['peak_mem_mb']:>8.0f} {100*s['mfu_v100_sustained']:>5.1f}% "
              f"{loss_d:>8.2f} {s['router_cv_last10_mean']:>6.2f} {s['n_nan']:>4}")


if __name__ == "__main__":
    main()
