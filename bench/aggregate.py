"""Aggregate all results/*.jsonl files into the SUMMARY.json (rerunnable)."""
import glob
import json
import os
import statistics as stats
import sys


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    rows = rows[20:]  # drop warmup
    if not rows:
        return None
    tok = [r["tok_per_s"] for r in rows]
    mem = [r["peak_mem_mb"] for r in rows]
    cvs = [r["router_cv"] for r in rows]
    ents = [r["router_entropy_bits"] for r in rows]
    losses = [r["loss"] for r in rows]
    label = os.path.basename(path).replace(".jsonl", "")
    return {
        "label": label,
        "n_steps": len(rows),
        "tok_per_s_med": stats.median(tok),
        "tok_per_s_p90": sorted(tok)[int(0.9 * len(tok))],
        "tok_per_s_mean": stats.mean(tok),
        "peak_mem_mb_max": max(mem),
        "router_cv_mean": stats.mean(cvs),
        "router_entropy_mean": stats.mean(ents),
        "loss_first10_mean": stats.mean(losses[:10]),
        "loss_last10_mean": stats.mean(losses[-10:]),
        "nan_count": sum(1 for l in losses if l != l),
    }


def main():
    paths = sorted(glob.glob("results/*.jsonl"))
    summaries = []
    for p in paths:
        s = summarize(p)
        if s:
            summaries.append(s)
    with open("results/SUMMARY.json", "w") as f:
        json.dump(summaries, f, indent=2)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
