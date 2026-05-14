"""Run the 4-GPU DDP bench matrix.

For each (attn_backend, ns_mode, selective_ckpt) variant:
  - launch 4-rank torchrun
  - run 500 measured steps after 20 warmup
  - save JSONL of per-step metrics
  - print a one-line summary

Run from project root:
  bash bench/run_all.sh
"""
import argparse
import json
import os
import statistics as stats
import subprocess
import sys
import time


VARIANTS = [
    # (label, attn_backend, ns_mode, selective_ckpt, batch_size)
    ("baseline-sdpa-bmm-fp32ns-no-ckpt",  "sdpa", "fp32", False, 8),    # bs=8 only (bs=16 OOMs w/o ckpt)
    ("plan-spec-sdpa-bmm-fp32ns-ckpt",    "sdpa", "fp32", True,  16),
    ("opt1-fav-bmm-fp32ns-ckpt",          "fav",  "fp32", True,  16),
    ("opt2-sdpa-bmm-fp16ns-ckpt",         "sdpa", "fp16", True,  16),
    ("opt3-fav-bmm-fp16ns-ckpt",          "fav",  "fp16", True,  16),
    ("opt4-sdpa-bmm-fp32ns-ckpt-bs8",     "sdpa", "fp32", True,  8),     # bs=8 + ckpt, matches no-ckpt comparison
]


def run_one(label, attn, ns, ckpt, bs, steps, seq_len, world):
    out_jsonl = f"results/{label}.jsonl"
    os.makedirs("results", exist_ok=True)
    cmd = [
        "python3.10", "-m", "torch.distributed.run",
        f"--nproc_per_node={world}", "--standalone",
        "train/loop.py",
        f"--steps={steps}",
        f"--batch_size={bs}",
        f"--seq_len={seq_len}",
        "--warmup=20",
        f"--attn_backend={attn}",
        f"--ns_mode={ns}",
        f"--out_jsonl={out_jsonl}",
    ]
    if ckpt:
        cmd.append("--selective_ckpt")
    print(f"\n=== {label}: {' '.join(cmd)} ===")
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        print("FAIL:", res.stderr[-2000:])
        return None
    # summarize jsonl
    rows = [json.loads(l) for l in open(out_jsonl)]
    rows = rows[20:]  # drop warmup
    tok = [r["tok_per_s"] for r in rows if r.get("loss") and r["loss"] == r["loss"]]
    mem = [r["peak_mem_mb"] for r in rows]
    cvs = [r["router_cv"] for r in rows]
    ents = [r["router_entropy_bits"] for r in rows]
    losses = [r["loss"] for r in rows]
    summary = {
        "label": label,
        "wall_s": dt,
        "n_steps": len(rows),
        "tok_per_s_med": stats.median(tok),
        "tok_per_s_p90": sorted(tok)[int(0.9*len(tok))] if tok else None,
        "peak_mem_mb_max": max(mem),
        "router_cv_mean": stats.mean(cvs),
        "router_entropy_mean": stats.mean(ents),
        "loss_first10_mean": stats.mean(losses[:10]),
        "loss_last10_mean": stats.mean(losses[-10:]),
        "nan_count": sum(1 for r in rows if r["loss"] != r["loss"]),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=120)  # 120 with 20 warmup = 100 measured
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--variants", default="all")
    ap.add_argument("--out", default="results/SUMMARY.json")
    args = ap.parse_args()

    selected = VARIANTS
    if args.variants != "all":
        names = set(args.variants.split(","))
        selected = [v for v in VARIANTS if v[0] in names]

    summaries = []
    for v in selected:
        s = run_one(v[0], v[1], v[2], v[3], v[4],
                    steps=args.steps, seq_len=args.seq_len, world=args.world)
        if s:
            summaries.append(s)

    # Merge with any existing summary (so partial runs accumulate cleanly)
    existing = []
    if os.path.exists(args.out):
        try:
            existing = json.load(open(args.out))
        except Exception:
            existing = []
    by_label = {s["label"]: s for s in existing}
    for s in summaries:
        by_label[s["label"]] = s
    out = list(by_label.values())
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
