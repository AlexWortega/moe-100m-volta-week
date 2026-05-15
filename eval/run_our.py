"""Run lm-evaluation-harness against our HF-wrapped MoE model.

Loads the model in-process (no save/load round-trip) and hands it to
`lm_eval.simple_evaluate` via `HFLM(pretrained=<model_instance>, ...)`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.expanduser("~/flash-attn-volta"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpts/final_ema.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--tasks", default=
                    "boolq,hellaswag,piqa,winogrande,arc_easy,"
                    "lambada_openai,wikitext")
    ap.add_argument("--output_path", default="results/eval/ours.json")
    ap.add_argument("--limit", type=float, default=None,
                    help="for debugging: cap samples per task")
    args = ap.parse_args()

    from eval import _hf_patch  # apply HfFileSystem gzip-text-mode patch
    _ = _hf_patch  # silence linter

    from transformers import AutoTokenizer
    from lm_eval.models.huggingface import HFLM
    from lm_eval import simple_evaluate

    from eval.hf_wrapper import load_from_ckpt, register

    register()

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]
    model = load_from_ckpt(args.ckpt, dtype=dtype, device=args.device)
    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)

    print(f"[run_our] loaded model on {args.device}: "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M  "
          f"native_vocab={model.native_cfg.vocab_size}  "
          f"hf_vocab={model.config.vocab_size}")

    lm = HFLM(
        pretrained=model,
        tokenizer=tok,
        backend="causal",
        batch_size=args.batch_size,
        max_length=2048,
    )

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    print(f"[run_our] tasks={tasks} batch_size={args.batch_size}")
    t0 = time.time()
    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=0,
        limit=args.limit,
        bootstrap_iters=0,  # speed
    )
    dt = time.time() - t0
    print(f"[run_our] done in {dt/60:.2f} min")

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    # Strip non-serializable bits
    out = {
        "results": results.get("results", {}),
        "configs": {k: {kk: vv for kk, vv in v.items()
                        if isinstance(vv, (int, float, str, list, dict, type(None)))}
                    for k, v in results.get("configs", {}).items()},
        "versions": results.get("versions", {}),
        "n-samples": results.get("n-samples", {}),
        "duration_sec": dt,
        "ckpt": args.ckpt,
        "device": args.device,
        "dtype": args.dtype,
    }
    with open(args.output_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"[run_our] wrote {args.output_path}")

    # Brief summary to stdout
    for task, r in out["results"].items():
        keys = [k for k in r if k.endswith("acc,none") or k.endswith("acc_norm,none")
                or k.endswith("word_perplexity,none") or k.endswith("perplexity,none")]
        for k in keys:
            print(f"  {task}.{k}: {r[k]}")


if __name__ == "__main__":
    main()
