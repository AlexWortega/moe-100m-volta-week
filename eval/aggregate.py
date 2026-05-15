"""Aggregate the per-model lm-eval JSONs into one EVAL.md comparison table."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from eval.random_baseline import RANDOM_BASELINES


# Per-task: pick the metric the field calls "the" accuracy number.
# For most LM benchmarks, `acc_norm` is the published number (length-normalized
# log-likelihood). For lambada_openai it's `acc`. For wikitext it's
# `word_perplexity`.
PRIMARY_METRIC = {
    # Picked to match the metric the published per-task gpt2 references
    # quote (Pythia paper convention: `acc` for HellaSwag and ARC-Easy).
    "boolq":          ("acc", "%"),
    "hellaswag":      ("acc", "%"),
    "piqa":           ("acc_norm", "%"),
    "winogrande":     ("acc", "%"),
    "arc_easy":       ("acc", "%"),
    "lambada_openai": ("acc", "%"),
    "wikitext":       ("word_perplexity", "ppl"),
}

# Display order for the table.
TASK_ORDER = ["boolq", "hellaswag", "piqa", "winogrande", "arc_easy",
              "lambada_openai", "wikitext"]


# (column_label, file_glob, kind). kind="our" → my json schema; "harness" → harness output dir.
MODELS = [
    ("our 1B-MoE",  "results/eval/ours.json",                       "our"),
    ("gpt2-124M",   "results/eval/gpt2/*/results_*.json",            "harness"),
    ("pythia-160m", "results/eval/pythia-160m/*/results_*.json",     "harness"),
    ("qwen2.5-0.5B","results/eval/qwen2.5-0.5b/*/results_*.json",    "harness"),
]


def _load_our(path):
    with open(path) as f:
        d = json.load(f)
    return d.get("results", {})


def _load_harness(glob_pat):
    candidates = sorted(glob.glob(glob_pat))
    if not candidates:
        return None
    with open(candidates[-1]) as f:
        d = json.load(f)
    return d.get("results", {})


def _get_metric(results, task, metric):
    """Return the metric value for `task` in lm-eval results dict, or None."""
    if task not in results:
        return None
    r = results[task]
    # lm-eval keys metrics as `<name>,<filter>` (e.g. `acc,none`,
    # `acc_norm,none`). For wikitext PPL it's `word_perplexity,none`.
    key = f"{metric},none"
    if key in r:
        return r[key]
    for k, v in r.items():
        if k.startswith(metric + ","):
            return v
    return None


def fmt(val, kind):
    if val is None:
        return "—"
    if kind == "%":
        return f"{val*100:.1f}" if val <= 1.5 else f"{val:.1f}"
    if kind == "ppl":
        return f"{val:.1f}"
    return f"{val}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="EVAL.md")
    args = ap.parse_args()

    # Load each model's results
    rows = {}  # model_label -> {task: value}
    for label, pat, kind in MODELS:
        if kind == "our":
            r = _load_our(pat) if os.path.exists(pat) else None
        else:
            r = _load_harness(pat)
        rows[label] = {}
        if r is None:
            for task in TASK_ORDER:
                rows[label][task] = None
            continue
        for task in TASK_ORDER:
            metric, _ = PRIMARY_METRIC[task]
            rows[label][task] = _get_metric(r, task, metric)

    # Build markdown
    headers = ["task", "metric", "random"] + [m[0] for m in MODELS]
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for task in TASK_ORDER:
        metric, kind = PRIMARY_METRIC[task]
        rb = RANDOM_BASELINES.get(task, {})
        if metric == "word_perplexity":
            random_val = None
        else:
            random_val = rb.get("acc")
        cells = [task, metric, fmt(random_val/100 if random_val is not None else None, kind)]
        for label, _, _ in MODELS:
            v = rows[label][task]
            cells.append(fmt(v, kind))
        lines.append("| " + " | ".join(cells) + " |")
    print("\n".join(lines))

    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
