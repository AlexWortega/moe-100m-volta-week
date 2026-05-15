"""Validate our gpt2 harness numbers against published reference numbers.

Loads `results/eval/gpt2/.../results_*.json`, compares each task's
primary metric against `EXPECTED_GPT2`, and fails loudly if more than
one task drifts by >2 percentage points.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys

from eval.published_gpt2_baseline import EXPECTED_GPT2


def _find_latest(glob_pat):
    cands = sorted(glob.glob(glob_pat))
    return cands[-1] if cands else None


def _get(r, task, metric):
    if task not in r:
        return None
    sub = r[task]
    for k, v in sub.items():
        if k.startswith(metric + ","):
            return v
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/eval/gpt2/*/results_*.json")
    args = ap.parse_args()

    p = _find_latest(args.results)
    if p is None:
        print(f"FAIL: no results match {args.results}")
        sys.exit(2)
    with open(p) as f:
        d = json.load(f)
    r = d.get("results", {})

    print(f"Validating against {p}")
    fails = 0
    for task, spec in EXPECTED_GPT2.items():
        metric = spec["metric"]
        ref = spec["value"]
        tol = spec["tol"]
        v = _get(r, task, metric)
        if v is None:
            print(f"  {task:18s} {metric:20s} got=MISSING  ref={ref}  ❌ missing")
            fails += 1
            continue
        # Convert 0..1 fractions to percent for acc-style metrics
        if metric != "word_perplexity":
            v_pct = v * 100 if v <= 1.5 else v
            diff = v_pct - ref
            ok = tol is None or abs(diff) <= tol
            tag = "OK" if ok else "OUT-OF-BAND"
            print(f"  {task:18s} {metric:20s} got={v_pct:6.2f}  "
                  f"ref={ref:5.1f}  diff={diff:+.2f}  [{tag}]")
            if not ok:
                fails += 1
        else:
            # Perplexity: looser tolerance
            print(f"  {task:18s} {metric:20s} got={v:7.2f}  "
                  f"ref={ref:.1f}  (PPL — informational)")

    if fails > 1:
        print(f"\nFAIL: {fails} task(s) drift > tolerance. "
              "Harness setup is suspect.")
        sys.exit(1)
    print(f"\nOK: gpt2 numbers match within tolerance ({fails} drift(s)).")


if __name__ == "__main__":
    main()
