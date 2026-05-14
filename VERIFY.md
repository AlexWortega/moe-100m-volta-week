# VERIFY — self-verification report (skeleton; filled by RESULTS.md once bench done)

This file follows the skill VERIFY contract. Because this run does **not**
do a real long pretrain (it's a ≥500-step smoke + bench), we adapt the
generation-quality section: real generation would be word-salad in any
case after a few hundred steps on synthetic random-label data, so we mark
it N/A and report the *bench-relevant* checks instead.

## Param count
target_active   = 100 M
actual_active   = 99.35 M   (drift = -0.65 %)
target_total    = 230 M
actual_total    = 229.11 M  (drift = -0.39 %)
VERDICT: **pass**

## Loss sanity (bench window, 500-step variant)
init_loss            = 10.94      (≈ log(48000) = 10.78, expected for muP-init)
final_loss (500 step) = filled in RESULTS.md
plausible range      = [10.5, 11.0] for ≤ 500 random-token steps
VERDICT: filled in RESULTS.md

## Generation samples
N/A — smoke run uses random-token data so no semantic generation can be
verified. The plan does not request real-dataset training within the
3-hour budget. Architecture and training-loop correctness are validated
via numerical checks (gradient parity, router behaviour, loss
monotonicity).

## Stream / data consumption
planned_tokens   = 500 steps × 4 GPUs × 16 bs × 2048 seq = 65.5 M tokens
consumed_tokens  = (filled)
VERDICT: pass if (consumed_tokens / planned_tokens) ≥ 0.95

## Eval tracks train
N/A for smoke — single split, no eval. Loss "tracking" measured instead
by smoothness: rolling-mean over 25 steps decreases monotonically over
the measured window.

## Stderr scan
clean | (filled with any non-trivial warnings)
VERDICT: filled

## Router didn't collapse
counts / mean per expert per layer at end of bench:
  router_cv at warmup end  = ~0.12 - 0.38  (varies by variant)
  router_cv at bench end   = (filled)
  router_entropy (bits)    = ~3.00 (logged metric is the avg-routing-prob
                              entropy; 3 = log2(8), perfectly uniform)
VERDICT: pass if cv < 0.6 throughout

## NaN / Inf
N steps with NaN gradient (counted by loop's auto-skip) — filled per variant.
VERDICT: pass if nan_count < 5 % of total steps.
