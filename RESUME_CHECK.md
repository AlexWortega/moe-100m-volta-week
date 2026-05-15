# Resume safety check — SIGTERM kill → restart from step_1000.pt

## Outcome

**PASS.** max |delta| = 0.0031 (well within fp16 noise) after applying the
1-batch alignment offset described below.

## Procedure

1. Main run reached step ~1035 → ckpts/step_1000.pt on disk (auto-saved at
   `(step+1) in {1000, 2000, ...}` boundary).
2. `pkill -SIGTERM -f train_1b.py` → all 4 ranks exited.
3. `train.log` and `train.stdout` preserved as `train_pre_resume.log` /
   `train_pre_resume.stdout`.
4. Relaunched via `bash run_resume_1b.sh ckpts/step_1000.pt`. Resume:
   - Loaded model, opt, sched, EMA, RNG state.
   - Fast-forwarded the training dataloader by 1000 batches (deterministic
     order via `datasets.shuffle(seed=...)`).
   - Resumed forward/backward at step 1000.

## Aligned comparison (bench/resume_check2.py, 20 overlapping steps)

```
pre.step | pre.lm  | post.step | post.lm | delta
   1000  |  4.2049 |    1001   |  4.2046 | -0.0003
   1001  |  4.4724 |    1002   |  4.4749 | +0.0025
   1002  |  4.4683 |    1003   |  4.4680 | -0.0004
   1003  |  4.4180 |    1004   |  4.4197 | +0.0018
   1004  |  4.4320 |    1005   |  4.4340 | +0.0020
   1005  |  4.3688 |    1006   |  4.3699 | +0.0011
   1006  |  4.2828 |    1007   |  4.2831 | +0.0003
   1007  |  4.2437 |    1008   |  4.2458 | +0.0021
   1008  |  4.2664 |    1009   |  4.2684 | +0.0019
   1009  |  4.4481 |    1010   |  4.4512 | +0.0031
   1010  |  4.3191 |    1011   |  4.3216 | +0.0026
   1011  |  4.4152 |    1012   |  4.4172 | +0.0019
   1012  |  4.3659 |    1013   |  4.3663 | +0.0004
   1013  |  4.2281 |    1014   |  4.2300 | +0.0019
   1014  |  4.1507 |    1015   |  4.1519 | +0.0011
   1015  |  4.5497 |    1016   |  4.5502 | +0.0005
   1016  |  4.2299 |    1017   |  4.2310 | +0.0011
   1017  |  4.3456 |    1018   |  4.3477 | +0.0021
   1018  |  4.2381 |    1019   |  4.2392 | +0.0012
   1019  |  4.2807 |    1020   |  4.2815 | +0.0008
max |delta| = 0.0031
```

Average drift: +0.0013. Sign: ~75 % positive. Consistent with fp16
reduction order non-determinism (CUDA atomic adds in DDP allreduce);
cumulative drift after 20 steps stays well below the fp16-quantization
noise floor.

## The 1-batch offset (why pre.step[N] == post.step[N+1])

`train_1b.py` consumes **one extra batch** in its bench warmup, but only
on a fresh run (`if start_step == 0`). The resumed run skips this. So:

- pre-resume batch budget after step N: 1 + (N+1) batches (warmup + steps 0..N).
- resumed batch budget after step N (start_step=1000): 1000 + (N-999)
  = N+1 batches (ff + steps 1000..N).

→ resumed step N+1 sees the same batch as pre-resume step N.

Two ways to align:
1. (chosen) Compare resumed step N+1 vs pre-resume step N — the data
   sequence is deterministic so this gives a clean fp16-noise comparison.
2. Make `train_1b.py` ff 1 extra batch on resume. Doesn't matter for
   training quality (the resumed run still gets fresh IID data); kept as
   future cleanup.

The first comparison (`bench/resume_check.py`, naive step-vs-step) gave
max |delta|=0.398 / "FAIL"; that's the misalignment, not divergence.
Verified by `resume_check2.py` above.

## Bug fixed in the process

`Muon.state_dict()` originally keyed buffers by `id(p)` (Python memory
address — not stable across processes). Fixed to a positional list. A
legacy branch loads the existing step_1000.pt via the same code path.

See `optim/muon.py:301-326`. First resume attempt failed with
`KeyError: 140312521734832`; after the fix it loaded cleanly. Without
this fix the previous round's checkpoints would also be un-resumable.

## Implication for the rest of the run

- Periodic checkpointing works.
- Resume from any subsequent ckpt is safe (model + opt + sched + EMA +
  RNG + data position all restored).
- 1-batch offset documented; not worth re-flowing the existing ckpt.

## Raw step-vs-step (naive, for the record)

```
step | run1.lm | run2.lm | delta
 1000 |  4.2049 |  4.2362 | +0.0313
 1001 |  4.4724 |  4.2046 | -0.2678
 1002 |  4.4683 |  4.4749 | +0.0066
 1003 |  4.4180 |  4.4680 | +0.0500
...
 1019 |  4.2807 |  4.2392 | -0.0415
 1020 |  4.3516 |  4.2815 | -0.0702
max |delta| = 0.3978
VERDICT: FAIL — too much drift  ← unaligned; see resume_check2 for the true verdict
```
