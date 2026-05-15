"""Generation helper for the trained MoE.

Usage:
  python -m train.gen --ckpt ckpts/final_ema.pt --prompt "Once upon a time," --max_new 100
  python -m train.gen --ckpt ckpts/final_ema.pt --prompt "" --max_new 100  # empty / EOS prompt

Used in VERIFY_1B for the EMA sanity check.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import MoEModel, small_config


def load_model(ckpt_path: str, device: str = "cuda"):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = sd.get("cfg")
    cfg = small_config()
    if cfg_d is not None:
        for k, v in cfg_d.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    model = MoEModel(cfg).to(device)
    # Strip any compile prefix from keys
    msd = sd["model"]
    msd = {k.replace("_orig_mod.", ""): v for k, v in msd.items()}
    msd = {k.replace("module.", ""): v for k, v in msd.items()}
    missing, unexpected = model.load_state_dict(msd, strict=False)
    if missing or unexpected:
        print(f"[load] missing={len(missing)} unexpected={len(unexpected)}", file=sys.stderr)
        if missing:
            print(f"[load] first missing: {missing[:3]}", file=sys.stderr)
        if unexpected:
            print(f"[load] first unexpected: {unexpected[:3]}", file=sys.stderr)
    model.eval()
    return model, cfg


@torch.no_grad()
def generate(model: MoEModel, input_ids: torch.Tensor, max_new: int = 100,
             temperature: float = 0.8, top_k: int = 40):
    cfg = model.cfg
    device = input_ids.device
    out = input_ids.clone()
    cap = cfg.vocab_size
    for _ in range(max_new):
        # Truncate to max_seq_len from the right; we just feed the whole window
        ctx = out[:, -cfg.max_seq_len:]
        with torch.cuda.amp.autocast(dtype=torch.float16):
            logits, _, _ = model(ctx, labels=None, return_aux=True)
        logits = logits[:, -1, :].float() / max(1e-6, temperature)
        # top-k
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, k=top_k, dim=-1)
            kth = v[..., -1, None]
            logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        # safety: keep within vocab (capped at cap-1)
        nxt = nxt.clamp(max=cap - 1)
        out = torch.cat([out, nxt], dim=-1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompt", default="Once upon a time,")
    p.add_argument("--max_new", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    model, cfg = load_model(args.ckpt)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    tok.model_max_length = 10**9
    if tok.eos_token_id is None:
        tok.eos_token_id = tok.vocab_size - 1
    eos = min(tok.eos_token_id, cfg.vocab_size - 1)

    if args.prompt == "":
        ids = torch.tensor([[eos]], device="cuda", dtype=torch.long)
    else:
        ids = tok.encode(args.prompt, add_special_tokens=False)
        ids = [min(i, cfg.vocab_size - 1) for i in ids]
        ids = torch.tensor([ids], device="cuda", dtype=torch.long)
    out = generate(model, ids, max_new=args.max_new,
                   temperature=args.temperature, top_k=args.top_k)
    txt = tok.decode(out[0].tolist())
    print(f"PROMPT: {args.prompt!r}")
    print(f"OUTPUT: {txt}")


if __name__ == "__main__":
    main()
