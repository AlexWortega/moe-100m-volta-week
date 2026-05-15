"""Bit-exact smoke test: HF wrapper output must equal bare MoEModel output."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.expanduser("~/flash-attn-volta"))

from model import MoEModel, ModelConfig

from eval.hf_wrapper import load_from_ckpt


def main():
    ckpt_path = "ckpts/final_ema.pt"
    device = "cuda:0"
    dtype = torch.float16

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    native_cfg = ModelConfig(**{k: v for k, v in sd["cfg"].items()
                                if hasattr(ModelConfig, k)})
    bare = MoEModel(native_cfg)
    bare.load_state_dict(sd["model"], strict=True)
    bare = bare.to(device=device, dtype=dtype).eval()

    wrapped = load_from_ckpt(ckpt_path, dtype=dtype, device=device)

    # Verify state-dict bit-match between wrapper.moe and bare model
    for k in bare.state_dict().keys():
        a = bare.state_dict()[k]
        b = wrapped.moe.state_dict()[k]
        if not torch.equal(a, b):
            print(f"FAIL sd mismatch at {k}")
            return
    print("OK state_dict bit-match between bare and wrapper.moe")

    torch.manual_seed(0)
    ids = torch.randint(0, native_cfg.vocab_size, (2, 64), device=device)

    with torch.no_grad():
        logits_bare, _, _ = bare(ids, return_aux=True)        # (B,S,48000)
        out = wrapped(input_ids=ids)
        logits_w = out.logits[..., :native_cfg.vocab_size]    # strip padding

    diff = (logits_bare - logits_w).abs()
    print(f"shapes bare={tuple(logits_bare.shape)} wrap={tuple(out.logits.shape)} "
          f"strip={tuple(logits_w.shape)}")
    print(f"max abs diff (in-vocab): {diff.max().item():.3e}")
    print(f"mean abs diff (in-vocab): {diff.mean().item():.3e}")
    eq = torch.equal(logits_bare, logits_w)
    print(f"bit-equal: {eq}")

    # The padded region should be exactly _PAD_LOGIT_VALUE
    pad = out.logits[..., native_cfg.vocab_size:]
    print(f"padded region: shape={tuple(pad.shape)}, "
          f"min={pad.min().item()}, max={pad.max().item()}")
    assert pad.min().item() == pad.max().item() == -1e4 or \
        (pad.min().item() <= -9.99e3 and pad.max().item() <= -9.99e3), \
        "pad region not at -1e4"
    print("OK pad region pinned at -1e4")

    print("SMOKE OK" if eq else "SMOKE PARTIAL (numerically close, not bit-equal)")
    return 0 if eq else 1


if __name__ == "__main__":
    sys.exit(main())
