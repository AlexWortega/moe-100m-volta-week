"""1-GPU smoke: build the model, count params, forward + backward on random
input. Verify no NaN."""
import os
import sys
import math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from model import MoEModel, ModelConfig, small_config


def main():
    cfg = small_config()
    print("Config:", cfg.as_dict())
    device = "cuda"
    model = MoEModel(cfg).to(device).to(torch.float16)
    n_total = model.num_parameters(only_active=False)
    n_active = model.num_parameters(only_active=True)
    print(f"params total  : {n_total/1e6:.2f} M")
    print(f"params active : {n_active/1e6:.2f} M  (target ~100 M ± 10 %)")
    assert 0.90 * 100e6 <= n_active <= 1.10 * 100e6, f"active params off target: {n_active}"

    B, S = 2, 512
    ids = torch.randint(0, cfg.vocab_size, (B, S), device=device)
    labels = torch.randint(0, cfg.vocab_size, (B, S), device=device)
    logits, loss, aux = model(ids, labels=labels)
    print(f"logits {tuple(logits.shape)}  loss {loss.item():.4f}")
    print(f"router_cv {aux['router_cv'].item():.3f}  entropy {aux['router_entropy_bits'].item():.3f} bits")
    print(f"z_loss {aux['z_loss'].item():.4f}  aux_loss {aux['aux_loss'].item():.4f}")
    assert torch.isfinite(loss), f"loss not finite: {loss}"

    # Backward
    total = loss + cfg.router_z_coef * aux["z_loss"] + cfg.router_aux_coef * aux["aux_loss"]
    total.backward()
    n_grad = 0
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), "non-finite grad"
            n_grad += 1
    print(f"backward OK; {n_grad} params have grads")

    # Router bias update
    model.step_router_biases(aux["counts_per_layer"])
    print("router-bias update OK")
    print("SMOKE PASS")


if __name__ == "__main__":
    main()
