"""Verify the router behaves: balance, bias update, z-loss, finite outputs."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from model.router import SigmoidRouter


def main():
    torch.manual_seed(0)
    N, d, E, K = 2048, 512, 8, 2
    r = SigmoidRouter(d_model=d, n_experts=E, top_k=K,
                      z_coef=1e-3, aux_coef=1e-4, bias_update_rate=1e-3).cuda()
    x = torch.randn(N, d, device="cuda", dtype=torch.float16)
    idx, w, aux = r(x)
    assert idx.shape == (N, K)
    assert w.shape == (N, K)
    assert torch.allclose(w.sum(-1), torch.ones(N, device="cuda"), atol=1e-3), "weights not normalized"
    assert torch.isfinite(aux["z_loss"])
    assert torch.isfinite(aux["aux_loss"])

    counts = aux["counts"]
    cv = aux["router_cv"].item()
    print(f"init: z_loss={aux['z_loss'].item():.3f}  aux={aux['aux_loss'].item():.3f}  "
          f"cv={cv:.3f}  entropy={aux['router_entropy_bits'].item():.3f}")
    print(f"counts={counts.cpu().tolist()}")
    print(f"bias before: {r.bias.cpu().tolist()}")

    # Force an imbalanced routing: bias up expert 0
    r.bias.data[0] = 5.0
    idx, w, _ = r(x)
    counts2 = aux["counts"]  # still old; let's get fresh
    _, _, aux2 = r(x)
    print(f"after bias[0]=5: counts={aux2['counts'].cpu().tolist()}")
    assert aux2["counts"][0] > aux2["counts"].mean(), "bias didn't bias toward expert 0"

    # Test the online bias update: imbalanced counts → bias should self-correct
    r.bias.data.zero_()
    bias_evolution = [r.bias.clone()]
    counts_imbalanced = torch.tensor([1000, 100, 100, 100, 100, 100, 100, 100], device="cuda")
    for _ in range(50):
        r.step_bias_update(counts_imbalanced)
        bias_evolution.append(r.bias.clone())
    end = r.bias.cpu().tolist()
    print(f"after 50 update steps with [1000, 100×7] counts: bias={[f'{b:.3f}' for b in end]}")
    # Expert 0 should be DECREMENTED (over-loaded), others INCREMENTED.
    assert end[0] < end[1], "bias didn't punish over-loaded expert"
    print("ROUTER OK")


if __name__ == "__main__":
    main()
