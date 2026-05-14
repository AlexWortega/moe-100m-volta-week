import torch
import torch.nn as nn
import torch.nn.functional as F


class SigmoidRouter(nn.Module):
    """Sigmoid-gated MoE router with aux-loss-free online bias update,
    plus a z-loss and a tiny load-balance aux for safety.

    On forward, returns:
      topk_idx      (N, K)   long
      topk_weight   (N, K)   fp32, normalized across K  (multiplies expert output)
      aux           dict     loss components + diagnostics
    The caller is responsible for *applying* z_loss / aux to the training loss
    and for invoking `step_bias_update(topk_idx)` after the optimizer step.
    """

    def __init__(self, d_model: int, n_experts: int, top_k: int,
                 z_coef: float = 1e-3, aux_coef: float = 1e-4,
                 bias_update_rate: float = 1e-3):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.z_coef = z_coef
        self.aux_coef = aux_coef
        self.bias_update_rate = bias_update_rate

        self.w = nn.Parameter(torch.zeros(n_experts, d_model))
        nn.init.normal_(self.w, std=0.02)
        # bias is not trained by gradient — updated online for load balancing
        self.register_buffer("bias", torch.zeros(n_experts))

    def forward(self, x_flat: torch.Tensor):
        # x_flat: (N, d_model) fp16 or fp32
        # Router runs in fp32 for numerical stability of the sigmoid + z-loss.
        x32 = x_flat.float()
        # logits: (N, n_experts)
        logits = F.linear(x32, self.w.float())

        # sigmoid routing-weight uses logits WITHOUT the bias.
        scores = torch.sigmoid(logits)

        # selection uses logits + bias (aux-loss-free bias).
        sel_logits = logits + self.bias.float().unsqueeze(0)
        topk_sel, topk_idx = torch.topk(sel_logits, k=self.top_k, dim=-1)

        # gather the corresponding sigmoid weights, then re-normalize across K
        topk_weight = scores.gather(-1, topk_idx)
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-9)

        # ---- losses (returned, applied by caller with their coefficients) ----
        # z-loss: pin unnormalized logits to small magnitude
        lse = torch.logsumexp(logits, dim=-1)
        z_loss = (lse ** 2).mean()

        # Switch-style aux-loss (tiny coefficient)
        N = logits.size(0)
        # f_i = fraction of dispatched (token, expert) pairs that landed on expert i
        # one-hot over topk -> sum -> (n_experts,)
        with torch.no_grad():
            one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).sum(dim=1)  # (N, n_exp)
        # gradient-flowing analog: mean of routing probabilities
        p_i = scores.mean(dim=0)
        f_i_grad = one_hot.float().mean(dim=0)
        aux_loss = self.n_experts * (f_i_grad * p_i).sum()

        # diagnostics (no grad)
        with torch.no_grad():
            # expected tokens per expert assuming top_k pure top-k dispatch
            counts = one_hot.sum(dim=0).float()            # (n_exp,)
            mean_count = counts.mean().clamp_min(1.0)
            cv = counts.std() / mean_count                  # coefficient of variation
            # entropy over the average routing distribution (bits)
            p_avg = scores.mean(dim=0).clamp_min(1e-9)
            p_avg = p_avg / p_avg.sum()
            entropy = -(p_avg * p_avg.log()).sum() / torch.log(torch.tensor(2.0, device=p_avg.device))

        return topk_idx, topk_weight, {
            "z_loss": z_loss,
            "aux_loss": aux_loss,
            "counts": counts,
            "router_cv": cv,
            "router_entropy_bits": entropy,
        }

    @torch.no_grad()
    def step_bias_update(self, counts: torch.Tensor):
        """Adjust the bias buffer in the aux-loss-free style:
        decrement bias on over-loaded experts, increment on under-loaded ones.
        `counts` is (n_experts,) of int token counts from this batch."""
        target = counts.sum() / self.n_experts
        sign = torch.sign(target - counts.float())
        self.bias.add_(sign * self.bias_update_rate)
