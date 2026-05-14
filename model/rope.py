import torch
import torch.nn as nn


def _build_cos_sin(seq_len: int, dim: int, theta: float, device, dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)                # (S, dim/2)
    cos = freqs.cos().repeat_interleave(2, dim=-1)  # (S, dim)  -> pairs (c,c,c,c,...)
    sin = freqs.sin().repeat_interleave(2, dim=-1)
    return cos.to(dtype), sin.to(dtype)


def _rotate_half_pairs(x: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (x0,x1) -> (-x1, x0)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return out


class PartialRoPE(nn.Module):
    """Apply RoPE to the first `rope_dim` channels of each head; leave the
    rest unrotated. `rope_dim` must be even and <= head_dim."""
    def __init__(self, head_dim: int, rope_dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        assert rope_dim <= head_dim and rope_dim % 2 == 0, (rope_dim, head_dim)
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        cos, sin = _build_cos_sin(max_seq_len, rope_dim, theta, "cpu", torch.float32)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, position_ids: torch.Tensor | None = None):
        # q,k: (B, S, H, D)
        S = q.size(1)
        if position_ids is None:
            cos = self.cos_cached[:S].to(q.dtype)
            sin = self.sin_cached[:S].to(q.dtype)
        else:
            cos = self.cos_cached[position_ids].to(q.dtype)
            sin = self.sin_cached[position_ids].to(q.dtype)
        # broadcast (B, S, 1, rope_dim) or (S, rope_dim) -> (1, S, 1, rope_dim)
        if cos.dim() == 2:
            cos = cos.view(1, S, 1, self.rope_dim)
            sin = sin.view(1, S, 1, self.rope_dim)
        else:
            cos = cos.view(cos.size(0), S, 1, self.rope_dim)
            sin = sin.view(sin.size(0), S, 1, self.rope_dim)

        def _apply(x):
            x_rot = x[..., :self.rope_dim]
            x_pass = x[..., self.rope_dim:]
            x_rot = x_rot * cos + _rotate_half_pairs(x_rot) * sin
            return torch.cat([x_rot, x_pass], dim=-1)

        return _apply(q), _apply(k)
