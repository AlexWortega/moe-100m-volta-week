from dataclasses import dataclass, asdict, field
from typing import Optional


@dataclass
class ModelConfig:
    vocab_size: int = 48000
    d_model: int = 512
    n_layers: int = 12
    n_q_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    rope_partial: int = 32           # apply RoPE to first 32 of 64 head channels
    rope_theta: float = 10000.0
    d_ff: int = 1280                 # 8/3 * d, rounded to mult of 64
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    top_k: int = 2
    moe_first_layer: int = 1         # layer 0 dense; >= 1 MoE
    router_z_coef: float = 1e-3
    router_aux_coef: float = 1e-4
    bias_update_rate: float = 1e-3
    max_seq_len: int = 2048
    tie_embeddings: bool = True
    rms_eps: float = 1e-6
    init_std: float = 0.02
    # muP-output scale: final logits divided by sqrt(d_model / d_base)
    mup_base_d: int = 512
    # attention backend: "fav" | "sdpa" | "manual"
    attn_backend: str = "sdpa"
    # MoE dispatch backend: "bmm" | "triton"
    moe_backend: str = "bmm"
    # smear-gate: per-head learned scalar (+ a tiny mix-with-Q gate)
    smear_gate: bool = True

    def as_dict(self):
        return asdict(self)


def small_config(**overrides) -> ModelConfig:
    """The 100M-active config from PLAN.md."""
    cfg = ModelConfig()
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(f"unknown config key: {k}")
        setattr(cfg, k, v)
    return cfg
