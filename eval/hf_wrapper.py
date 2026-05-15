"""Hugging Face PreTrainedModel wrapper around our custom MoEModel.

Purpose: let `lm-evaluation-harness` (and any HF-native consumer) drive our
model through the standard `model(input_ids=...).logits` interface.

Notes on vocab:
    Our model was trained against `gpt2` tokenizer ids clipped to
    `< 48000`. The HF wrapper therefore:
      - reports `config.vocab_size = 50257` (gpt2's full vocab) so that the
        downstream harness, which tokenizes with the unmodified gpt2
        tokenizer, does not crash when target token ids land in
        [48000, 50257);
      - internally clamps `input_ids` to `< 48000` before feeding them to
        `MoEModel` (which is exactly what the training-time loader did);
      - pads the model's `(B, S, 48000)` logits to `(B, S, 50257)` by
        appending a constant very-negative logit (-1e4) for ids
        >= 48000, so rare gpt2 tokens carry near-zero predicted probability.

This is a faithful representation of what the model actually learned: rare
tokens were collapsed to a single "unknown" slot at training time, so we
charge them ~zero predicted probability at eval time. It will slightly
inflate perplexity on text that uses rare tokens (Unicode, long-tail BPE)
relative to a model that natively covers 50257.
"""
from __future__ import annotations

import os
import sys
from dataclasses import asdict
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

# Local import — make the run-dir importable
_RUN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _RUN_DIR not in sys.path:
    sys.path.insert(0, _RUN_DIR)

from model import MoEModel, ModelConfig as _NativeMoEConfig  # noqa: E402


# Constant for padding logits at unseen vocab positions. -1e4 (not -inf)
# so that downstream softmax stays finite under fp16.
_PAD_LOGIT_VALUE = -1e4


class MoEVoltaConfig(PretrainedConfig):
    """HF config for the MoE volta model. Mirrors MoEModelConfig 1:1 plus
    the standard HF fields the harness reads (vocab_size, max_position_
    embeddings, model_type)."""

    model_type = "moe_volta"

    def __init__(
        self,
        # Native MoE fields. `top_k` is renamed to `moe_top_k` to avoid the
        # HF generation-config conflict (PretrainedConfig reserves `top_k`
        # for sampling and defaults it to 50).
        native_vocab_size: int = 48000,
        d_model: int = 512,
        n_layers: int = 12,
        n_q_heads: int = 8,
        n_kv_heads: int = 2,
        head_dim: int = 64,
        rope_partial: int = 32,
        rope_theta: float = 10000.0,
        d_ff: int = 1280,
        n_routed_experts: int = 8,
        n_shared_experts: int = 1,
        moe_top_k: int = 2,
        moe_first_layer: int = 1,
        router_z_coef: float = 1e-3,
        router_aux_coef: float = 1e-4,
        bias_update_rate: float = 1e-3,
        max_seq_len: int = 2048,
        tie_embeddings: bool = True,
        rms_eps: float = 1e-6,
        init_std: float = 0.02,
        mup_base_d: int = 512,
        attn_backend: str = "sdpa",
        moe_backend: str = "bmm",
        smear_gate: bool = True,
        # HF-facing fields
        vocab_size: int = 50257,
        max_position_embeddings: int = 2048,
        **kwargs,
    ):
        super().__init__(**kwargs)
        # Now overwrite anything HF defaulted that we care about.
        self.native_vocab_size = native_vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.rope_partial = rope_partial
        self.rope_theta = rope_theta
        self.d_ff = d_ff
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.moe_top_k = moe_top_k
        self.moe_first_layer = moe_first_layer
        self.router_z_coef = router_z_coef
        self.router_aux_coef = router_aux_coef
        self.bias_update_rate = bias_update_rate
        self.max_seq_len = max_seq_len
        self.tie_embeddings = tie_embeddings
        self.rms_eps = rms_eps
        self.init_std = init_std
        self.mup_base_d = mup_base_d
        self.attn_backend = attn_backend
        self.moe_backend = moe_backend
        self.smear_gate = smear_gate
        # HF fields
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings

    def to_native(self) -> "_NativeMoEConfig":
        return _NativeMoEConfig(
            vocab_size=self.native_vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_q_heads=self.n_q_heads,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            rope_partial=self.rope_partial,
            rope_theta=self.rope_theta,
            d_ff=self.d_ff,
            n_routed_experts=self.n_routed_experts,
            n_shared_experts=self.n_shared_experts,
            top_k=self.moe_top_k,
            moe_first_layer=self.moe_first_layer,
            router_z_coef=self.router_z_coef,
            router_aux_coef=self.router_aux_coef,
            bias_update_rate=self.bias_update_rate,
            max_seq_len=self.max_seq_len,
            tie_embeddings=self.tie_embeddings,
            rms_eps=self.rms_eps,
            init_std=self.init_std,
            mup_base_d=self.mup_base_d,
            attn_backend=self.attn_backend,
            moe_backend=self.moe_backend,
            smear_gate=self.smear_gate,
        )


class MoEVoltaForCausalLM(PreTrainedModel):
    config_class = MoEVoltaConfig
    base_model_prefix = "moe"
    supports_gradient_checkpointing = False

    def __init__(self, config: MoEVoltaConfig):
        super().__init__(config)
        self.native_cfg = config.to_native()
        self.moe = MoEModel(self.native_cfg)
        # HF expects a `.lm_head` on a CausalLM for many helpers; our weights
        # are tied to embed.weight inside MoEModel so we don't add one here.

    def get_input_embeddings(self):
        return self.moe.embed

    def set_input_embeddings(self, value):
        self.moe.embed = value

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        past_key_values=None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds=None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        if input_ids is None and inputs_embeds is not None:
            raise NotImplementedError("inputs_embeds path not implemented")

        native_vocab = self.native_cfg.vocab_size
        hf_vocab = self.config.vocab_size

        ids = input_ids
        # Clamp ids to the model's native vocab (mirrors training-time clip).
        ids_clipped = torch.clamp(ids, max=native_vocab - 1)

        logits_native, _, _ = self.moe(ids_clipped, labels=None, return_aux=True)
        # logits_native: (B, S, native_vocab)

        if hf_vocab > native_vocab:
            pad_width = hf_vocab - native_vocab
            pad_shape = (*logits_native.shape[:-1], pad_width)
            pad = torch.full(
                pad_shape, _PAD_LOGIT_VALUE,
                dtype=logits_native.dtype, device=logits_native.device,
            )
            logits = torch.cat([logits_native, pad], dim=-1)
        else:
            logits = logits_native

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1).long(),
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=None,
            attentions=None,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, **kwargs
    ):
        # No KV cache support; always feed the full prefix.
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


# Register with the AutoModel API so AutoModelForCausalLM.from_pretrained
# can resolve it. Safe to call multiple times.
def register():
    from transformers import AutoConfig, AutoModelForCausalLM
    try:
        AutoConfig.register("moe_volta", MoEVoltaConfig)
    except ValueError:
        pass
    try:
        AutoModelForCausalLM.register(MoEVoltaConfig, MoEVoltaForCausalLM)
    except ValueError:
        pass


def load_from_ckpt(ckpt_path: str, dtype: torch.dtype = torch.float16,
                   device: str = "cuda:0") -> MoEVoltaForCausalLM:
    """Build the HF wrapper around a `final_ema.pt`-style checkpoint."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "cfg" not in sd or "model" not in sd:
        raise ValueError(f"checkpoint at {ckpt_path} missing 'cfg' or 'model'")
    cfg_dict = sd["cfg"]
    hf_cfg = MoEVoltaConfig(
        native_vocab_size=cfg_dict["vocab_size"],
        d_model=cfg_dict["d_model"],
        n_layers=cfg_dict["n_layers"],
        n_q_heads=cfg_dict["n_q_heads"],
        n_kv_heads=cfg_dict["n_kv_heads"],
        head_dim=cfg_dict["head_dim"],
        rope_partial=cfg_dict["rope_partial"],
        rope_theta=cfg_dict["rope_theta"],
        d_ff=cfg_dict["d_ff"],
        n_routed_experts=cfg_dict["n_routed_experts"],
        n_shared_experts=cfg_dict["n_shared_experts"],
        moe_top_k=cfg_dict["top_k"],
        moe_first_layer=cfg_dict["moe_first_layer"],
        router_z_coef=cfg_dict["router_z_coef"],
        router_aux_coef=cfg_dict["router_aux_coef"],
        bias_update_rate=cfg_dict["bias_update_rate"],
        max_seq_len=cfg_dict["max_seq_len"],
        tie_embeddings=cfg_dict["tie_embeddings"],
        rms_eps=cfg_dict["rms_eps"],
        init_std=cfg_dict["init_std"],
        mup_base_d=cfg_dict["mup_base_d"],
        attn_backend=cfg_dict["attn_backend"],
        moe_backend=cfg_dict["moe_backend"],
        smear_gate=cfg_dict["smear_gate"],
        vocab_size=50257,
        max_position_embeddings=cfg_dict["max_seq_len"],
    )
    model = MoEVoltaForCausalLM(hf_cfg)
    missing, unexpected = model.moe.load_state_dict(sd["model"], strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"state_dict mismatch: missing={missing} unexpected={unexpected}"
        )
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpts/final_ema.pt")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    register()
    m = load_from_ckpt(args.ckpt, dtype=torch.float16, device=args.device)
    print(f"params={sum(p.numel() for p in m.parameters())/1e6:.2f} M")
    ids = torch.tensor([[1, 2, 3, 4, 5]], device=args.device)
    out = m(input_ids=ids)
    print(f"logits.shape={tuple(out.logits.shape)}  dtype={out.logits.dtype}")
    print(f"native_vocab={m.native_cfg.vocab_size}  hf_vocab={m.config.vocab_size}")
