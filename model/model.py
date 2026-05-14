"""Top-level MoE language model.

Tied 48 000-token embeddings, 12 blocks (1 dense FFN, 11 MoE FFN), muP-output
scaling on the final logits. Returns logits + a dict of aggregated router
diagnostics from every MoE layer.
"""
import math
from typing import Optional, Dict, List

import torch
import torch.nn as nn

from .block import Block
from .config import ModelConfig
from .norm import RMSNorm


class MoEModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # muP-output scale: divide logits by sqrt(d_model / d_base)
        self.mup_scale = math.sqrt(cfg.mup_base_d / cfg.d_model)
        # initialization
        self.apply(self._init_weights)

    def _init_weights(self, m):
        cfg = self.cfg
        if isinstance(m, nn.Linear):
            # OrthoInit on every nn.Linear (Muon will own these in the optimizer)
            with torch.no_grad():
                nn.init.orthogonal_(m.weight)
                # scale to maintain ~ N(0, 1/fan_in) per-coord
                fan_in = m.weight.size(1)
                m.weight.mul_(1.0 / math.sqrt(fan_in) * math.sqrt(m.weight.size(0)))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=cfg.init_std)

    def forward(self, input_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None,
                return_aux: bool = True):
        # input_ids: (B, S)
        x = self.embed(input_ids)
        aux_total = {"z_loss": 0.0, "aux_loss": 0.0,
                     "router_cv_sum": 0.0, "router_entropy_sum": 0.0,
                     "n_moe": 0, "counts_per_layer": []}
        for blk in self.blocks:
            x, aux = blk(x)
            if aux is not None:
                aux_total["z_loss"] = aux_total["z_loss"] + aux["z_loss"]
                aux_total["aux_loss"] = aux_total["aux_loss"] + aux["aux_loss"]
                aux_total["router_cv_sum"] = aux_total["router_cv_sum"] + aux["router_cv"].detach()
                aux_total["router_entropy_sum"] = aux_total["router_entropy_sum"] + aux["router_entropy_bits"].detach()
                aux_total["n_moe"] += 1
                aux_total["counts_per_layer"].append(aux["counts"].detach())
        x = self.final_norm(x)
        if self.lm_head is None:
            logits = torch.nn.functional.linear(x, self.embed.weight)
        else:
            logits = self.lm_head(x)
        logits = logits * self.mup_scale

        loss = None
        if labels is not None:
            # Chunked cross-entropy: avoid materializing the full (B*S, V)
            # fp32 logits tensor (≈ 6 GB at B=16,S=2048,V=48k). Each chunk
            # casts only its slice to fp32, computes log_softmax + NLL, and
            # contributes a fraction to the mean. Same value as a single CE,
            # but autograd doesn't need to hold the full (B*S, V) fp32 tensor.
            V = logits.size(-1)
            lg = logits.reshape(-1, V)
            tg = labels.reshape(-1).long()
            n_total = tg.size(0)
            CHUNK = 4096
            loss = lg.new_zeros((), dtype=torch.float32)
            for i in range(0, n_total, CHUNK):
                lg_i = lg[i:i+CHUNK].float()
                tg_i = tg[i:i+CHUNK]
                # weight = (chunk size) / total — gives a true mean across all positions
                w = (lg_i.size(0) / n_total)
                ce_i = torch.nn.functional.cross_entropy(
                    lg_i, tg_i, ignore_index=-100, reduction="mean"
                )
                loss = loss + ce_i * w

        if return_aux:
            n_moe = max(1, aux_total["n_moe"])
            aux_total["router_cv"] = aux_total["router_cv_sum"] / n_moe
            aux_total["router_entropy_bits"] = aux_total["router_entropy_sum"] / n_moe
            return logits, loss, aux_total
        return logits, loss

    @torch.no_grad()
    def step_router_biases(self, counts_per_layer: List[torch.Tensor]):
        i = 0
        for blk in self.blocks:
            if blk.is_moe:
                blk.ffn.router.step_bias_update(counts_per_layer[i])
                i += 1

    def num_parameters(self, only_active: bool = False) -> int:
        if not only_active:
            return sum(p.numel() for p in self.parameters())
        total = 0
        for n, p in self.named_parameters():
            # Active path: every routed expert costs `top_k / n_routed_experts`
            # of its parameter count *on a typical token*.
            if "routed_experts" in n:
                blk = n.split(".routed_experts.")[0]
                total += int(p.numel() * self.cfg.top_k / self.cfg.n_routed_experts)
            else:
                total += p.numel()
        return total
