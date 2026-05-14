"""Constant-doc emitter for the smoke bench: each step gets a fresh batch of
random token-ids drawn from a stationary distribution. This is enough to
validate throughput, memory, router health and loss dynamics; convergence
to a target loss is *not* a goal for the smoke. Add a `seed_per_step` shift
so each step sees a fresh batch (avoids overfit-trivially-to-zero).
"""
import torch


class SyntheticTokens:
    def __init__(self, vocab_size: int, batch_size: int, seq_len: int,
                 device: str = "cuda", seed: int = 0, reset_period: int = 0):
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)
        # reset_period > 0: simulate document boundaries every `reset_period` tokens
        self.reset_period = reset_period

    def next_batch(self):
        ids = torch.randint(0, self.vocab_size,
                            (self.batch_size, self.seq_len),
                            device=self.device, generator=self.gen)
        labels = torch.randint(0, self.vocab_size,
                               (self.batch_size, self.seq_len),
                               device=self.device, generator=self.gen)
        # doc-boundary mask: positions at multiples of reset_period are doc starts.
        # We don't pass an attention mask in the smoke — FAV is causal-only — but we
        # could mark them in labels via ignore_index. For now no-op.
        return ids, labels
