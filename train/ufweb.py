"""Ultra-FineWeb streaming dataloader.

- streams `openbmb/Ultra-FineWeb` split=`en` (not `train` — the dataset's
  splits are `en` / `zh`).
- column is `content`, not `text` (the prompt was off-by-one on naming).
- tokenizes with `gpt2` (50257 vocab) and clips ids >= 48000 down to 47999
  so the model's vocab=48000 holds. The common-token distribution is
  unaffected; only a tiny fraction of byte-level rare tokens collapse to
  the last id. For throughput/router-balance measurements this is fine.
- packs tokens into contiguous seq_len-buckets with an EOS between
  documents; emits (B, S) tensors. Document boundaries are tracked in a
  parallel `is_first_token` mask so a document-aware attention path can
  consume it later. Smoke uses full causal attention.

Each rank gets its own shard via `split_dataset_by_node` so workers across
ranks don't return the same row.
"""
from __future__ import annotations

import os
from typing import Iterator, Optional

import torch
from torch.utils.data import IterableDataset, get_worker_info

# Lazy imports — these can be slow to load and we want the import-time cost
# attributed to the rank that actually uses them.
def _load_tokenizer():
    import logging
    # silence "Token indices sequence length is longer than ..." — gpt2's
    # tokenizer warns whenever the doc is longer than its model_max_length
    # (1024). We're not feeding the gpt2 model, just tokenizing for our own.
    logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    tok.model_max_length = 10**9  # disable the warning at source too
    if tok.eos_token_id is None:
        tok.eos_token_id = tok.vocab_size - 1
    return tok


class UltraFineWebStream(IterableDataset):
    """Stream Ultra-FineWeb, tokenize, pack to (seq_len+1, ) chunks.

    Each `__iter__` yields a tuple (ids, labels, doc_starts) where
      ids:        (seq_len,)  int64
      labels:     (seq_len,)  int64  (next-token shifted, ignore -100 at packing gap if needed)
      doc_starts: (seq_len,)  bool   (True where this position is the first token of a new doc)
    """

    def __init__(self,
                 seq_len: int = 2048,
                 vocab_cap: int = 48000,
                 split: str = "en",
                 buffer_initial: int = 4,
                 seed: int = 0,
                 score_min: float = 0.0,
                 rank: int = 0,
                 world_size: int = 1):
        super().__init__()
        self.seq_len = seq_len
        self.vocab_cap = vocab_cap
        self.split = split
        self.buffer_initial = buffer_initial
        self.seed = seed
        self.score_min = score_min
        self.rank = rank
        self.world_size = world_size

    def _iter_raw(self) -> Iterator[dict]:
        # Per-worker / per-rank shard. `datasets` 2.19 IterableDataset has no
        # `.shard()` method; we use `split_dataset_by_node` (per-rank) and a
        # per-worker `.skip(worker_id).select_every(n_workers)` analogue via
        # a manual modular filter on the iterator. This is cheap because the
        # filter sees every row but drops by index — the heavy work is the
        # tokenizer downstream.
        from datasets import load_dataset
        from datasets.distributed import split_dataset_by_node
        ds = load_dataset("openbmb/Ultra-FineWeb",
                          split=self.split, streaming=True)
        # Cross-rank split first (each rank gets a disjoint round-robin of
        # the underlying shards).
        if self.world_size > 1:
            ds = split_dataset_by_node(ds, rank=self.rank, world_size=self.world_size)
        # Optional quality filter — Ultra-FineWeb already keeps score>=0.5 in
        # its own pipeline; we expose this for an `--score_min` override.
        if self.score_min > 0.0:
            ds = ds.filter(lambda r: r["score"] is not None and r["score"] >= self.score_min)
        # Per-rank shuffle.
        wi = get_worker_info()
        n_workers = wi.num_workers if wi else 1
        worker_id = wi.id if wi else 0
        ds = ds.shuffle(seed=self.seed + self.rank * 16 + worker_id, buffer_size=1024)
        it = iter(ds)
        # Per-worker stride: each worker takes every n_workers-th row.
        if n_workers > 1:
            def strided():
                for i, row in enumerate(it):
                    if i % n_workers == worker_id:
                        yield row
            return strided()
        return it

    def __iter__(self):
        tok = _load_tokenizer()
        cap = self.vocab_cap - 1  # max allowed id
        # gpt2's eos is 50256; clamp to cap so the model's vocab=48000 holds.
        eos = min(tok.eos_token_id, cap)
        seq_len = self.seq_len
        pack_len = seq_len + 1  # need one extra for label shift

        raw = self._iter_raw()
        buffer = []
        starts = []  # parallel-to-buffer: 1 if this token starts a new doc
        while True:
            # refill until we have at least pack_len tokens
            while len(buffer) < pack_len:
                try:
                    row = next(raw)
                except StopIteration:
                    return
                text = row.get("content") or row.get("text") or ""
                if not text:
                    continue
                ids = tok.encode(text, add_special_tokens=False)
                # clip rare ids
                if cap < 50256:
                    ids = [min(i, cap) for i in ids]
                if not ids:
                    continue
                # doc-start markers: 1 at first token of doc, 0 elsewhere
                marks = [1] + [0] * (len(ids) - 1)
                buffer.extend(ids)
                starts.extend(marks)
                # append EOS as a doc separator (counts as last token of doc)
                buffer.append(eos)
                starts.append(0)

            chunk_ids = buffer[:pack_len]
            chunk_marks = starts[:pack_len]
            del buffer[:seq_len]      # advance by seq_len (overlap of 1 for label shift)
            del starts[:seq_len]

            t_ids = torch.tensor(chunk_ids[:seq_len], dtype=torch.long)
            t_lbl = torch.tensor(chunk_ids[1:seq_len + 1], dtype=torch.long)
            t_ds = torch.tensor(chunk_marks[1:seq_len + 1], dtype=torch.bool)  # doc-start within the *label* positions
            yield t_ids, t_lbl, t_ds


def make_loader(seq_len: int, batch_size: int, *,
                num_workers: int = 4,
                prefetch_factor: int = 2,
                rank: int = 0,
                world_size: int = 1,
                score_min: float = 0.0,
                seed: int = 0,
                vocab_cap: int = 48000):
    """Wrap UltraFineWebStream in a DataLoader with the async-pipeline
    settings recommended for the round-2 push:
      - persistent_workers=True so worker processes keep their tokenizer + stream alive
      - pin_memory=True so the .to(device, non_blocking=True) in the loop is async
      - prefetch_factor=2 so each worker keeps 2 batches queued
    """
    from torch.utils.data import DataLoader
    ds = UltraFineWebStream(seq_len=seq_len,
                            vocab_cap=vocab_cap,
                            rank=rank, world_size=world_size,
                            seed=seed, score_min=score_min)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        drop_last=True,
    )
    return loader


class LoaderToGPU:
    """Async H2D-copy wrapper around a DataLoader. Pulls next batch on CPU,
    issues non-blocking copies to GPU, returns the previous (already-on-GPU)
    batch — this overlaps tokenize / dataloader / H2D with compute by one
    step. The first `.next_batch()` call has to wait synchronously for the
    first prefetch.
    """

    def __init__(self, loader, device: str = "cuda"):
        self.loader = loader
        self.device = device
        self._it = iter(loader)
        self._next = self._prefetch_one()

    def _prefetch_one(self):
        try:
            ids, lbl, ds_mask = next(self._it)
        except StopIteration:
            # rewind once — Ultra-FineWeb is effectively infinite at our scale,
            # but if a shard somehow exhausts we restart the iterator.
            self._it = iter(self.loader)
            ids, lbl, ds_mask = next(self._it)
        ids = ids.to(self.device, non_blocking=True)
        lbl = lbl.to(self.device, non_blocking=True)
        ds_mask = ds_mask.to(self.device, non_blocking=True)
        return ids, lbl, ds_mask

    def next_batch(self):
        cur = self._next
        self._next = self._prefetch_one()
        return cur
