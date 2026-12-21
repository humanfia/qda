"""The training loop's pieces of ``scale_kd``: the shuffled batcher and the padded-group KL forward."""

from __future__ import annotations

import random
from typing import Any, cast

import torch


class Batcher:
    """Shuffled passes over the rows on one rank; a batch closes at ``>= batch_tokens``."""

    def __init__(self, lens: list[int], batch_tokens: int, seed: int):
        self.lens, self.bt, self.seed = lens, batch_tokens, seed
        self.epoch, self.pos = 0, 0
        self._perm()

    def _perm(self) -> None:
        rng = random.Random(self.seed * 1000003 + self.epoch)
        self.perm = list(range(len(self.lens)))
        rng.shuffle(self.perm)

    def next(self) -> list[int]:
        """Indices of the next batch."""
        batch, tok = [], 0
        while tok < self.bt:
            if self.pos >= len(self.perm):
                self.epoch, self.pos = self.epoch + 1, 0
                self._perm()
            batch.append(self.perm[self.pos])
            tok += self.lens[self.perm[self.pos]]
            self.pos += 1
        return batch


def kl_sequences(
    student: torch.nn.Module, teacher: torch.nn.Module, rows: list[tuple[list[int], int]], chunk: int, norm: int,
    device: torch.device, backward: bool,
) -> float:  # fmt: skip
    """KL(teacher || student) summed over positions ``p-1 .. len-2`` of each row ``(ids, p)``, in one forward.

    Rows are padded on the right to the longest. The models are causal, so no real position attends to a pad, and
    with position-fixed rotary embeddings (`BATCHED_ROPE`, checked at plan time) each scored position sees what it
    sees alone; pads are never scored. With `backward`, the gradient of that sum
    / `norm` is accumulated. The head runs in chunks on detached hidden states, then the trunk's backward runs once.

    `teacher` may sit on another card than `device`: its forward runs there and only each chunk's fp32 log-probs
    move to the student's card, an exact copy, so the sum is the same whichever card the teacher is on.
    """
    ids = torch.zeros((len(rows), max(len(r) for r, _ in rows)), dtype=torch.long)
    for b, (r, _) in enumerate(rows):
        ids[b, : len(r)] = torch.tensor(r)
    ids = ids.to(device)
    sls = [(b, slice(p - 1, len(r) - 1)) for b, (r, p) in enumerate(rows)]
    # transformers model attributes (base_model, ...) are dynamic on nn.Module.
    t, s = cast(Any, teacher), cast(Any, student)
    tdev = next(teacher.parameters()).device  # the teacher's own card, when the build has two
    with torch.no_grad():
        ht = t.base_model(input_ids=ids.to(tdev)).last_hidden_state
        ht = torch.cat([ht[b, sl] for b, sl in sls])
    t_head, s_head = t.get_output_embeddings(), s.get_output_embeddings()
    total = torch.zeros((), dtype=torch.float64, device=device)
    with torch.set_grad_enabled(backward):
        h = s.base_model(input_ids=ids).last_hidden_state
        h = torch.cat([h[b, sl] for b, sl in sls])
        hd = h.detach().requires_grad_(backward)
        for a in range(0, hd.shape[0], chunk):
            with torch.no_grad():
                lpt = torch.log_softmax(t_head(ht[a : a + chunk]).float(), -1).to(device)
            lps = torch.log_softmax(s_head(hd[a : a + chunk]).float(), -1)
            kl = (lpt.exp() * (lpt - lps)).sum(-1)
            total += kl.detach().sum().double()
            if backward:
                (kl.sum() / norm).backward()
        if backward:
            h.backward(hd.grad)
    return float(total)


def kl_topk_loss(
    topv: torch.Tensor, topi: torch.Tensor, log_rest: torch.Tensor, cand_logp: torch.Tensor
) -> torch.Tensor:
    """Differentiable Top-K + tail-bucket KL(teacher || student) per position ``[T]``."""
    kl_top = (topv.exp() * (topv - cand_logp.gather(1, topi))).sum(-1)
    cand_rest = torch.logsumexp(cand_logp.scatter(1, topi, float("-inf")), dim=-1)
    has_rest = ~torch.isneginf(log_rest)
    safe_lr = torch.where(has_rest, log_rest, torch.zeros_like(log_rest))
    w_rest = torch.where(has_rest, safe_lr.exp(), torch.zeros_like(log_rest))
    safe_cr = torch.where(has_rest, cand_rest, torch.zeros_like(cand_rest))
    return kl_top + w_rest * (safe_lr - safe_cr)


def kl_sequences_cached(
    student: torch.nn.Module,
    cache: Any,
    rows: list[tuple[list[int], int, int]],
    chunk: int,
    norm: int,
    in_device: torch.device,
    out_device: torch.device,
    backward: bool,
    *,
    entropy_weight: float = 0.0,
    entropy_threshold: float = 1.42,
) -> float:
    """Offline Top-K KL(teacher || student) over `(ids, start, row_off)` rows on a possibly sharded student."""
    ids = torch.zeros((len(rows), max(len(r) for r, _, _ in rows)), dtype=torch.long)
    for b, (r, _, _) in enumerate(rows):
        ids[b, : len(r)] = torch.tensor(r)
    ids = ids.to(in_device)
    sls = [(b, slice(p - 1, len(r) - 1)) for b, (r, p, _) in enumerate(rows)]
    tv_parts, ti_parts, lr_parts = [], [], []
    for r, p, row_off in rows:
        tv, ti, lr = cache.slice_topk(row_off, len(r) - p, out_device)
        tv_parts.append(tv)
        ti_parts.append(ti)
        lr_parts.append(lr)
    topv = torch.cat(tv_parts)
    topi = torch.cat(ti_parts)
    log_rest = torch.cat(lr_parts)
    s = cast(Any, student)
    s_head = s.get_output_embeddings()
    total = torch.zeros((), dtype=torch.float64, device=out_device)
    with torch.set_grad_enabled(backward):
        h = s.base_model(input_ids=ids).last_hidden_state
        h = torch.cat([h[b, sl] for b, sl in sls])
        hd = h.detach().requires_grad_(backward)
        for a in range(0, hd.shape[0], chunk):
            b = a + chunk
            lps = torch.log_softmax(s_head(hd[a:b]).float(), -1)
            kl = kl_topk_loss(topv[a:b], topi[a:b], log_rest[a:b], lps)
            total += kl.detach().sum().double()
            if backward:
                if entropy_weight > 0.0:
                    tv = topv[a:b]
                    lr = log_rest[a:b]
                    p_top = tv.exp()
                    has_rest = ~torch.isneginf(lr)
                    safe_lr = torch.where(has_rest, lr, torch.zeros_like(lr))
                    p_rest = torch.where(has_rest, safe_lr.exp(), torch.zeros_like(lr))
                    ent = -(p_top * tv).sum(-1) - p_rest * safe_lr
                    w = torch.where(ent > entropy_threshold, 1.0 + entropy_weight, 1.0)
                    w = w / (1.0 + 0.2 * entropy_weight)
                    ((kl * w).sum() / norm).backward()
                else:
                    (kl.sum() / norm).backward()
        if backward:
            h.backward(hd.grad)
    return float(total)
