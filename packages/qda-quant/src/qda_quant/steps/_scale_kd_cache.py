"""Offline Top-K teacher log-probability cache reader for ``scale_kd`` (``qda-kl-reference/1`` format)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..step import Refused

FORMAT = "qda-kl-reference/1"


class TeacherCache:
    """Memory-mapped reader for a ``qda-kl-reference/1`` directory."""

    def __init__(self, path: Path):
        self.path = path
        mp = path / "manifest.json"
        if not mp.is_file():
            raise Refused(f"scale_kd.teacher_cache {path}: missing manifest.json")
        self.manifest = json.loads(mp.read_text())
        if self.manifest.get("format") != FORMAT:
            raise Refused(
                f"scale_kd.teacher_cache {path}: format {self.manifest.get('format')!r}, expected {FORMAT!r}"
            )
        for name in ("tokens.npy", "topv.npy", "topi.npy", "log_rest.npy"):
            if not (path / name).is_file():
                raise Refused(f"scale_kd.teacher_cache {path}: missing {name}")
        self.vocab = int(self.manifest["vocab"])
        self.k = int(self.manifest["k"])
        tok_dir = path / "tokenizer"
        self.tokenizer_dir: Path | None = tok_dir if (tok_dir / "tokenizer.json").is_file() else None
        self.tokens = np.load(path / "tokens.npy", mmap_mode="r")
        self.topv = np.load(path / "topv.npy", mmap_mode="r")
        self.topi = np.load(path / "topi.npy", mmap_mode="r")
        self.log_rest = np.load(path / "log_rest.npy", mmap_mode="r")

    def sequences(
        self, max_len: int, max_seqs: int = 0, exclude_splits: set[str] | None = None
    ) -> list[tuple[list[int], int, int]]:
        """Return ``(ids, start, row_off)`` for every sequence with >= 2 scored tokens within ``max_len``."""
        rows: list[tuple[list[int], int, int]] = []
        for s in self.manifest.get("sequences", []):
            if exclude_splits and s.get("split", "") in exclude_splits:
                continue
            tok_off = int(s["tok_off"])
            n_tok = int(s["n_tokens"])
            start = int(s["start"])
            row_off = int(s["row_off"])
            ids = self.tokens[tok_off : tok_off + min(n_tok, max_len)].tolist()
            if start >= 1 and len(ids) - start >= 2:
                rows.append((ids, start, row_off))
                if max_seqs and len(rows) >= max_seqs:
                    break
        if not rows:
            raise Refused(
                f"scale_kd.teacher_cache {self.path}: no sequence with 2 or more scored tokens within max_len {max_len}"
            )
        return rows

    def slice_topk(
        self, row_off: int, length: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(topv [T, k] fp32, topi [T, k] int64, log_rest [T] fp32)`` on `device`."""
        end = row_off + length
        tv = torch.from_numpy(np.array(self.topv[row_off:end], dtype=np.float32)).to(device)
        ti = torch.from_numpy(np.array(self.topi[row_off:end], dtype=np.int64)).to(device)
        lr = torch.from_numpy(np.array(self.log_rest[row_off:end], dtype=np.float32)).to(device)
        return tv, ti, lr
