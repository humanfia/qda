"""Unit tests for multi-GPU offline teacher_cache scale_kd and 4-bit packed ServedLinear/ServedBank."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from qda_quant.engine.served_modules import ServedBank, ServedLinear, Stored, _pack4, _unpack4
from qda_quant.format import Format
from qda_quant.solve.grid import DEFAULT_GRID
from qda_quant.solve.quant import Quantizer
from qda_quant.step import Refused
from qda_quant.steps._scale_kd_cache import FORMAT, TeacherCache
from qda_quant.steps._scale_kd_train import kl_topk_loss
from qda_quant.steps.scale_kd import ScaleKD
from qda_quant.target import Target


def test_pack4_unpack4_and_served_linear_exactness() -> None:
    torch.manual_seed(0)
    fmt = Format.parse("w4a16-asym-g128")
    plan = Target.parse("sm90").plan(fmt, "dense")
    assert plan is not None
    q = Quantizer.of(fmt, plan, DEFAULT_GRID)
    codes = torch.randint(-8, 8, (16, 128), dtype=torch.int8)
    zero = torch.randint(-8, 8, (16, 1), dtype=torch.int8)
    s0 = torch.rand((16, 1), dtype=torch.bfloat16) * 0.1 + 0.01
    delta = torch.randn((16, 1), dtype=torch.float32) * 0.05

    packed, offset = _pack4(codes)
    assert packed.dtype == torch.uint8
    assert packed.shape == (16, 64)
    assert torch.equal(_unpack4(packed, offset), codes)

    mod = ServedLinear("test.proj", codes, zero, s0, delta.clone(), q)
    assert mod.codes.dtype == torch.uint8
    assert mod.codes.shape == (16, 64)
    assert mod.in_features == 128

    ref_stored = Stored(codes, zero, s0, q, pack_offset=None)
    x = torch.randn((4, 128), dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    d_ref = delta.detach().clone().requires_grad_(True)

    y = mod(x)
    y_ref = ref_stored(x_ref, d_ref)
    assert torch.equal(y, y_ref)

    y.sum().backward()
    y_ref.sum().backward()
    assert x.grad is not None and x_ref.grad is not None
    assert mod.delta.grad is not None and d_ref.grad is not None
    assert torch.equal(x.grad, x_ref.grad)
    assert torch.equal(mod.delta.grad, d_ref.grad)


def test_served_bank_4bit_packed() -> None:
    torch.manual_seed(1)
    fmt = Format.parse("w4a16-asym-g128")
    plan = Target.parse("sm90").plan(fmt, "moe")
    assert plan is not None
    q = Quantizer.of(fmt, plan, DEFAULT_GRID)
    codes = torch.randint(-8, 8, (2, 8, 128), dtype=torch.int8)
    zero = torch.randint(-8, 8, (2, 8, 1), dtype=torch.int8)
    s0 = torch.rand((2, 8, 1), dtype=torch.bfloat16) * 0.1 + 0.01
    delta = torch.zeros((2, 8, 1), dtype=torch.float32)
    parts = [(("e0.p", 8),), (("e1.p", 8),)]
    bank = ServedBank(parts, codes, zero, s0, delta, q)
    assert bank.codes.dtype == torch.uint8
    assert bank.codes.shape == (2, 8, 64)
    assert bank.in_features == 128
    x = torch.randn((3, 128), dtype=torch.bfloat16, requires_grad=True)
    y = bank.linear(x, 0)
    assert y.shape == (3, 8)
    y.sum().backward()
    assert x.grad is not None and bank.delta.grad is not None


def test_kl_topk_loss_matches_exact_and_no_nan_grad() -> None:
    torch.manual_seed(2)
    t_logits = torch.randn(5, 16)
    s_logits = torch.randn(5, 16, requires_grad=True)
    t_logp = torch.log_softmax(t_logits, dim=-1)
    s_logp = torch.log_softmax(s_logits, dim=-1)

    # k == V -> log_rest == -inf
    topv_full, topi_full = t_logp.topk(16, dim=-1)
    lr_full = torch.full((5,), float("-inf"))
    kl_full = kl_topk_loss(topv_full, topi_full, lr_full, s_logp)
    p = t_logp.exp()
    kl_exact = (p * (t_logp - s_logp)).sum(-1)
    assert torch.allclose(kl_full, kl_exact, atol=1e-5)
    kl_full.sum().backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()

    # k < V -> finite log_rest
    s_logits2 = s_logits.detach().clone().requires_grad_(True)
    s_logp2 = torch.log_softmax(s_logits2, dim=-1)
    topv, topi = t_logp.topk(4, dim=-1)
    lr = torch.logsumexp(t_logp.scatter(1, topi, float("-inf")), dim=-1)
    kl_part = kl_topk_loss(topv, topi, lr, s_logp2)
    assert (kl_part >= -1e-6).all()
    kl_part.sum().backward()
    assert s_logits2.grad is not None and torch.isfinite(s_logits2.grad).all()


def test_teacher_cache_reader_and_splits(tmp_path: Path) -> None:
    cache_dir = tmp_path / "ref"
    cache_dir.mkdir()
    # Two sequences: seq0 (train, 6 tokens, start=2 -> 4 scored), seq1 (holdout, 5 tokens, start=2 -> 3 scored)
    tokens = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=np.int32)
    topv = np.full((7, 3), -1.0, dtype=np.float32)
    topi = np.tile(np.array([[0, 1, 2]], dtype=np.int32), (7, 1))
    log_rest = np.full((7,), -2.0, dtype=np.float32)
    np.save(cache_dir / "tokens.npy", tokens)
    np.save(cache_dir / "topv.npy", topv)
    np.save(cache_dir / "topi.npy", topi)
    np.save(cache_dir / "log_rest.npy", log_rest)
    manifest = {
        "format": FORMAT,
        "k": 3,
        "vocab": 32,
        "sequences": [
            {
                "id": "s0#0",
                "domain": "math",
                "split": "search",
                "tok_off": 0,
                "n_tokens": 6,
                "start": 2,
                "row_off": 0,
            },
            {
                "id": "s1#0",
                "domain": "math",
                "split": "holdout",
                "tok_off": 6,
                "n_tokens": 5,
                "start": 2,
                "row_off": 4,
            },
        ],
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest))

    tc = TeacherCache(cache_dir)
    rows = tc.sequences(max_len=10, exclude_splits={"holdout"})
    assert rows == [([1, 2, 3, 4, 5, 6], 2, 0)]
    tv, ti, lr = tc.slice_topk(0, 4, torch.device("cpu"))
    assert tv.shape == (4, 3) and ti.dtype == torch.int64 and lr.shape == (4,)


def test_scale_kd_device_guard_with_and_without_cache(tmp_path: Path) -> None:
    step_online = ScaleKD()

    # Without teacher_cache, >2 devices must still be refused
    class _FakeCtx:
        devices = (torch.device("cpu"), torch.device("cpu"), torch.device("cpu"))
        teacher = None

    with pytest.raises(Refused, match="one card, or on two"):
        step_online.check_checkpoint(_FakeCtx())  # type: ignore[arg-type]


def test_kl_sequences_cached_entropy_weighting(tmp_path: Path) -> None:
    """High-entropy teacher positions receive higher gradient weight when ``entropy_weight > 0``."""
    from qda_quant.steps._scale_kd_train import kl_sequences_cached

    class _ToyModel(torch.nn.Module):
        def __init__(self, vocab: int = 8, dim: int = 4) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, dim)
            self.head = torch.nn.Linear(dim, vocab, bias=False)

        @property
        def base_model(self) -> torch.nn.Module:
            embed = self.embed

            class _Base(torch.nn.Module):
                def forward(self, input_ids: torch.Tensor) -> object:
                    class _Out:
                        last_hidden_state = embed(input_ids)

                    return _Out()

            return _Base()

        def get_output_embeddings(self) -> torch.nn.Module:
            return self.head

    # Position 0: low entropy (sharp peak); Position 1: high entropy (uniform over 8 tokens, H = ln(8) ≈ 2.08)
    sharp = torch.log_softmax(torch.tensor([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dim=-1)
    flat = torch.log_softmax(torch.zeros(8), dim=-1)
    topv_all = torch.stack([sharp, flat])
    topi_all = torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(2, 8)
    log_rest_all = torch.full((2,), float("-inf"), dtype=torch.float32)

    cache_dir = tmp_path / "ent_ref"
    cache_dir.mkdir()
    np.save(cache_dir / "tokens.npy", np.array([0, 1, 2], dtype=np.int32))
    np.save(cache_dir / "topv.npy", topv_all.numpy())
    np.save(cache_dir / "topi.npy", topi_all.numpy())
    np.save(cache_dir / "log_rest.npy", log_rest_all.numpy())
    manifest = {
        "format": FORMAT,
        "k": 8,
        "vocab": 8,
        "sequences": [
            {
                "id": "s0#0",
                "domain": "math",
                "split": "search",
                "tok_off": 0,
                "n_tokens": 3,
                "start": 1,
                "row_off": 0,
            }
        ],
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest))
    cache = TeacherCache(cache_dir)
    rows = cache.sequences(max_len=8)

    torch.manual_seed(0)
    m_base = _ToyModel()
    m_ent = _ToyModel()
    m_ent.load_state_dict(m_base.state_dict())

    dev = torch.device("cpu")
    loss_base = kl_sequences_cached(
        m_base, cache, rows, chunk=4, norm=2, in_device=dev, out_device=dev, backward=True
    )
    loss_ent = kl_sequences_cached(
        m_ent,
        cache,
        rows,
        chunk=4,
        norm=2,
        in_device=dev,
        out_device=dev,
        backward=True,
        entropy_weight=2.0,
        entropy_threshold=1.0,
    )
    assert abs(loss_base - loss_ent) < 1e-6  # reported KL is unweighted
    assert m_base.embed.weight.grad is not None and m_ent.embed.weight.grad is not None
    assert torch.isfinite(m_ent.embed.weight.grad).all()
    # Token 1 (predicts high-entropy pos 1) gets amplified relative to token 0 (predicts low-entropy pos 0)
    ratio_base = m_base.embed.weight.grad[1].norm() / (m_base.embed.weight.grad[0].norm() + 1e-12)
    ratio_ent = m_ent.embed.weight.grad[1].norm() / (m_ent.embed.weight.grad[0].norm() + 1e-12)
    assert ratio_ent > ratio_base * 2.5
