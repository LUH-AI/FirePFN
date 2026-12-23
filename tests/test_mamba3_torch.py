# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Tests of the plain PyTorch Mamba-3 scan used without CUDA (firepfn/model/mamba3_torch.py)."""
import pytest
import torch

from firepfn import FirePFNClassifier, FirePFNRegressor
from firepfn.model import stream_infer
from firepfn.model.fire_pfn import FirePFN
from firepfn.model.mamba3_torch import mamba3_siso_scan

DEVICES = ["cpu", pytest.param("mps", marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs Apple MPS"))]


def _inputs(L, B=2, G=2, H=4, P=8, N=16):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)   # noqa: E731
    DT = torch.rand(B, H, L, generator=g)
    return dict(Q=r(B, L, G, N), K=r(B, L, G, N), V=r(B, L, H, P), ADT=-2 * torch.rand(B, H, L, generator=g) * DT,
                DT=DT, Trap=r(B, H, L), Q_bias=r(G, N), K_bias=r(G, N))


def _row_by_row(Q, K, V, ADT, DT, Trap, Q_bias, K_bias):
    """The recurrence of the module docstring, one row at a time in fp64."""
    H, G = V.shape[2], Q.shape[2]
    q = (Q + Q_bias).double().repeat_interleave(H // G, 2)
    k = (K + K_bias).double().repeat_interleave(H // G, 2)
    v, alpha, dt, s = V.double(), ADT.double().exp(), DT.double(), Trap.double().sigmoid()
    S = prev = torch.zeros(*V.shape[0:1], H, V.shape[3], Q.shape[3], dtype=torch.float64)
    out = []
    for t in range(V.shape[1]):
        a, d, w = (x[:, :, t, None, None] for x in (alpha, dt, s))
        vk = v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)
        S = a * (S + d * (1 - w) * prev) + d * w * vk
        prev = vk
        out.append((S @ q[:, t].unsqueeze(-1)).squeeze(-1))
    return torch.stack(out, 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("L", [1, 32, 77])
def test_scan_matches_the_recurrence(device, L):
    x = _inputs(L)
    y, _ = mamba3_siso_scan(**{k: t.to(device) for k, t in x.items()}, chunk_size=32)
    torch.testing.assert_close(y.cpu().double(), _row_by_row(**x), rtol=1e-4, atol=1e-4)


def test_scan_continues_from_a_state():
    x = _inputs(77)
    full, _ = mamba3_siso_scan(**x, chunk_size=32)
    bias = {k: x.pop(k) for k in ("Q_bias", "K_bias")}
    cut = lambda s: {k: (t[:, s] if k in "QKV" else t[..., s]) for k, t in x.items()}   # noqa: E731
    a, state = mamba3_siso_scan(**cut(slice(0, 45)), **bias, chunk_size=32)
    b, _ = mamba3_siso_scan(**cut(slice(45, None)), **bias, chunk_size=32, state=state)
    torch.testing.assert_close(torch.cat([a, b], 1), full, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_regression_model_runs_and_streams_without_cuda(device, monkeypatch):
    torch.manual_seed(0)
    model = FirePFN(ninp=128, layer_pattern=("ssm", "ssm"), ssm_config={"rope_fraction": 0.0},
                    kumo_num_blocks=2, kumo_num_inds=8, regression=True).to(device).eval()
    x, z, xq = torch.randn(90, 1, 5), torch.randn(90, 1), torch.randn(7, 1, 5)
    x[3, 0, 1] = float("nan")

    def predict():
        with torch.inference_mode():
            cache = model.build_context_cache(x.to(device), z.to(device))
            return model.predict_from_cache(cache, xq.to(device)).cpu()

    base = predict()
    assert base.shape == (7, 1, 999) and torch.isfinite(base).all()
    monkeypatch.setenv("FIREPFN_STREAM_CTX_ROWS", "50")
    monkeypatch.setenv("FIREPFN_INFER_SEG_ROWS", "40")
    monkeypatch.setenv("FIREPFN_STREAM_CHUNK_ELEMS", "20000")
    torch.testing.assert_close(predict(), base, rtol=1e-3, atol=1e-3)


def test_memory_budgets_follow_the_device(monkeypatch):
    for v in ("FIREPFN_STREAM_CTX_ROWS", "FIREPFN_INFER_SEG_ROWS", "FIREPFN_STREAM_TOKEN_BUDGET_GB"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)      # device="cpu" on a CUDA machine
    for budget in (stream_infer.stream_ctx_rows, stream_infer.infer_segment_rows):
        assert budget("cpu") == budget("mps") == 16384
        assert budget("cuda:1") == budget() == 262144
    assert not stream_infer.token_buffer_fits(1, "cpu")


@pytest.mark.parametrize("device, precision, enabled, dtype", [
    ("cuda", None, True, torch.bfloat16), ("mps", None, False, None), ("cpu", None, False, None),
    ("mps", "bf16", True, torch.bfloat16), ("cpu", "bf16", False, None)])
@pytest.mark.parametrize("estimator", [FirePFNClassifier, FirePFNRegressor])
def test_default_precision_per_device(estimator, device, precision, enabled, dtype, monkeypatch):
    seen = {}
    monkeypatch.setattr(torch.amp, "autocast", lambda kind, enabled, dtype: seen.update(
        kind=kind, enabled=enabled, dtype=dtype))
    est = estimator(precision=precision)
    est.device_ = device
    est._autocast()
    assert seen["kind"] == device and seen["enabled"] is enabled
    assert dtype is None or seen["dtype"] is dtype
