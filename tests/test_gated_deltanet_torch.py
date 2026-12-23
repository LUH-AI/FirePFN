# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Tests of the plain PyTorch Gated DeltaNet used without CUDA (firepfn/model/gated_deltanet_torch.py)."""
import pytest
import torch
from torch.nn import functional as F

from firepfn.ensemble import apply_ensemble_member, make_ensemble_configurations
from firepfn.model.deltanet import GatedDeltaNetBranch, _SegmentState
from firepfn.model.fire_pfn import FirePFN
from firepfn.model.gated_deltanet_torch import GatedDeltaNet, gated_delta_rule

DEVICES = ["cpu", pytest.param("mps", marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs Apple MPS"))]


def _inputs(L, B=2, H=3, K=8, V=16):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)   # noqa: E731
    return dict(q=r(B, L, H, K), k=r(B, L, H, K) + 0.5, v=r(B, L, H, V), g=r(B, L, H) - 3, beta=r(B, L, H),
                A_log=r(H), dt_bias=r(H) - 2)


def _row_by_row(q, k, v, g, beta, A_log, dt_bias):
    """The recurrence of the module docstring, one row at a time in fp64."""
    q, k, v, g, beta, A_log, dt_bias = (x.double() for x in (q, k, v, g, beta, A_log, dt_bias))
    q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    a, b = (-A_log.exp() * F.softplus(g + dt_bias)).exp(), beta.sigmoid()
    S = torch.zeros(v.shape[0], v.shape[2], v.shape[3], k.shape[3], dtype=torch.float64)
    out = []
    for t in range(v.shape[1]):
        S = a[:, t, :, None, None] * S
        u = b[:, t, :, None] * (v[:, t] - (S @ k[:, t].unsqueeze(-1)).squeeze(-1))
        S = S + u.unsqueeze(-1) * k[:, t].unsqueeze(-2)
        out.append((S @ q[:, t].unsqueeze(-1)).squeeze(-1) * k.shape[-1] ** -0.5)
    return torch.stack(out, 1), S


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("L", [1, 32, 77])
def test_delta_rule_matches_the_recurrence(device, L):
    x = _inputs(L)
    y, S = gated_delta_rule(**{k: t.to(device) for k, t in x.items()}, chunk_size=32)
    y_ref, S_ref = _row_by_row(**x)
    torch.testing.assert_close(y.cpu().double(), y_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(S.cpu().double(), S_ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_layer_is_causal_and_continues_from_a_state(device):
    torch.manual_seed(0)
    branch = GatedDeltaNetBranch(32, head_dim=8, num_heads=2, layer_idx=0).to(device)
    x = torch.randn(2, 150, 32, device=device)
    with torch.no_grad():
        full = branch.run_gdn(x)[0]
        state = _SegmentState()
        parts = [branch.run_gdn(x[:, s], past_key_values=state, use_cache=True)[0]
                 for s in (slice(0, 2), slice(2, 91), slice(91, None))]
        changed = x.clone()
        changed[:, 100:] += 1.0
        torch.testing.assert_close(branch.run_gdn(changed)[0][:, :100], full[:, :100], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(torch.cat(parts, 1), full, rtol=1e-4, atol=1e-5)


def test_parameters_match_the_vendored_layer():
    fla = pytest.importorskip("firepfn._vendor.fla.layers.gated_deltanet", exc_type=ImportError)
    kw = dict(hidden_size=32, head_dim=8, num_heads=2, expand_v=2.0)
    ours, theirs = GatedDeltaNet(**kw), fla.GatedDeltaNet(**kw)
    shapes = lambda m: {k: v.shape for k, v in m.state_dict().items()}   # noqa: E731
    assert shapes(ours) == shapes(theirs)
    assert ours.o_norm.eps == theirs.o_norm.eps


@pytest.mark.parametrize("device", DEVICES)
def test_classification_model_runs_and_streams_without_cuda(device, monkeypatch):
    torch.manual_seed(0)
    model = FirePFN(ninp=128, layer_pattern=("ssm", "attn", "deltanet"), ssm_config={"rope_fraction": 0.0},
                    kumo_num_blocks=2, kumo_num_inds=8).to(device).eval()
    x, y, xq = torch.randn(90, 1, 5), torch.randint(0, 3, (90, 1)).float(), torch.randn(7, 1, 5)
    x[3, 0, 1] = float("nan")

    def predict():
        with torch.inference_mode():
            cache = model.build_context_cache(x.to(device), y.to(device))
            return model.predict_from_cache(cache, xq.to(device)).cpu()

    base = predict()
    assert base.shape[:2] == (7, 1) and torch.isfinite(base).all()
    monkeypatch.setenv("FIREPFN_STREAM_CTX_ROWS", "50")
    monkeypatch.setenv("FIREPFN_INFER_SEG_ROWS", "40")
    monkeypatch.setenv("FIREPFN_STREAM_CHUNK_ELEMS", "20000")
    torch.testing.assert_close(predict(), base, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_ensemble_members_are_the_same_on_every_device(device):
    xs, ys = torch.randn(40, 1, 6), (torch.arange(40) % 3).float()[:, None]
    for config in make_ensemble_configurations(6, 3, 40, 6, True, True, 0):
        want = apply_ensemble_member(xs, ys, [int(c or 0) for c in config], 40, 3)
        got = apply_ensemble_member(xs.to(device), ys.to(device), config, 40, 3)
        for a, b in zip(got, want):
            torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0)
