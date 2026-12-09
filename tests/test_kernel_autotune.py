# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Tests of the kernel launch-configuration tables (firepfn/model/kernel_autotune.py).

The first group runs everywhere (the GPU queries are faked). The ``gpu`` tests launch a small
autotuned Triton kernel in fresh processes and are skipped without a CUDA GPU.
"""
import json
import subprocess
import sys
import textwrap

import pytest
import torch
import triton
import triton.language as tl

from firepfn.model import kernel_autotune as ka


@triton.jit
def _copy_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=offs < n), mask=offs < n)


CONFIGS = [triton.Config({"BLOCK": 64}, num_warps=2), triton.Config({"BLOCK": 128}, num_warps=4)]
KERNEL = f"{__name__}._copy_kernel"


@pytest.fixture
def fake_gpu(monkeypatch, tmp_path):
    """sm_00, no shipped table, machine table in tmp_path/cache."""
    monkeypatch.setattr(ka, "_arch", lambda: "sm_00")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Fake GPU")
    monkeypatch.setattr(ka, "TABLE_DIR", tmp_path / "shipped")
    monkeypatch.setenv("FIREPFN_KERNEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(ka, "_tables", {})
    monkeypatch.setattr(ka, "_warned", set())
    monkeypatch.setattr(ka, "_MODE", "table")
    return tmp_path


def _tuner():
    return ka.autotune(CONFIGS, key=["n"])(_copy_kernel)


def test_user_cache_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("FIREPFN_KERNEL_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert ka.user_cache_dir() == tmp_path / "firepfn" / "kernel_configs"
    monkeypatch.setenv("FIREPFN_KERNEL_CACHE", str(tmp_path / "x"))
    assert ka.user_cache_dir() == tmp_path / "x"
    for off in ("off", "0", "false", ""):
        monkeypatch.setenv("FIREPFN_KERNEL_CACHE", off)
        assert ka.user_cache_dir() is None


def test_write_table_merges(fake_gpu):
    path = fake_gpu / "t.json"
    ka._write_table(path, {"k1": {"(1,)": {"a": 1}}})
    ka._write_table(path, {"k1": {"(2,)": {"a": 2}}, "k2": {"(1,)": {"b": 1}}})
    data = json.loads(path.read_text())
    assert data["arch"] == "sm_00" and data["device"] == "Fake GPU"
    assert data["kernels"] == {"k1": {"(1,)": {"a": 1}, "(2,)": {"a": 2}}, "k2": {"(1,)": {"b": 1}}}


def test_lookup_order_and_candidates(fake_gpu):
    tuner = _tuner()
    key = (1000, "torch.float32", "torch.float32")
    shipped = {KERNEL: {repr(key): ka._config_dict(CONFIGS[1])}}
    ka.TABLE_DIR.mkdir()
    (ka.TABLE_DIR / "sm_00.json").write_text(json.dumps({"kernels": shipped}))
    cfg, source = tuner._lookup(key)
    assert source == "shipped" and cfg is CONFIGS[1]

    other = (2000, "torch.float32", "torch.float32")
    ka._store_user(KERNEL, repr(other), ka._config_dict(CONFIGS[0]))
    assert tuner._lookup(other) == (CONFIGS[0], "user")

    # a configuration that is not among the kernel's candidates is ignored
    ka._store_user(KERNEL, repr((3000,)), {"BLOCK": 256, "num_warps": 8})
    assert tuner._lookup((3000,)) == (None, None)


def test_modes_runtime_and_strict_ignore_machine_table(fake_gpu, monkeypatch):
    tuner = _tuner()
    ka._store_user(KERNEL, repr((5,)), ka._config_dict(CONFIGS[0]))
    monkeypatch.setattr(ka, "_MODE", "strict")
    assert tuner._lookup((5,)) == (None, None)
    monkeypatch.setattr(ka, "_MODE", "runtime")
    assert tuner._lookup((5,)) == (None, None)


def test_warns_once_without_shipped_table(fake_gpu):
    with pytest.warns(ka.FirePFNKernelConfigWarning, match="sm_00"):
        ka._table("sm_00")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ka._table("sm_00")


def test_unreadable_machine_table_is_ignored(fake_gpu):
    cache = fake_gpu / "cache"
    cache.mkdir()
    (cache / "sm_00.json").write_text("{not json")
    with pytest.warns(ka.FirePFNKernelConfigWarning, match="unreadable"):
        assert ka._user_table("sm_00") == {}


def test_shipped_tables_are_valid():
    for path in ka.TABLE_DIR.glob("sm_*.json"):
        data = json.loads(path.read_text())
        assert data["arch"] == path.stem and data["kernels"], path


# --------------------------------------------------------------------------------------------- #
#  GPU: a real autotuned kernel in fresh processes
# --------------------------------------------------------------------------------------------- #

KERNEL_MODULE = textwrap.dedent('''
    import json, torch, triton, triton.language as tl
    from firepfn.model import kernel_autotune as ka

    @ka.autotune([triton.Config({"BLOCK": 64}, num_warps=2),
                  triton.Config({"BLOCK": 128}, num_warps=4)], key=["n"])
    @triton.jit
    def copy_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=offs < n), mask=offs < n)

    x = torch.arange(1000, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    copy_kernel[lambda m: (triton.cdiv(1000, m["BLOCK"]),)](x, y, 1000)
    assert torch.equal(x, y)
    print("STATS " + json.dumps(ka.stats()))
''')


def _run(tmp_path, **env):
    (tmp_path / "kmod.py").write_text(KERNEL_MODULE)
    import os
    p = subprocess.run([sys.executable, "-W", "ignore", str(tmp_path / "kmod.py")],
                       env={**os.environ, **env}, capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0 or "KernelConfigMissing" in p.stderr, p.stderr
    stats = [ln for ln in p.stdout.splitlines() if ln.startswith("STATS ")]
    return (json.loads(stats[0][6:]) if stats else None), p.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_machine_table_persists_autotuning_across_processes(tmp_path):
    cache = tmp_path / "cache"
    first, _ = _run(tmp_path, FIREPFN_KERNEL_CACHE=str(cache), FIREPFN_AUTOTUNE="table")
    assert first["misses"] == 1 and first["cache_hits"] == 0
    tables = list(cache.glob("sm_*.json"))
    assert len(tables) == 1 and "__main__.copy_kernel" in json.loads(tables[0].read_text())["kernels"]

    second, _ = _run(tmp_path, FIREPFN_KERNEL_CACHE=str(cache), FIREPFN_AUTOTUNE="table")
    assert second["misses"] == 0 and second["cache_hits"] == 1

    off, _ = _run(tmp_path, FIREPFN_KERNEL_CACHE="off", FIREPFN_AUTOTUNE="table")
    assert off["misses"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_strict_mode_raises_on_miss(tmp_path):
    stats, stderr = _run(tmp_path, FIREPFN_KERNEL_CACHE="off", FIREPFN_AUTOTUNE="strict")
    assert stats is None and "KernelConfigMissing" in stderr


def test_warmup_coverage_marker(fake_gpu, monkeypatch):
    sig = ka.warmup_signature(arch="sm_00", rows=[2048])
    assert not ka.warmup_covered(sig)
    ka._store_user(KERNEL, "(1,)", {"BLOCK": 64})
    ka.mark_warmup_covered(sig)
    assert ka.warmup_covered(sig)
    assert not ka.warmup_covered(ka.warmup_signature(arch="sm_00", rows=[4096]))
    data = json.loads((fake_gpu / "cache" / "sm_00.json").read_text())
    assert data["kernels"][KERNEL] == {"(1,)": {"BLOCK": 64}}       # kept when marking
    monkeypatch.setattr(ka, "_MODE", "runtime")
    assert not ka.warmup_covered(sig)


def test_sweep_buckets_cover_the_largest_context_build(monkeypatch):
    from firepfn.model import kernel_sweep as ks
    assert ks._nb_buckets(1) == [1]
    assert ks._nb_buckets(ks.TOKENS_PER_NB + 1) == [1, 2]
    monkeypatch.delenv("FIREPFN_MEMBER_BATCH_ROWS", raising=False)
    monkeypatch.delenv("FIREPFN_INFER_SEG_ROWS", raising=False)
    assert ks.max_context_build_rows() == 262144
    assert ks._nb_buckets(16 * 262144) == [1, 2, 4, 8, 16, 32, 64]


def test_sweep_needed(fake_gpu, monkeypatch):
    from firepfn import FirePFNClassifier
    from firepfn.model import kernel_sweep as ks
    monkeypatch.setattr(ks, "_done", set())
    clf = FirePFNClassifier()
    assert not ks.needed(clf, "cpu")
    assert ks.needed(clf, "cuda")                       # no shipped table for sm_00
    ka.mark_warmup_covered(ks.signature(clf.precision))
    assert not ks.needed(clf, "cuda")                   # the machine's table is covered
    assert ks.needed(FirePFNClassifier(precision="fp32"), "cuda")
    monkeypatch.setenv("FIREPFN_KERNEL_SWEEP", "0")
    assert not ks.needed(FirePFNClassifier(precision="fp32"), "cuda")
    monkeypatch.setenv("FIREPFN_KERNEL_SWEEP", "auto")
    ka.TABLE_DIR.mkdir()
    (ka.TABLE_DIR / "sm_00.json").write_text('{"kernels": {}}')
    assert not ks.needed(FirePFNClassifier(precision="fp32"), "cuda")   # shipped table
    monkeypatch.setattr(ka, "_MODE", "strict")
    monkeypatch.setenv("FIREPFN_KERNEL_SWEEP", "1")
    assert not ks.needed(FirePFNClassifier(precision="fp32"), "cuda")


WARMUP_THEN_FIT = textwrap.dedent('''
    import json, numpy as np
    from firepfn import FirePFNClassifier
    from firepfn.model import kernel_autotune as ka
    report = FirePFNClassifier().warmup(force=True)
    after = ka.stats()["misses"]
    rng = np.random.default_rng(1)
    for n, d, ne in ((3000, 17, 2), (20000, 60, 1), (70000, 9, 2), (5000, 5, 8)):
        X = rng.standard_normal((n + 777, d)).astype("float32")
        FirePFNClassifier(n_estimators=ne).fit(X[:n], (X[:n, 1] > 0).astype(int)).predict_proba(X[n:])
    print("STATS " + json.dumps({**report["sweep"], "fit_misses": ka.stats()["misses"] - after}))
''')


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_sweep_covers_later_fits(tmp_path):
    import os
    (tmp_path / "w.py").write_text(WARMUP_THEN_FIT)
    p = subprocess.run([sys.executable, "-W", "ignore", str(tmp_path / "w.py")], cwd=tmp_path,
                       env={**os.environ, "FIREPFN_AUTOTUNE": "runtime"},   # tables ignored
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    out = json.loads(next(ln for ln in p.stdout.splitlines() if ln.startswith("STATS "))[6:])
    assert out["autotuned"] > 0 and out["fit_misses"] == 0, out
