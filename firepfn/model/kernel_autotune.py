# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Shipped Triton launch configurations instead of autotuning at runtime.

The vendored kernels (firepfn/_vendor) were decorated with ``@triton.autotune``: on the first
call with a new key, Triton benchmarks every candidate configuration (num_warps, num_stages,
block sizes, ...) and keeps the fastest. Triton does not keep these results across processes,
so every fresh process paid several seconds (up to ~30 s with a cold compile cache) before the
first prediction, although the choice only depends on the GPU, the kernel and its key -- for a
given model, a handful of keys.

``autotune`` takes the same arguments as ``triton.autotune`` and returns an Autotuner that
first looks the key up in the table of the current GPU architecture,
``firepfn/model/kernel_configs/<sm_XY>.json``:

* hit  -> that configuration is used directly (no benchmarking);
* miss -> Triton's usual autotuning (the result is kept for the process, as before).

Environment:

* ``FIREPFN_AUTOTUNE=runtime`` ignores the table (upstream behaviour).
* ``FIREPFN_AUTOTUNE_RECORD=<path.json>`` writes every configuration used in this process
  (table hits and autotuned misses) to <path> at exit, merged with what is there already.
  ``python -m firepfn.model.kernel_autotune tune`` runs a sweep of context sizes with it and
  updates the shipped table of the current GPU.

Only configurations that are among the kernel's own candidates are taken from the table, so a
table can make a kernel slower on another GPU of the same architecture but never invalid.
"""
from __future__ import annotations

import atexit
import json
import os
import threading
from pathlib import Path

from triton.runtime.autotuner import Autotuner, Config
from triton.runtime.jit import JITFunction

TABLE_DIR = Path(__file__).with_name("kernel_configs")
_lock = threading.Lock()
_tables: dict[str, dict] = {}          # arch -> {kernel: {key: config}}
_recorded: dict[str, dict] = {}        # kernel -> {key: config}
_stats = {"hits": 0, "misses": 0}


def _arch() -> str:
    import torch
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}"


def _table(arch: str) -> dict:
    with _lock:
        if arch not in _tables:
            path = TABLE_DIR / f"{arch}.json"
            _tables[arch] = json.loads(path.read_text())["kernels"] if path.exists() else {}
        return _tables[arch]


def _config_dict(cfg: Config) -> dict:
    d = {k: v for k, v in cfg.all_kwargs().items() if k != "ir_override"}
    return json.loads(json.dumps(d))     # plain JSON types


def _kernel_id(fn) -> str:
    while not isinstance(fn, JITFunction):
        fn = fn.fn
    return f"{fn.fn.__module__}.{fn.fn.__qualname__}"


class TableAutotuner(Autotuner):
    def run(self, *args, **kwargs):
        if len(self.configs) > 1:
            all_args = {**dict(zip(self.arg_names, args)), **kwargs}
            _args = {k: v for k, v in all_args.items() if k in self.arg_names}
            key = [_args[k] for k in self.keys if k in _args]
            key += [str(a.dtype) for a in _args.values() if hasattr(a, "dtype")]
            key = tuple(key)              # exactly as Autotuner.run computes it
            if key not in self.cache:
                cfg = self._lookup(key)
                if cfg is not None:
                    self.cache[key] = cfg
                    _stats["hits"] += 1
                else:
                    _stats["misses"] += 1
            out = super().run(*args, **kwargs)
            if _RECORD and key in self.cache:
                with _lock:
                    _recorded.setdefault(_kernel_id(self.fn), {})[repr(key)] = \
                        _config_dict(self.cache[key])
            return out
        return super().run(*args, **kwargs)

    def _lookup(self, key):
        if _MODE == "runtime":
            return None
        entry = _table(_arch()).get(_kernel_id(self.fn), {}).get(repr(key))
        if entry is None:
            return None
        for cfg in self.configs:          # only the kernel's own candidates
            if _config_dict(cfg) == entry:
                return cfg
        return None


def autotune(configs, key, prune_configs_by=None, reset_to_zero=None, restore_value=None,
             pre_hook=None, post_hook=None, warmup=None, rep=None, use_cuda_graph=False,
             do_bench=None, cache_results=False):
    """Drop-in for ``triton.autotune`` (same signature, Triton 3.x)."""
    def decorator(fn):
        return TableAutotuner(fn, fn.arg_names, configs, key, reset_to_zero, restore_value,
                              pre_hook=pre_hook, post_hook=post_hook,
                              prune_configs_by=prune_configs_by, warmup=warmup, rep=rep,
                              use_cuda_graph=use_cuda_graph, do_bench=do_bench,
                              cache_results=cache_results)
    return decorator


def stats() -> dict:
    """Table hits and misses (= autotuned keys) so far in this process."""
    return dict(_stats)


# ---------------------------------------------------------------------------------------------- #
#  Recording and the tuning sweep
# ---------------------------------------------------------------------------------------------- #

_MODE = os.environ.get("FIREPFN_AUTOTUNE", "table")
_RECORD = os.environ.get("FIREPFN_AUTOTUNE_RECORD")


def _write_record():
    if not _recorded:
        return
    import torch
    import triton
    path = Path(_RECORD)
    data = json.loads(path.read_text()) if path.exists() else {"kernels": {}}
    for kernel, entries in _recorded.items():
        data["kernels"].setdefault(kernel, {}).update(entries)
    data.update({"arch": _arch(), "device": torch.cuda.get_device_name(),
                 "triton": triton.__version__})
    data["kernels"] = {k: dict(sorted(v.items())) for k, v in sorted(data["kernels"].items())}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")


if _RECORD:
    atexit.register(_write_record)


# Doubling row counts: fla's norm kernels key on NB = cdiv(rows, 2048), bucketed to powers of two
# (fla_autotune.py), so each doubling reaches the next bucket.
SWEEP_ROWS = (64, 512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
SWEEP_FEATURES = (4, 32, 200)
SWEEP_CLASSES = (2, 7)


def _sweep_one(n_rows, n_features, n_classes, path):
    """One fit + predict in a fresh process with recording on and the table ignored."""
    import subprocess
    import sys
    code = (
        "import numpy as np\n"
        "from firepfn import FirePFNClassifier\n"
        f"rng = np.random.default_rng(0); n = {n_rows}\n"
        f"X = rng.normal(size=(n + 256, {n_features})).astype('float32')\n"
        f"y = rng.integers(0, {n_classes}, n + 256)\n"
        "FirePFNClassifier().fit(X[:n], y[:n]).predict_proba(X[n:])\n")
    env = {**os.environ, "FIREPFN_AUTOTUNE": "runtime", "FIREPFN_AUTOTUNE_RECORD": str(path)}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Tune the vendored kernels for this GPU and "
                                             "update the shipped table.")
    ap.add_argument("cmd", choices=["tune"])
    ap.add_argument("--rows", type=int, nargs="+", default=list(SWEEP_ROWS))
    ap.add_argument("--features", type=int, nargs="+", default=list(SWEEP_FEATURES))
    ap.add_argument("--classes", type=int, nargs="+", default=list(SWEEP_CLASSES))
    ap.add_argument("--output", type=Path, default=None,
                    help="table to update (default: the shipped table of this GPU)")
    args = ap.parse_args(argv)
    path = args.output or TABLE_DIR / f"{_arch()}.json"
    for n in args.rows:
        for d in args.features:
            for k in args.classes:
                print(f"tuning: {n} rows, {d} features, {k} classes", flush=True)
                _sweep_one(n, d, k, path)
    data = json.loads(path.read_text())
    print(f"{path}: {sum(len(v) for v in data['kernels'].values())} keys, "
          f"{len(data['kernels'])} kernels")


if __name__ == "__main__":
    main()
