# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Load FirePFN checkpoints.

Two formats are accepted:

* release checkpoints: ``{"format": "firepfn-v1", "config": {...}, "meta": {...},
  "state_dict": {...}}`` -- plain tensors, the complete model config and string metadata, loaded
  with ``weights_only=True``;
* training checkpoints: ``{"model_state_dict": ..., "config": ..., "optimizer": ...}`` as written
  by the training script. Their config may hold Python callables, so they are unpickled in full
  (``weights_only=False``): only load training checkpoints you trust.
"""
from __future__ import annotations

import contextlib
import hashlib
import os

import torch
from torch import nn

from firepfn import __version__
from firepfn.model import FirePFN

RELEASE_FORMAT = "firepfn-v1"

# Released weights on the Hugging Face Hub (used when no model_path is given).
HF_REPO_ID = "LUHAI/FirePFN"
HF_FILENAME = "fire-pfn.ckpt"
HF_REVISION = "30bb0e95b0b1eb19ba7b746b0951c6f0933be7b6"  # Hub commit of the release upload
# Released regression weights (FirePFNRegressor), same Hub repo.
HF_REGRESSOR_FILENAME = "fire-pfn-regressor.ckpt"
HF_REGRESSOR_REVISION = "54d50e3b7b3ac57cd9f4931b6035444342b37f7b"  # Hub commit of the regressor upload


def default_model_path() -> str:
    """Local path of the released checkpoint, downloaded from the Hugging Face Hub on first use
    (cached by huggingface_hub). ``FIREPFN_MODEL_PATH`` overrides it with a local file."""
    local = os.environ.get("FIREPFN_MODEL_PATH")
    if local:
        return local
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME, revision=HF_REVISION)


def default_regressor_path() -> str:
    """Local path of the released regression checkpoint (Hugging Face Hub, cached);
    ``FIREPFN_REGRESSOR_MODEL_PATH`` overrides it with a local file."""
    local = os.environ.get("FIREPFN_REGRESSOR_MODEL_PATH")
    if local:
        return local
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=HF_REPO_ID, filename=HF_REGRESSOR_FILENAME, revision=HF_REGRESSOR_REVISION)


def _read(path: str) -> tuple[dict, dict, dict]:
    """-> (config, state_dict, meta) of a release or training checkpoint."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("format") == RELEASE_FORMAT:
        return dict(ckpt["config"]), ckpt["state_dict"], dict(ckpt.get("meta", {}))
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
             for k, v in ckpt["model_state_dict"].items() if not k.startswith("criterion.")}
    config = dict(ckpt["config"])
    if config.get("regression_head") == "quantiles":
        # research regression runs keep the (frozen, unused) classification modules
        state = {k: v for k, v in state.items() if not k.startswith(FirePFN.CLASSIFICATION_ONLY_PREFIXES)}
    return config, state, {}


@contextlib.contextmanager
def _skip_init():
    """No-op ``torch.nn.init`` while building a model whose tensors are all replaced by the
    checkpoint's (or re-initialised by ``init_nonpersistent_buffers``)."""
    names = [n for n in dir(nn.init)
             if n.endswith("_") and not n.startswith("_") and callable(getattr(nn.init, n))]
    saved = {n: getattr(nn.init, n) for n in names}
    for n in names:
        setattr(nn.init, n, lambda tensor, *args, **kwargs: tensor)
    try:
        yield
    finally:
        for n, fn in saved.items():
            setattr(nn.init, n, fn)


def load_model(path: str, device: str = "cpu") -> tuple[FirePFN, dict]:
    """-> (model in eval mode on `device`, complete model config)."""
    config, state, _ = _read(path)
    # The random initialisation in from_config (~0.16 s for 56M parameters) would be overwritten:
    # build with torch.nn.init skipped (parameters are allocated, not filled) and take the
    # checkpoint's tensors (assign=True). Built on the CPU, not the meta device: Python-level
    # arithmetic on meta tensors runs through torch._refs, which imports all of torch._dynamo
    # (~0.7 s of every fresh process).
    with _skip_init():
        model = FirePFN.from_config(config)
    model.load_state_dict(state, strict=True, assign=True)    # every parameter / persistent buffer
    left = []
    for name, module in model.named_modules():   # buffers that checkpoints do not store
        if hasattr(module, "init_nonpersistent_buffers"):
            module.init_nonpersistent_buffers()
        elif module._non_persistent_buffers_set:
            left += [f"{name}.{b}" for b in module._non_persistent_buffers_set]
    if left:
        raise RuntimeError(f"not in the checkpoint and not re-initialised: {left}")
    model.to(device).eval()
    return model, FirePFN.resolve_config(config)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def export_release_checkpoint(src: str, dst: str, meta: dict | None = None) -> dict:
    """Training checkpoint -> release checkpoint: model weights, the complete model config and
    string metadata only (no optimizer state, no training config), loadable with
    ``weights_only=True``. The written file is read back and compared tensor by tensor.

    Returns the metadata written, plus the file's sha256.
    """
    config, state, _ = _read(src)
    model = FirePFN.from_config(config)
    model.load_state_dict(state, strict=True)                   # validate before writing
    cfg = FirePFN.resolve_config(config)
    # Keys in the order of the model's own state dict; frozen Kumo encoder included.
    state = {k: state[k].detach().clone().contiguous() for k in model.state_dict()}
    meta = {str(k): str(v) for k, v in (meta or {}).items()}
    meta.setdefault("firepfn_version", __version__)
    meta.setdefault("n_parameters", str(sum(v.numel() for v in state.values())))
    torch.save({"format": RELEASE_FORMAT, "config": cfg, "meta": meta, "state_dict": state}, dst)

    ckpt = torch.load(dst, map_location="cpu", weights_only=True)
    assert ckpt["format"] == RELEASE_FORMAT and ckpt["config"] == cfg and ckpt["meta"] == meta
    assert list(ckpt["state_dict"]) == list(state), "state_dict keys changed on reload"
    for k, v in state.items():
        w = ckpt["state_dict"][k]
        assert w.dtype == v.dtype and w.shape == v.shape and torch.equal(w, v), f"tensor {k} differs"
    FirePFN.from_config(ckpt["config"]).load_state_dict(ckpt["state_dict"], strict=True)
    return {**meta, "sha256": _sha256(dst)}
