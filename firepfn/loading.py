# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""Load FIRE-PFN checkpoints.

Two formats are accepted:

* release checkpoints: ``{"format": "firepfn-v1", "config": {...}, "meta": {...},
  "state_dict": {...}}`` -- plain tensors, the complete model config and string metadata, loaded
  with ``weights_only=True``;
* training checkpoints: ``{"model_state_dict": ..., "config": ..., "optimizer": ...}`` as written
  by the training script. Their config may hold Python callables, so they are unpickled in full
  (``weights_only=False``): only load training checkpoints you trust.
"""
from __future__ import annotations

import hashlib

import torch

from firepfn import __version__
from firepfn.model import FIREPFN

RELEASE_FORMAT = "firepfn-v1"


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
    return dict(ckpt["config"]), state, {}


def load_model(path: str, device: str = "cpu") -> tuple[FIREPFN, dict]:
    """-> (model in eval mode on `device`, complete model config)."""
    config, state, _ = _read(path)
    model = FIREPFN.from_config(config)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, FIREPFN.resolve_config(config)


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
    model = FIREPFN.from_config(config)
    model.load_state_dict(state, strict=True)                   # validate before writing
    cfg = FIREPFN.resolve_config(config)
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
    FIREPFN.from_config(ckpt["config"]).load_state_dict(ckpt["state_dict"], strict=True)
    return {**meta, "sha256": _sha256(dst)}
