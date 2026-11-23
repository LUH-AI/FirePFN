# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FIRE-PFN authors.
"""FIRE-PFN training loop (single GPU or DDP via torchrun).

Every optimizer step accumulates ``aggregate_k_gradients`` micro-steps; each micro-step is one
batch of synthetic tables from the prior (with the context-bucket schedule: one bucket). Loss per
micro-step: cross-entropy (label smoothing) on the query rows, averaged over rows and then over
tables, plus the linear-attention S-norm penalty, scaled by the micro-step's share of the step.
Gradients are clipped per backbone mixer kind with an adaptive threshold; the learning rate follows
a per-epoch warmup + cosine schedule.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import random
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from firepfn.model import FIREPFN
from firepfn.train.optim import (AdaptiveClipThreshold, clip_grad_norm_per_group, cosine_schedule_with_warmup,
                                 make_optimizer, s_norm_penalty)
from firepfn.train.prior import build_prior_dataset, build_prior_loader, to_micro_batch
from firepfn.train.schedule import BucketedTabICLStream, CtxBucketSchedule

CHECKPOINT_FORMAT = "firepfn-train-v1"


def _init_distributed():
    if "LOCAL_RANK" not in os.environ:
        return False, 0, 1, torch.device("cuda", 0)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.distributed.init_process_group(
        backend="nccl", init_method="env://", device_id=device,
        # a slow prior draw on one rank must not trip the NCCL watchdog
        timeout=datetime.timedelta(seconds=int(os.environ.get("FIREPFN_NCCL_TIMEOUT_S", 600))))
    return True, torch.distributed.get_rank(), torch.distributed.get_world_size(), device


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _load_kumo(model: FIREPFN, spec):
    """spec: local path, or (hf_repo, filename, revision)."""
    if isinstance(spec, (list, tuple)):
        from huggingface_hub import hf_hub_download
        repo, filename, revision = spec
        spec = hf_hub_download(repo_id=repo, filename=filename, revision=revision)
    model.load_kumo_pretrained(spec)


def _json_config(cfg: dict) -> dict:
    return json.loads(json.dumps(cfg, default=str))


def save_checkpoint(path, model, optimizer, scheduler, clip, epoch, cfg):
    tmp = path + ".tmp"
    torch.save({"format": CHECKPOINT_FORMAT, "model_state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "clip": clip.state_dict(), "epoch": epoch, "config": _json_config(cfg)}, tmp)
    os.replace(tmp, path)


def train(cfg: dict, out_dir: str, init_checkpoint: str | None = None, resume: str | None = None,
          seed: int = 0, use_wandb: bool = False, run_name: str = "firepfn"):
    """Train FIRE-PFN.

    init_checkpoint: start from these model weights (any FIRE-PFN / research checkpoint) with a
        fresh optimizer and the schedule at epoch 0 (stage 2 starts from the stage-1 model).
    resume: continue an interrupted run of this loop (model, optimizer, scheduler, epoch).
    """
    is_dist, rank, world, device = _init_distributed()
    _seed_everything(seed * 1000 + rank)        # every rank draws its own tables
    os.makedirs(out_dir, exist_ok=True)
    from firepfn.model.fla_autotune import patch as _patch_fla
    _patch_fla()

    # ------------------------------------------------------------------ model / optimizer
    start_epoch = 0
    resume_ckpt = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    if resume_ckpt is not None:
        model = FIREPFN.from_config(resume_ckpt["config"])
        model.load_state_dict(resume_ckpt["model_state_dict"], strict=True)
        start_epoch = int(resume_ckpt["epoch"])
    elif init_checkpoint:
        from firepfn.loading import _read
        init_cfg, state, _ = _read(init_checkpoint)
        model = FIREPFN.from_config(init_cfg)
        model.load_state_dict(state, strict=True)
    else:
        model = FIREPFN.from_config(cfg)
        if cfg.get("kumo_pretrained"):
            _load_kumo(model, cfg["kumo_pretrained"])
    model.to(device)
    model.train()
    optimizer = make_optimizer(model, lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                               cross_attn_wd=cfg["cross_attn_wd"], linattn_qk_wd=cfg["linattn_qk_wd"])
    scheduler = cosine_schedule_with_warmup(optimizer, cfg["warmup_epochs"], cfg["schedule_epochs"])
    clip = AdaptiveClipThreshold(cfg["grad_clip_floor"], cfg["grad_clip_max"],
                                 cfg["grad_clip_ema_decay"], cfg["grad_clip_ema_mult"])
    if resume_ckpt is not None:
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        scheduler.load_state_dict(resume_ckpt["scheduler"])
        clip.load_state_dict(resume_ckpt["clip"])
        del resume_ckpt
    net = DDP(model, device_ids=[device.index], bucket_cap_mb=400) if is_dist else model
    if rank == 0:
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"FIRE-PFN: {n_all / 1e6:.1f}M parameters ({n_train / 1e6:.1f}M trained), "
              f"{world} GPU(s), epochs {start_epoch + 1}..{cfg['epochs']}", flush=True)

    # ------------------------------------------------------------------ data
    k = cfg["aggregate_k_gradients"]
    steps_per_epoch = cfg["num_steps"]          # optimizer steps
    schedule = None
    if cfg.get("ctx_bucket_schedule"):
        schedule = CtxBucketSchedule(**cfg["ctx_bucket_schedule"])
        if schedule.k != k:
            raise ValueError(f"the bucket schedule has {schedule.k} micro-steps per step; "
                             f"aggregate_k_gradients must equal that, got {k}")
        stream = BucketedTabICLStream(build_prior_dataset(cfg), schedule, start_step=start_epoch * steps_per_epoch)
        workers = cfg["tabicl_n_jobs"]
        batches = iter(torch.utils.data.DataLoader(
            stream, batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None,
            persistent_workers=workers > 0, pin_memory=True))
        if rank == 0:
            print(schedule.describe(), flush=True)
    else:
        batches = iter(build_prior_loader(cfg))
    n_out = cfg["max_num_classes"]

    wandb_run = None
    if use_wandb and rank == 0:
        import wandb
        wandb_run = wandb.init(project="fire-pfn", name=run_name, config=_json_config(cfg))

    # ------------------------------------------------------------------ epochs
    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
        t0 = time.time()
        net.train()
        loss_sum, loss_n, gn_sum, gn_max, skipped = 0.0, 0, 0.0, 0.0, 0
        for _ in range(steps_per_epoch):
            plan = schedule.plan(step) if schedule is not None else None
            for j in range(k):
                sync = j == k - 1
                x, y, n_ctx = to_micro_batch(next(batches), cfg["num_features"],
                                             cfg["normalize_by_used_features"])
                if plan is not None and n_ctx != plan[j].ctx:
                    raise RuntimeError(f"prior stream out of step with the schedule ({n_ctx} != {plan[j].ctx})")
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                scale = plan[j].weight / schedule.n_buckets if plan is not None else 1.0 / k
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["bf16"]):
                    logits = net(x, y, n_ctx)                                   # (Q, B, n_out)
                    target = y[n_ctx:].long()
                    losses = F.cross_entropy(logits.reshape(-1, n_out), target.flatten(), reduction="none",
                                             label_smoothing=cfg["loss_label_smoothing"]).view(target.shape)
                    per_table = losses.mean(0)
                    ok = ~torch.isnan(per_table)
                    loss = torch.where(ok, per_table, 0.0).sum() / ok.sum()
                    if cfg["s_norm_penalty_coef"] > 0:
                        pen = s_norm_penalty(model, cfg["s_norm_penalty_mult"])
                        if pen is not None:
                            loss = loss + cfg["s_norm_penalty_coef"] * pen
                    loss = loss * scale
                finite = bool(torch.isfinite(loss))
                if is_dist and sync:   # all ranks must agree on the step's last micro-step
                    flag = torch.tensor(int(finite), device=device)
                    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
                    finite = bool(flag.item())
                with (net.no_sync() if is_dist and not sync else nullcontext()):
                    (loss if finite else torch.nan_to_num(loss) * 0.0).backward()
                if finite:
                    loss_sum += float(losses.mean())
                    loss_n += 1
            # ---- optimizer step
            norms = clip_grad_norm_per_group(model, clip.value())
            grad_norm = float(torch.stack(list(norms.values())).max()) if norms else 0.0
            if math.isfinite(grad_norm):
                optimizer.step()
                clip.update(grad_norm)
                gn_sum += grad_norm
                gn_max = max(gn_max, grad_norm)
            else:
                skipped += 1
            optimizer.zero_grad()
            step += 1

        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        if rank == 0:
            done = steps_per_epoch - skipped
            msg = {"epoch": epoch, "loss": loss_sum / max(loss_n, 1), "lr": lr,
                   "grad_norm": gn_sum / max(done, 1), "grad_norm_max": gn_max,
                   "skipped_steps": skipped, "time_s": time.time() - t0}
            print(" | ".join(f"{k_}: {v:.4g}" if isinstance(v, float) else f"{k_}: {v}" for k_, v in msg.items()),
                  flush=True)
            if wandb_run is not None:
                wandb_run.log(msg, step=epoch)
            if epoch % cfg["save_every_n_epochs"] == 0 or epoch == cfg["epochs"]:
                path = os.path.join(out_dir, f"{run_name}_epoch{epoch}.ckpt")
                save_checkpoint(path, model, optimizer, scheduler, clip, epoch, cfg)
                save_checkpoint(os.path.join(out_dir, f"{run_name}_last.ckpt"), model, optimizer, scheduler,
                                clip, epoch, cfg)
                print(f"saved {path}", flush=True)

    if wandb_run is not None:
        wandb_run.finish()
    if is_dist:
        torch.distributed.destroy_process_group()
    return model
