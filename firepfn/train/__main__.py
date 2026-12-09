# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Train FirePFN.

    # stage 1 (from scratch), 4 GPUs
    torchrun --nproc_per_node=4 -m firepfn.train --config stage1 --out runs/stage1
    # stage 2, 8 GPUs, from the final stage-1 model
    torchrun --nproc_per_node=8 -m firepfn.train --config stage2 --out runs/stage2 \\
        --init runs/stage1/stage1_epoch1000.ckpt
    # two more stage-2 lr cycles, each from the previous cycle's final model (released: cyc3 e250)
    torchrun --nproc_per_node=8 -m firepfn.train --config stage2_cyc2 --out runs/stage2_cyc2 \\
        --init runs/stage2/stage2_epoch250.ckpt
    torchrun --nproc_per_node=8 -m firepfn.train --config stage2_cyc3 --out runs/stage2_cyc3 \\
        --init runs/stage2_cyc2/stage2_cyc2_epoch250.ckpt

    # regressor: stage 1 from scratch (Kumo-Tabular large regressor encoder), 8 GPUs; stage 2 on the
    # context buckets, 8 GPUs; stage 3 = stage 2's final model cut to its first 6 blocks, 4 GPUs
    torchrun --nproc_per_node=8 -m firepfn.train --config reg_stage1 --out runs/reg_stage1
    torchrun --nproc_per_node=8 -m firepfn.train --config reg_stage2 --out runs/reg_stage2 \\
        --init runs/reg_stage1/reg_stage1_epoch5000.ckpt
    torchrun --nproc_per_node=4 -m firepfn.train --config reg_stage3 --out runs/reg_stage3 \\
        --init runs/reg_stage2/reg_stage2_epoch500.ckpt

Override single config values with --set key=value (JSON values), e.g. --set epochs=10.
"""
import argparse
import copy
import json

from firepfn.train.configs import CONFIGS
from firepfn.train.loop import train


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m firepfn.train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=sorted(CONFIGS), required=True)
    ap.add_argument("--out", required=True, help="output directory for checkpoints")
    ap.add_argument("--init", default=None, help="initial model weights (stage 2: the stage-1 model)")
    ap.add_argument("--resume", default=None, help="checkpoint of this training loop to continue from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="run name (checkpoint prefix, wandb run name)")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases (project fire-pfn)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value (VALUE parsed as JSON, else as a string)")
    args = ap.parse_args(argv)

    cfg = copy.deepcopy(CONFIGS[args.config])
    for kv in args.set:
        key, _, value = kv.partition("=")
        if key not in cfg:
            ap.error(f"unknown config key {key!r}")
        try:
            cfg[key] = json.loads(value)
        except json.JSONDecodeError:
            cfg[key] = value
    if args.config.startswith(("stage2", "reg_stage2", "reg_stage3")) and not (args.init or args.resume):
        ap.error(f"{args.config} starts from the previous model (the previous stage or stage-2 "
                 "cycle): pass --init <checkpoint>")
    train(cfg, args.out, init_checkpoint=args.init, resume=args.resume, seed=args.seed,
          use_wandb=args.wandb, run_name=args.name or args.config)


if __name__ == "__main__":
    main()
