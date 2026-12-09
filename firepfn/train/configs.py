# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Training configurations of FirePFN.

FirePFN is trained in two stages, the second in three cosine lr cycles:

``stage1`` (research run hydrapfn7_124_kumo_large): from scratch, the Kumo-Tabular large encoder
    loaded from nvidia/Kumo-Tabular and frozen; 2048-row tables with 200..1024 context rows, up to
    200 features; 1000 epochs, 4 GPUs.
``stage2`` (research run hydrapfn7_131_124_ctx100): continued from the final stage-1 model on the
    context-bucket schedule (256 .. 32768 context rows per table), up to 100 features; 250-epoch
    cosine cycle, peak lr 1e-4, 8 GPUs.
``stage2_cyc2`` (hydrapfn7_133_131_ctx100_cyc2b) and ``stage2_cyc3`` (hydrapfn7_135_133_ctx100_cyc3):
    two more 250-epoch cycles of stage 2 at peak lr 5e-5, each from the previous cycle's final model
    (``--init``) with its own context-bucket seed. The released FirePFN checkpoint is the final
    model of ``stage2_cyc3`` (epoch 250).

The FirePFN regressor (``regression_head="quantiles"``) is trained in three stages behind the
frozen Kumo-Tabular large *regressor* encoder, on the same prior with continuous targets
(``tabicl_regression``):

``reg_stage1`` (research run hydrapfn7_138_kumo_large_reg_ssm12): from scratch, 12 SSM blocks,
    2048-row tables with exactly 1024 context rows, up to 100 features; 5000-epoch cosine (the
    research run was stopped at epoch 4911; stage 2 started from its epoch-4910 model), 8 GPUs.
``reg_stage2`` (hydrapfn7_141_138_ctx_reg): continued from stage 1 on the context-bucket schedule
    (as ``stage2``); 500-epoch cosine, peak lr 1e-4, 8 GPUs. (The research run used 4 GPUs with the
    same global batch: ``--set 'ctx_bucket_schedule={"seed": 141, "tables": [256, 128, 64, 32, 16,
    8, 4, 2], "splits": [2, 2, 2, 2, 2, 2, 2, 2]}' --set aggregate_k_gradients=16
    --set batch_size=64``.)
``reg_stage3`` (hydrapfn7_145_141_6blk): the final stage-2 model truncated to its first 6 SSM
    blocks (``--init`` with a deeper checkpoint keeps the first blocks), then 250 epochs on the
    bucket schedule, 20 warmup epochs. Run on 4 GPUs (global batch half of stage 2's). The released
    regression checkpoint is its final model.

Batch sizes are per GPU (each rank draws its own tables); "epoch" = num_steps optimizer steps.
"""
import copy

MODEL = {
    "emsize": 1024,
    "nhid_factor": 2,
    "max_num_classes": 10,
    "num_heads": 4,
    "layer_pattern": ["ssm", "ssm", "attn", "ssm", "deltanet", "attn"],
    "ssm_config": {"rope_fraction": 0.0, "d_state": 64, "expand": 2},
    "col_max_classes": 10,
    "col_num_cls": 4,
    "kumo_num_blocks": 6,
    "kumo_num_heads": 4,
    "kumo_num_inds": 256,
    "kumo_group_size": 3,
    "kumo_num_frequencies": 32,
    "kumo_categorical": True,
    "kumo_row_gate_hidden": 64,
    "kumo_frozen": True,
    "kumo_input_norm": True,
    "cross_attn_len_temp": True,
    "center_logits": True,
}

STAGE1 = {
    **MODEL,
    # pretrained encoder (Hugging Face repo, file, revision) -- loaded only when training from scratch
    "kumo_pretrained": ("nvidia/Kumo-Tabular", "large/classifier.pt", "v1.0.1"),
    "num_features": 200,
    # optimisation
    "epochs": 1000,
    "schedule_epochs": 1000,
    "warmup_epochs": 200,
    "lr": 1e-4,
    "weight_decay": 0.02,
    "cross_attn_wd": 0.2,
    "linattn_qk_wd": 0.2,
    "loss_label_smoothing": 0.01,
    "s_norm_penalty_coef": 0.01,
    "s_norm_penalty_mult": 3.0,
    "grad_clip_floor": 0.3,
    "grad_clip_max": 1.0,
    "grad_clip_ema_decay": 0.98,
    "grad_clip_ema_mult": 3.0,
    "bf16": True,
    "num_steps": 32,               # optimizer steps per epoch
    "aggregate_k_gradients": 1,    # micro-steps per optimizer step
    "batch_size": 32,              # tables per optimizer step and GPU
    "save_every_n_epochs": 10,
    # data: TabICLv2 graph_scm prior
    "normalize_by_used_features": True,
    "bptt": 2048,                  # rows per table
    "tabicl_min_train_size": 200,
    "tabicl_max_train_size": 1025,
    "tabicl_min_features": 1,
    "tabicl_max_features": 200,
    "tabicl_batch_size_per_gp": 8,
    "tabicl_prior_type": "graph_scm",
    "tabicl_graph_noise": False,
    "tabicl_filter_unpredictable_graphs": True,
    "tabicl_filter_unpredictable_datasets": True,
    "tabicl_allow_act_warping": False,
    "tabicl_min_n_nodes": 2,
    "tabicl_max_n_nodes": 32,
    "tabicl_cauchy_dag_offset": 0.0,
    "tabicl_n_jobs": 4,            # prior DataLoader workers per GPU
    "ctx_bucket_schedule": None,
}

STAGE2 = copy.deepcopy(STAGE1)
STAGE2.update({
    "kumo_pretrained": None,       # the encoder comes with the stage-1 checkpoint
    "num_features": 100,
    "tabicl_max_features": 100,
    "epochs": 250,
    "schedule_epochs": 250,
    "warmup_epochs": 5,
    "lr": 1e-4,
    # one micro-step per context bucket: 128 tables x 256 rows ... 1 table x 32768 rows (+ 25% queries)
    "ctx_bucket_schedule": {"seed": 131},
    "aggregate_k_gradients": 8,
    "bptt": 10240,
    "tabicl_min_train_size": 200,
    "tabicl_max_train_size": 8193,
    "tabicl_batch_size_per_gp": 4,
})

# Further stage-2 cycles (lr 5e-5 peak, otherwise unchanged), started from the previous cycle's final model.
STAGE2_CYC2 = copy.deepcopy(STAGE2)
STAGE2_CYC2.update({"lr": 5e-5, "ctx_bucket_schedule": {"seed": 133}})
STAGE2_CYC3 = copy.deepcopy(STAGE2)
STAGE2_CYC3.update({"lr": 5e-5, "ctx_bucket_schedule": {"seed": 135}})

# ---------------------------------------------------------------------- regression
REGRESSION = {
    "regression_head": "quantiles",
    "reg_head_hidden": 256,
    "tabicl_regression": True,     # continuous prior targets (no class assignment)
    "reg_loss_zmax": 100.0,        # tables with a query |z| above this are masked out of the loss
}

REG_STAGE1 = copy.deepcopy(STAGE1)
REG_STAGE1.update({
    **REGRESSION,
    "layer_pattern": ["ssm"] * 12,
    "kumo_pretrained": ("nvidia/Kumo-Tabular", "large/regressor.pt", "v1.0.1"),
    "num_features": 100,
    "tabicl_max_features": 100,
    "epochs": 5000,
    "schedule_epochs": 5000,
    "warmup_epochs": 200,
    # every table: exactly 1024 context rows + 1024 query rows
    "tabicl_min_train_size": 1024,
    "tabicl_max_train_size": 1025,
})

REG_STAGE2 = copy.deepcopy(STAGE2)
REG_STAGE2.update({
    **REGRESSION,
    "layer_pattern": ["ssm"] * 12,
    "epochs": 500,
    "schedule_epochs": 500,
    "ctx_bucket_schedule": {"seed": 141},
})

REG_STAGE3 = copy.deepcopy(REG_STAGE2)
REG_STAGE3.update({
    "layer_pattern": ["ssm"] * 6,
    "epochs": 250,
    "schedule_epochs": 250,
    "warmup_epochs": 20,
    "ctx_bucket_schedule": {"seed": 145},
})

CONFIGS = {"stage1": STAGE1, "stage2": STAGE2, "stage2_cyc2": STAGE2_CYC2, "stage2_cyc3": STAGE2_CYC3,
           "reg_stage1": REG_STAGE1, "reg_stage2": REG_STAGE2, "reg_stage3": REG_STAGE3}
