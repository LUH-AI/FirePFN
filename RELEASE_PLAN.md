# Release plan: 124/131 line (FIRE-PFN = hydrapfn7_131_124_ctx100, epoch 140)

## Status (2026-11-22)

* Inference path DONE as package `firepfn/` (single model class `FIREPFN`, same parameter names
  as the research checkpoints -> strict load). TabICL code fully removed (OneHotAndLinear
  re-implemented as `LabelEmbedding`). Env vars renamed HYDRAPFN_* -> FIREPFN_*.
* Equivalence vs research code: `dev/check_equivalence.py` (job script in the research repo,
  job_queue/staged/release_trace/equiv_job.sh).
* Training path ported to `firepfn/train/` (loop.py ~230 lines instead of train_loop.py's 3472):
  configs stage1 (=124) / stage2 (=131); prior = pip tabicl==2.2.0 + modified _tabicl_dataset.py
  (all other vendored prior files are identical to 2.2.0). Kept: AdamW groups, per-epoch
  warmup+cosine, per-mixer-group clipping with adaptive threshold (floor 0.3, cap 1.0, EMA 0.98 x3),
  S-norm penalty 0.01, label smoothing 0.01, bf16, non-finite step skip. Dropped (inactive or
  diagnostic in 124/131): outlier/grad-norm rejection, kill switches, spike capture, gate controls,
  rolling/last-known-good checkpoints, in-training evals (CC18 / TabArena-Lite), TabPFN prior.
  Checks: dev/check_train_equivalence.py + smoke runs (research repo job_queue/staged/release_trace/train_check_job.sh).


Source repo: `/bigwork/nhwpmawe/hydrapfn` (branch `mamba3-support-fix`, uncommitted working tree
of 2026-11-22). This repo starts with a fresh history; nothing in the old history is carried over.

## What the published model is

* `model_type = "hydrapfn8"`. Class chain: HydraPFN8 -> HydraPFN7 -> HydraPFN2 -> HydraPFN (base).
* Encoder: frozen Kumo-Tabular **large** classifier (`kumo_tabular/large_classifier_v1.0.1.pt`,
  6 blocks, 256 inducing points, 4 heads, 32 frequencies, group size 3), emsize 1024, 4 readout tokens.
* Backbone `layer_pattern = [ssm, ssm, attn, ssm, deltanet, attn]` (Hydra2 with Mamba-3 scan,
  `d_state 64`, `expand 2`, `rope_fraction 0`; RowLinearAttentionBranch; GatedDeltaNetBranch).
  `nlayers=10` is ignored (depth = len(layer_pattern)).
* Decoder: single CrossAttention with length-aware temperature (`cross_attn_len_temp`), 10 classes,
  more classes via a balanced class tree (`class_tree`, the default since 2026-11-24; one model state per
  node, fitted on the rows of its classes) or `many_class.ClassDecomposition` (ECOC, one-vs-rest).
* Prior: **TabICLv2 graph_scm only** (`prior_tabicl_prob = 1.0`). The TabPFN prior_bag is
  configured but never sampled; the Kumo prior (125 line) is not used.
* 124: from scratch, bptt 2048, 200..1025 context rows, <= 200 features, 1000 epochs,
  lr 1e-4, warmup 200.
  131: from 124 final (last_known_good = e1000), ctx-bucket schedule 256x128 .. 32768x1
  (`ctx_bucket_schedule`, seed 131), <= 100 features, 8 micro-steps/step, 8 GPUs, lr 1e-4,
  warmup 5, cosine over 250 epochs. FIRE-PFN was epoch 140 until 2026-11-24; now 135 e250 (two more
  250-epoch cycles at lr 5e-5: 133 from 131 final, 135 from 133 final; ctx seeds 133 / 135).
* Inference protocol (`HydraPFN_131_e140_f_classif`): n_estimators 1, max_features 200,
  feature_selection f_classif, num_pcps 1. Release defaults (2026-11-23): `f_classif_sub` and
  te500 target encoding for DataFrames; the research-only cross-attention temperature cap
  (`len_temp_max_ctx`) was removed from the release (no benefit in the paired results).
  Since 2026-11-24 (`HydraPFN_135_final`): f_classif_sub, te500 + ID guard, max_context_rows 100k,
  softmax_temperature 1.0 -- release defaults and shipped results.

Fully merged configs: `dev/cfg_124.json` / `dev/cfg_131.json` (152 keys each; `continue_training.py`'s
config chain evaluated with torch/wandb stubbed; `num_features_used` is a lambda in the original).

## File list

Legend: **K** = keep (copy, add SPDX header), **P** = keep but prune dead branches / other model
generations, **R** = reduce to the one class or function used, **D** = drop.
Origin: own = this group; TabPFN v1 / Mamba / Hydra / TabICL / NVIDIA = see THIRD_PARTY_LICENSES.md.

### Model (inference + training)

| File | Lines | Action | Origin / licence in release | Notes |
|---|---:|---|---|---|
| arch/models/hydrapfn8.py | 346 | K | own, BSD-3 | stop building the InterleavedTableEncoder that `__init__` immediately replaces |
| arch/models/hydrapfn7.py | 345 | P | own (+Mamba snippets) | |
| arch/models/hydrapfn2.py | 168 | P | own + Mamba `mixer_seq_simple` | only HydraPFN2 base logic used by 7 |
| arch/models/base.py | 1129 | P | own + Mamba `block.py` (HydraBlock, _init_weights) | drop ColEmbedding / RowInteraction / Interleaved branches, LinearCrossAttention if unused |
| arch/models/hydrapfn4.py | 607 | R | own | keep `RowLinearAttentionBranch` (+ `_RMSNorm`) only -> e.g. `arch/mixers/linear_attention.py` |
| arch/models/hydrapfn5.py | 625 | R | own | keep `GatedDeltaNetBranch`, `_SegmentState` only -> `arch/mixers/deltanet.py` |
| arch/backbone/hydra2.py | 583 | K | Hydra (MIT) + Mamba (Apache-2.0) | header already credits Hwang/Lahoti/Puduppully/Dao/Gu; add SPDX |
| arch/backbone/ops.py | 320 | D | | no importer anywhere in the package |
| arch/embedding/kumo.py | 687 | K | NVIDIA sdm, Apache-2.0 | header already lists source files and changes (§4(b) ok); add SPDX + copyright line |
| arch/embedding/layers.py | 797 | R | TabICL, BSD-3 | only `OneHotAndLinear` (col_y_encoder) is used at runtime |
| arch/embedding/{embedding,interaction,interleaved,encoders,inference,inference_config,kv_cache,learning,quantile_dist,rope,ssmax,attention,dist_cond}.py | ~7700 | D | TabICL (BSD-3), rope.py: lucidrains MIT | only needed to build the throw-away InterleavedTableEncoder; drops the TabICL/lucidrains code entirely (then LICENSES/MIT-rotary-embedding-torch.txt can go) |
| arch/stream_infer.py | 338 | K | own | large-context streaming inference |
| arch/int32_safe.py | 120 | K | own | |
| arch/triton_rmsnorm.py | 40 | K | own | |
| arch/models/{hydrapfn3,hydrapfn6,routed_loop,regression_head}.py | | D | | not in the 8->7->2 chain (regression_head: check `soft_clip` import in interleaved.py goes away with it) |

### Inference

| File | Action | Origin | Notes |
|---|---|---|---|
| inference/sklearn_interface.py | P | own (few TabPFN v1 lines) | HydraPFNClassifier2 -> public `HydraPFNClassifier`; drop regressor/experimental knobs not used by the published protocol; add HF download of the checkpoint |
| inference/prediction_interface.py | P | TabPFN v1 Apache-2.0 (~50% of lines) | keep `make_ensemble_configurations`, `apply_ensemble_member`, `hydra_predict2` |
| inference/many_class.py | K | own | >10 classes |
| inference/fla_autotune_patch.py | K | own | |
| data/preprocessing.py | P | own | keep the steps the protocol uses (f_classif / f_classif_sub, outlier clip, ...) |
| training/model_loader.py | P | own | rebuild model from checkpoint config; strip non-hydrapfn8 branches |
| utils.py | R | TabPFN v1 Apache-2.0 (~77%) | `normalize_data`, `to_ranking_low_mem`, `remove_outliers`, `normalize_by_used_features_f`, `NOP`, `get_cosine_schedule_with_warmup`, `init_dist` |
| inference/{regressor,tabprep_classifier}.py | D | | regression is not part of this release |

### Training (reproduce 124 -> 131)

| File | Action | Origin | Notes |
|---|---|---|---|
| continue_training.py / train.py | rewrite | own | one `train.py` + two YAML/py configs (`configs/124.yaml`, `configs/131.yaml`) generated from cfg_124/131.json, keys reduced to those still read |
| training/train_loop.py | P (heavy) | own (~1% TabPFN v1) | 3472 lines: remove TabPFN-prior path, Muon, regression, outlier window, router, HPO, diagnostics for HydraPFN5/6 mixers, kill switch, spike capture |
| training/model_trainer.py | P | TabPFN v1 skeleton (Apache-2.0) | currently imports `hydrapfn.priors` (TabPFN prior) and `data.encoders` unconditionally -> remove |
| training/model_builder.py | P | own | only hydrapfn8 |
| training/model_saver.py | K | TabPFN v1 (Apache-2.0) | 11 lines, or rewrite |
| training/ctx_schedule.py | P | own | drop `tabpfn_micro_batch` |
| training/prior_filter.py | K | own | |
| priors/tabicl_v2/__init__.py | P | own (wraps pip `tabicl`) | drop augment / regression_prior hooks |
| priors/prior_ctx_tie.py | check | own | `prior_tabicl_ctx_tie = None` for 124/131 -> probably D |
| priors/{tabpfn,kumo_prior,d0_contrastive,augment,regression_prior}.py | D | | not sampled by 124/131 |
| data/encoders.py | D | TabPFN v1 | model_builder builds NanHandlingEncoder/Linear and passes them in, but base.py sets `self.encoder = self.y_encoder = None` on the interleaved/Kumo path -> unused; remove from model_builder |
| training/{muon,regression_eval,hpo_*}.py | D | | |
| eval/eval_helper.py, eval/tabular_metrics.py, eval/tabarena_lite_eval.py | optional | own / TabPFN v1 | in-training validation; simplest: optional `[eval]` extra, or drop and validate offline |
| eval/bench/**, scripts/**, job scripts, baselines/ | D (separate repo) | | benchmark reproduction belongs in a separate `*-benchmarks` repo with its own deps |

### Assets (Hugging Face, not git)

* `fire-pfn.ckpt`: 131 e140 (`hydrapfn7_131_124_ctx100_epoch140.cpkt`) with the optimizer state
  removed and the config reduced. Contains the frozen Kumo encoder -> model card states OpenMDW-1.1 for it.
* Optional: 124 final (`hydrapfn7_124_kumo_large_last_known_good.cpkt`) for reproducibility.

## Verification

* Function-level trace (`job_queue/staged/release_trace/trace_run.py`, job 9419359) of
  (a) HydraPFNClassifier2 on the 131 e140 checkpoint (binary, 5 classes, 260 features, 14 classes, NaNs)
  and (b) 2x2 training steps of the 131 smoke config (reduced ctx buckets). Output
  `trace_{infer,train}_rank0.json`: modules + functions actually executed. Use it to
  confirm the K/P/R/D marks above (rows marked "check").
* After pruning: bit-for-bit (or 1e-5) equal `predict_proba` vs the old repo on the 4 trace
  datasets + a TabArena-Lite run of the release package.
