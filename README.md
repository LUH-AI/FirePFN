# FirePFN: Fast In-Context Representation Encoding <img alt="FirePFN logo" src="assets/firepfn-logo.png" align="right" height="250px">

[Felix Koch](https://github.com/felixmkoch), [Sasa Mladenovic](https://github.com/sasa-ml), Marius Lindauer, Benjamin Tischler, and [Marcel Wever](https://github.com/mwever). *FirePFN: Fast In-Context Representation Encoding for Scaling PFNs.* [Arxiv 2026](https://arxiv.org/abs/2612.05628)

FirePFN is a tabular foundation model for in-context classification. A frozen, pretrained
Kumo-Tabular table encoder (NVIDIA) embeds every row. A 6-block backbone mixes the context rows:
bidirectional Mamba-3 SSM, gated linear attention and Gated DeltaNet blocks. Query rows then read the context through a cross-attention
with a length-aware temperature, and a decoder predicts up to 10 classes; more classes are handled
by a balanced class tree with at most 10 classes per node. A separate regression model
(`FirePFNRegressor`) predicts 999 quantiles of the target distribution for every query row. Both
models were trained only on synthetic tables from the TabICLv2 `graph_scm` prior. Its cost is linear in the number of context rows, and it handles millions of
rows on one GPU.

## Install

**Requirements:** Linux, an NVIDIA GPU with CUDA (the model runs Triton kernels), and
Python 3.12 or 3.13. `FirePFNRegressor` also runs without CUDA, on Apple silicon (MPS) and on the
CPU; see *Regression on a Mac* below.

```bash
# 1. a fresh environment
python -m venv .venv && source .venv/bin/activate

# 2. PyTorch >= 2.9.1, CUDA build (pick the command for your CUDA version on pytorch.org)
pip install "torch>=2.9.1"

# 3. FirePFN
pip install git+https://github.com/LUH-AI/FirePFN
```

The Mamba-3 and Gated DeltaNet Triton kernels are vendored from
[mamba-ssm](https://github.com/state-spaces/mamba) and
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
(`firepfn/_vendor`), so there is no CUDA extension to build.

**Kernel launch configurations.**  FirePFN ships the Triton launch configuration of every kernel
per GPU architecture (`firepfn/model/kernel_configs/`), so a fresh process does not spend seconds
autotuning before the first prediction. Tables are included for sm_80 (A100), sm_89 (L40S),
sm_90 (H100/H200), sm_103 (B300) and sm_121 (GB10). On a GPU without a table, the kernels autotune at first
use as usual; `python -m firepfn.model.kernel_autotune tune` creates the table for it.

*Other GPUs.* On a GPU without a shipped table, FirePFN warns once, and the first fit of a process
autotunes every kernel key a fit can reach before it touches the data
(`firepfn/model/kernel_sweep.py`). The keys depend only on the precision and on shape buckets
that are bounded independently of the data (9 keys with the defaults), so nothing autotunes in
later fits, whatever their size. The result is kept in a table of the machine
(`~/.cache/firepfn/kernel_configs/`; `FIREPFN_KERNEL_CACHE=<dir>` moves it, `=off` disables it),
so later processes only read it. On a GB10 the sweep takes ~5 s (~70 s with an empty Triton
compile cache), once per machine. `FIREPFN_KERNEL_SWEEP=0` turns it off (kernels then autotune
at first use, shape by shape); `=1` also runs it on GPUs with a shipped table, e.g. to fill keys
of another precision.

*Warm-up.* `FirePFNClassifier(...).warmup()` (or `firepfn.warmup(**params)`) loads the weights
and runs that sweep if needed, before any data arrives. Benchmarks with an untimed warm-up phase
can call it there; a warm-up fit on dummy data (as TabArena does) has the same effect.

*Adding a GPU architecture.* On a GPU of that architecture:

```bash
python -m firepfn.model.kernel_autotune tune    # sweep of context sizes -> kernel_configs/sm_XY.json
python -m firepfn.model.kernel_autotune check   # lists the keys a fresh process would still autotune
```

and contribute the new `firepfn/model/kernel_configs/sm_XY.json` (a pull request is welcome); the
machine's table (see above) has the same format and can be shipped as well.
`FIREPFN_AUTOTUNE=strict` makes any key missing from the shipped table an error (for CI),
`FIREPFN_AUTOTUNE=runtime` ignores all tables.

The Mamba-3 and Gated DeltaNet Triton kernels are vendored from
[mamba-ssm](https://github.com/state-spaces/mamba) and
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
(`firepfn/_vendor`), so there is no CUDA extension to build.

**Kernel launch configurations.**

Building mamba-ssm from source takes a while. A prebuilt wheel from the
[mamba releases](https://github.com/state-spaces/mamba/releases) that matches your Python, torch
and CUDA versions is faster: `pip install <wheel-url>` before step 4.

**Regression on a Mac.** `FirePFNRegressor` uses Apple's GPU (`device="mps"`) when there is no CUDA
device, and the CPU otherwise. The Mamba-3 scan then runs in plain PyTorch
(`firepfn/model/mamba3_torch.py`) instead of the Triton kernel. Any PyTorch from
2.9.1 on works, but 2.13 or newer is recommended: it is faster, fits wider tables into memory, and
older versions can return wrong results on M1 chips
([pytorch#188438](https://github.com/pytorch/pytorch/issues/188438)). This suits small and medium
tables: on an M4 Pro, `fit` on 10,000 rows x 20 columns takes about 5 s. `FirePFNClassifier` still needs CUDA,
because its Gated DeltaNet block has no such version.

**Model weights.** The checkpoints are hosted at
[huggingface.co/LUHAI/FirePFN](https://huggingface.co/LUHAI/FirePFN). `FirePFNClassifier()` and
`FirePFNRegressor()` download theirs on first use and cache it (`~/.cache/huggingface`, or
`$HF_HOME`). On machines without internet access, download `fire-pfn.ckpt` (classifier) and
`fire-pfn-regressor.ckpt` (regressor) beforehand and pass `model_path=...` or set
`FIREPFN_MODEL_PATH` / `FIREPFN_REGRESSOR_MODEL_PATH`:

```bash
huggingface-cli download LUHAI/FirePFN fire-pfn.ckpt fire-pfn-regressor.ckpt --local-dir .
```

**Check the install:**

```bash
python -c "
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from firepfn import FirePFNClassifier
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
print('accuracy:', FirePFNClassifier().fit(X_tr, y_tr).score(X_te, y_te))
"
```

Extras: `FirePFN[train]` for training and `FirePFN[eval]` for the benchmarks (see
[Training](#training) and [Evaluation](#evaluation)).

## Usage

```python
from firepfn import FirePFNClassifier

clf = FirePFNClassifier()   # downloads the released weights from Hugging Face on first use
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)
```

A walk-through (binary and multiclass tasks, missing values, DataFrames with categorical columns,
more than 10 classes, cross-validation, options) is in
[examples/firepfn_classifier.ipynb](examples/firepfn_classifier.ipynb), also as a plain script:
`python examples/firepfn_classifier.py`.

The weights are hosted at [huggingface.co/LUHAI/FirePFN](https://huggingface.co/LUHAI/FirePFN) and
cached by `huggingface_hub` after the first download. Pass `model_path=...` (or set
`FIREPFN_MODEL_PATH`) to use a local checkpoint instead.

Defaults: at most 200 features (ANOVA F-score selection, scored on at most 20k stratified training
rows: `feature_selection="f_classif_sub"`), every training row as context (`max_context_rows=None`;
see [Long contexts](#long-contexts)), two ensemble members, softmax temperature 1.0, bf16. The
shipped `results/` used a 100,000-row context cap instead and differ in the ensemble size (see
[Evaluation](#evaluation)). With `max_context_rows=100_000`, larger training sets are split into
disjoint class-stratified parts of at most 100,000 rows, and each member is fitted on its own part
(`context_sampling="disjoint"`; `"shared"` gives all members one stratified random subset). More than 10 classes: `many_class_strategy="tree"` (default; a balanced class tree, fast), `"ecoc"`
(error-correcting output codes: slightly more accurate, about 3x slower) or `"ovr"`. See `FirePFNClassifier`'s
docstring for the options (ensembling, many-class strategies).

`FirePFNClassifier` takes numeric arrays (NaN allowed). For pandas DataFrames with categorical or
string columns, wrap it:

```python
from firepfn.encoding import make_dataframe_classifier

clf = make_dataframe_classifier(FirePFNClassifier())
clf.fit(X_train_df, y_train)
proba = clf.predict_proba(X_test_df)
```

On binary tasks, categorical columns with more than 500 distinct training values are replaced by
their out-of-fold target encoding, except date/time-like columns and entity-ID-like columns (levels
repeat and the label is almost constant within a level; under grouped splits their target
encoding would leak the label). `target_encode_min_levels=None` turns target encoding off,
`skip_id_like=False` the ID guard, `target_encode_binary_only=False` applies it to multiclass
tasks too (one column per class). All other non-numeric columns are ordinal-encoded.

### Regression

```python
from firepfn import FirePFNRegressor

reg = FirePFNRegressor()    # downloads the released regression weights on first use
reg.fit(X_train, y_train)
y_pred = reg.predict(X_test)                          # mean of the predictive distribution
y_med = reg.predict(X_test, output="median")
q = reg.predict_quantiles(X_test, [0.05, 0.5, 0.95])  # (n_test, 3); no argument: all 999 levels
```

The regressor is its own checkpoint (`fire-pfn-regressor.ckpt` in the same Hugging Face repo;
`model_path=...` or `FIREPFN_REGRESSOR_MODEL_PATH` for a local file). It shares the classifier's
encoder architecture (with the Kumo-Tabular *regressor* encoder) and has a 6-block SSM backbone.
Instead of the classification decoder, a quantile head predicts 999 quantiles of the target, which
is standardized with the training rows' mean and standard deviation. The head reads the
cross-attention output plus a local target mean and spread that an attention over the context
rows retrieves. It accepts numeric arrays and DataFrames: non-numeric columns are ordinal-encoded,
and missing values are allowed.

Defaults: at most 500 features (a random subset of wider tables), every training row as context
(`max_context_rows=None`, see [Long contexts](#long-contexts); an int gives each member its own
target-stratified subset of that many rows), bf16, and two ensemble members. The first member fits y. The second fits log(y)
when all targets are positive and right-skewed (sample skewness >= 2, `log_skew`), and -y
otherwise. The members' quantile curves are averaged.

### Long contexts

FirePFN was trained on contexts of at most 32,768 rows. Two parts of the network scale attention
logits with log(n) of the context length n: the encoder's column summaries and the cross-attention
head (for regression also the target retrieval). Far beyond the training range these temperatures
over-sharpen and accuracy drops, below that of a 100,000-row subsample. The estimators therefore
evaluate log(n) at min(n, cap) while still using every row: `encoder_temp_cap` (classifier 65,536,
regressor 100,000) and `head_temp_cap` (200,000 for both); `None` removes a cap. Contexts below the
caps are unaffected. With the caps, more context keeps helping: on the 51 BeyondArena core2k splits
with more than 65,536 training rows, two members on every row lower the error by 1.7% on binary
(17 datasets) and 0.7% on regression tasks (9 datasets; geometric means over datasets) compared
with two members on disjoint 100,000-row parts; on the two multiclass datasets the log loss rises by
1.7%. The cost is a fit time that grows linearly with the training set (2-4x on
1M-row tables); `max_context_rows=100_000` keeps the old, cheaper behaviour.

### Very large training sets

With `max_context_rows=None` (the default), FirePFN uses every training row as context. Above 262,144 context
rows it switches to a memory-bounded streaming mode. The model processes the rows in chunks, and the
predictions are the same as without streaming up to float summation order. Its GPU memory then grows
with a single buffer of 4 KiB per context row: one ensemble member, at 20 features, reaches about
242 GB at 56M rows. When that buffer, plus 40 GiB of working memory, does not fit into the GPU
memory still free, FirePFN keeps it in page-locked host memory instead and copies one block of rows
to the GPU at a time. The predictions are bit-identical, and the run is about 25-30% slower. On one
B300 at 20 features, this happens from about 58M rows on: 64M / 96M / 100M / 128M / 150M / 256M /
450M rows then take 968 / 1449 / 1512 / 1934 / 2271 / 3943 / 7027 s at 29 / 34 / 35 / 45 / 53 / 90 /
64 GB of GPU memory. The host needs the buffer's size in free RAM: 244 / 366 / 381 / 488 / 572 / 977 /
1717 GiB at 64M / 96M / 100M / 128M / 150M / 256M / 450M rows, so host RAM sets the limit: 450M rows
used about 1.8 TiB of the B300 node's 2 TiB. Wider tables, smaller or shared GPUs, and further ensemble members, whose buffers stay on the GPU for
prediction, switch earlier.

Environment variables:

| variable | default | effect |
|---|---|---|
| `FIREPFN_STREAM_CTX_ROWS` | `262144` (`16384` without CUDA) | streaming mode above this many context rows; `0` disables it |
| `FIREPFN_STREAM_OFFLOAD` | `auto` | `auto`: host memory only when needed; `1`: always (in streaming mode); `0`: never |
| `FIREPFN_STREAM_OFFLOAD_MARGIN_GB` | `40` | GPU memory kept free for working memory in the `auto` decision |
| `FIREPFN_STREAM_OFFLOAD_PIN` | `1` | `0`: keep the host buffer pageable (slower copies) |
| `FIREPFN_STREAM_OFFLOAD_PIN_CHUNK_GB` | `256` | page-lock the host buffer in pieces of at most this size (CUDA rejects one piece above 512 GiB) |
| `FIREPFN_GPU_CAP_GB` | unset | act as if the GPU had this much memory (e.g. to test smaller cards) |
| `FIREPFN_ENC_LOGSCALE_CAP`, `FIREPFN_LEN_TEMP_CAP` | unset | temperature caps for code that calls the network directly; the estimators' `encoder_temp_cap` / `head_temp_cap` take precedence |

## Training

```bash
pip install --pre "FirePFN[train]"
# stage 1: from scratch (Kumo-Tabular encoder downloaded from Hugging Face and frozen), 4 GPUs
torchrun --nproc_per_node=4 -m firepfn.train --config stage1 --out runs/stage1
# stage 2: context-bucket schedule up to 32768 context rows, 8 GPUs
torchrun --nproc_per_node=8 -m firepfn.train --config stage2 --out runs/stage2 \
    --init runs/stage1/stage1_epoch1000.ckpt
```

Stage 2 was run for three 250-epoch cosine learning-rate cycles, each continuing from the
previous cycle's final model (`stage2`, then `stage2_cyc2` and `stage2_cyc3` at peak lr 5e-5):

```bash
torchrun --nproc_per_node=8 -m firepfn.train --config stage2_cyc2 --out runs/stage2_cyc2 \
    --init runs/stage2/stage2_epoch250.ckpt
torchrun --nproc_per_node=8 -m firepfn.train --config stage2_cyc3 --out runs/stage2_cyc3 \
    --init runs/stage2_cyc2/stage2_cyc2_epoch250.ckpt
```

Training uses only synthetic tables from the TabICLv2 `graph_scm` prior. The released checkpoint
is the final model of `stage2_cyc3` (epoch 250). See `firepfn/train/configs.py` for all
hyperparameters.

The regressor is trained on the same prior with continuous targets, in three stages behind the
frozen Kumo-Tabular large *regressor* encoder. Stage 1 runs on exactly 1024 context rows with 12
SSM blocks. Stage 2 uses the context buckets. Stage 3 keeps only the first 6 blocks of the stage-2
model (`--init` with a deeper checkpoint keeps its first blocks) and trains for 250 more epochs.
The released regression checkpoint is the final model of `reg_stage3`.

```bash
torchrun --nproc_per_node=8 -m firepfn.train --config reg_stage1 --out runs/reg_stage1
torchrun --nproc_per_node=8 -m firepfn.train --config reg_stage2 --out runs/reg_stage2 \
    --init runs/reg_stage1/reg_stage1_epoch5000.ckpt
torchrun --nproc_per_node=4 -m firepfn.train --config reg_stage3 --out runs/reg_stage3 \
    --init runs/reg_stage2/reg_stage2_epoch500.ckpt
```

## Evaluation

```bash
# TabArena and bencheval are not on PyPI: install them first
pip install "tabarena @ git+https://github.com/autogluon/tabarena.git@1a394bd1d4e656c2834ac0b3c4cf0db9ed105400#subdirectory=tabarena"
pip install "bencheval @ git+https://github.com/autogluon/tabarena.git@1a394bd1d4e656c2834ac0b3c4cf0db9ed105400#subdirectory=bencheval"
pip install --pre "FirePFN[eval]"

# TabArena classification tasks (OpenML suite 457), official splits; resumes from --output
python -m firepfn.eval.tabarena prefetch          # needs internet; fills the OpenML cache
python -m firepfn.eval.tabarena run --output my_results/tabarena.csv
#   defaults = protocol of the shipped results/ (te500 + ID guard, f_classif_sub, 100k context
#   cap without temperature caps, T=1.0); --no-target-encode / --no-id-guard switch the encoding
#   steps off; --set max_context_rows=null runs the uncapped default context

# fit + predict time and peak GPU memory vs. context rows (paper: 20 / 200 / 500 features);
# runs on the full context (no context cap, the estimators' temperature caps)
python -m firepfn.eval.runtime --n-features 20 --output my_results/runtime_f20.csv

# leaderboard (CSV + LaTeX) and plots; your rows replace the shipped FirePFN rows of the same name
python -m firepfn.eval.analysis benchmark --results results/tabarena/*.csv my_results/tabarena.csv --out out/tabarena
python -m firepfn.eval.analysis runtime --results results/runtime/*.csv my_results/runtime_f*.csv --out out/runtime
```

`results/` holds the per-split results of the paper for FirePFN and the baselines (CatBoost,
XGBoost, RandomForest, TabPFNv2.5, TabPFN 3.5 Fast, TabICLv1/v2, TabDPT 1.3, Kumo-Tabular Small,
Inpriora, Seldon-Mini, LightPFN 1.5), all run with the same harness:

| Directory | Benchmark | Classification tasks | Splits per task |
|---|---|---|---|
| `results/tabarena/` | TabArena (OpenML suite 457) | 38 | 3 folds x up to 3 repeats |
| `results/talent/` | TALENT | 200 | 1 |
| `results/beyondarena/` | BeyondArena (random, grouped and temporal splits) | 98 | up to 5 repeats x 3 folds |
| `results/ramanbench/` | RamanBench | 21 | 3 folds |
| `results/runtime/` | runtime scaling (20 / 200 / 500 features, up to 20M rows; at 20 features FirePFN up to 450M rows, CatBoost and XGBoost up to 256M rows) | -- | -- |

All raw results were obtained with single estimators only, for FirePFN and the baselines alike:
FirePFN with `n_estimators=1` (one ensemble member, not the default of two), every
foundation-model baseline (TabPFN, TabICL, TabDPT, Inpriora, Seldon, LightPFN, Kumo) with one
ensemble member instead of its package default, and CatBoost, XGBoost and RandomForest as one
fitted model each (no bagging or ensembling on top). The FirePFN rows are
otherwise the released checkpoint with the default settings above. The runtime rows were measured
with this package (`python -m firepfn.eval.runtime`, released checkpoint) with `n_estimators=1`
and without the context cap. In `results/runtime/fire-pfn.csv`, `host_offload` marks the rows that
kept the context buffer in host memory (64M rows and up), and `host_buffer_gib` gives that buffer's
size; their `peak_gpu_mem_gb` does not include it. `streaming` marks the rows encoded by the
streaming context path (more than 262,144 rows), and `token_recompute` the rows where the encoder's
full token buffer no longer fit on the GPU, so the encoder recomputed its column summaries in extra
passes over the context (16M rows and up at 20 features, 4M and up at 200 / 500 features; markedly
slower per row). These two columns were added after the runs, from the code's thresholds and the
drop in peak GPU memory; `python -m firepfn.eval.runtime` now records all four itself. The 128M, 150M, 256M and 450M
rows are marked `over_budget` (fit + predict above 30 minutes); they are valid measurements.
At 20 features, CatBoost, XGBoost, TabPFNv2.5, TabPFN 3.5 Fast, TabDPT 1.3 and Kumo-Tabular Small
were continued past their first over-30-minute size with a 2 h per-run budget (and 15 instead of
14 CPU cores for the added rows); their rows above 30 minutes are likewise marked `over_budget`.
The TabPFN 3.5 Fast run at 8M rows completed but returned degenerate predictions (ROC AUC 0.5,
noted in `error`); its timing is kept.

Splits a method could not run (out of memory, time limit, class limit) are filled with
RandomForest's scores, as on the TabArena leaderboard; the analysis reports how many. The leaderboard
(improvability, Elo calibrated to RandomForest = 1000, win rate, mean rank, with bootstrap intervals)
is computed by TabArena's `bencheval` package. Runtimes are reported as on tabarena.ai: the median
over tasks of the train time per 1K training rows and of the inference time per 1K test rows,
over the tasks every model ran itself. The same
`benchmark` analysis works for every benchmark directory:

```bash
for B in tabarena talent beyondarena ramanbench; do
  python -m firepfn.eval.analysis benchmark --results results/$B/*.csv --out out/$B
done
```

This package runs FirePFN on TabArena and the runtime grid; it does not run the baselines, and
it ships results only (no runner) for TALENT, BeyondArena and RamanBench.

## License

The code is BSD-3-Clause ([LICENSE](LICENSE)). A few files contain third-party code under
Apache-2.0, MIT or BSD-3-Clause (TabICL); see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [NOTICE](NOTICE).
The trained FirePFN weights are also BSD-3-Clause. The released checkpoints additionally contain
NVIDIA's frozen Kumo-Tabular encoder (the `table_encoder.*` parameters, about 10M of 55.7M), which
stays under [OpenMDW-1.1](LICENSES/OpenMDW-1.1-Kumo-Tabular-weights.txt).

## Citation

If you use FirePFN in your work or research, please cite our paper:

```
@article{koch2026firepfn,
  title = {FirePFN: Fast In-Context Representation Encoding For Scaling Tabular PFNs},
  author = {Koch, Felix and Mladenovic, Sasa and Lindauer, Marius and Tischler, Benjamin and Wever, Marcel},
  year = {2026},
  journal = {arXiv:2612.05628 [cs.LG]},
  url = {https://arxiv.org/abs/2612.05628}
}
```
