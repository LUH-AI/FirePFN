# FIRE-PFN

TODO: paper title, authors, citation.

FIRE-PFN is a tabular foundation model for in-context classification. A frozen, pretrained
Kumo-Tabular table encoder (NVIDIA) embeds every row. A 6-block backbone mixes the context rows:
bidirectional Mamba-3 SSM, gated linear attention and Gated DeltaNet blocks in the pattern
`ssm, ssm, attn, ssm, deltanet, attn`. Query rows then read the context through a cross-attention
with a length-aware temperature, and a decoder predicts up to 10 classes; more classes are handled
by nested dichotomies. The model was trained only on synthetic tables from the TabICLv2
`graph_scm` prior. Its cost is linear in the number of context rows, and it handles millions of
rows on one GPU.

## Install

```bash
pip install torch            # >= 2.9.1, CUDA build
pip install mamba-ssm        # >= 2.3.2 with the Mamba-3 kernels (release wheel matching torch/CUDA)
pip install git+https://github.com/LUH-AI/FIRE-PFN
```

A CUDA GPU is required (Triton kernels).

## Usage

```python
from firepfn import FIREPFNClassifier

clf = FIREPFNClassifier(model_path="fire-pfn.ckpt")   # TODO: Hugging Face download
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)
```

The defaults are the evaluation protocol of the paper: at most 200 features (ANOVA F-score
selection), one ensemble member, softmax temperature 0.8, bf16. See `FIREPFNClassifier`'s
docstring for the options (ensembling, many-class strategies, context subsampling).

## Training

```bash
pip install "fire-pfn[train] @ git+https://github.com/LUH-AI/FIRE-PFN"
# stage 1: from scratch (Kumo-Tabular encoder downloaded from Hugging Face and frozen), 4 GPUs
torchrun --nproc_per_node=4 -m firepfn.train --config stage1 --out runs/stage1
# stage 2: context-bucket schedule up to 32768 context rows, 8 GPUs
torchrun --nproc_per_node=8 -m firepfn.train --config stage2 --out runs/stage2 \
    --init runs/stage1/stage1_epoch1000.ckpt
```

Training uses only synthetic tables from the TabICLv2 `graph_scm` prior. The released checkpoint
is stage 2 at epoch 140. See `firepfn/train/configs.py` for all hyperparameters.

## Evaluation

```bash
pip install "fire-pfn[eval] @ git+https://github.com/LUH-AI/FIRE-PFN"
pip install "tabarena @ git+https://github.com/autogluon/tabarena.git@1a394bd1d4e656c2834ac0b3c4cf0db9ed105400#subdirectory=tabarena"

# TabArena classification tasks (OpenML suite 457), official splits; resumes from --output
python -m firepfn.eval.tabarena prefetch          # needs internet; fills the OpenML cache
python -m firepfn.eval.tabarena run --model-path fire-pfn.ckpt --output my_results/tabarena.csv

# fit + predict time and peak GPU memory vs. context rows (paper: 20 / 200 / 500 features)
python -m firepfn.eval.runtime --model-path fire-pfn.ckpt --n-features 20 --output my_results/runtime_f20.csv

# leaderboard (CSV + LaTeX) and plots; your rows replace the shipped FIRE-PFN rows of the same name
python -m firepfn.eval.analysis tabarena --results results/tabarena/*.csv my_results/tabarena.csv --out out/tabarena
python -m firepfn.eval.analysis runtime --results results/runtime/*.csv my_results/runtime_f*.csv --out out/runtime
```

`results/` holds the per-split results of the paper: FIRE-PFN and the baselines (CatBoost,
XGBoost, RandomForest, TabPFNv2.5, TabPFN 3.5 Fast, TabICLv1/v2, TabDPT 1.3, Kumo-Tabular Small,
Inpriora, Seldon-Mini, LightPFN 1.5), all run with the same harness on one NVIDIA B300. Splits a
method could not run (out of memory, time limit, class limit) are filled with RandomForest's scores,
as on the TabArena leaderboard; the analysis reports how many. Baselines are not run by this
package.

## License

The code is BSD-3-Clause ([LICENSE](LICENSE)). A few files contain third-party code under
Apache-2.0, MIT or BSD-3-Clause (TabICL); see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [NOTICE](NOTICE).
The trained FIRE-PFN weights are also BSD-3-Clause. The released checkpoints additionally contain
NVIDIA's frozen Kumo-Tabular encoder (the `table_encoder.*` parameters, about 10M of 55.7M), which
stays under [OpenMDW-1.1](LICENSES/OpenMDW-1.1-Kumo-Tabular-weights.txt).
