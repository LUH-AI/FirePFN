# Open decisions / TODO before publishing

Decided (2026-11-22): name **FIRE-PFN** (package `firepfn`, distribution `fire-pfn`), repository
`github.com/LUH-AI/FIRE-PFN`, own code under **BSD-3-Clause**.

- [ ] **AUTHORS**: list the copyright holders ("the FIRE-PFN authors" in LICENSE, NOTICE and all
      headers). Git authors of the research repo: Felix Koch, Sasa Mladenovic, Marcel Wever. Check
      with the university whether the institution must be named.
- [ ] **Relicensing MIT -> BSD-3**: the research repo's LICENSE.txt said MIT (Copyright Felix Koch).
      MIT allows sublicensing, but get written agreement from all contributors anyway.
- [x] **Weights license** (decided 2026-11-23): trained parameters BSD-3-Clause; `table_encoder.*`
      (Kumo-Tabular) stays OpenMDW-1.1. In `meta["license"]`, README, THIRD_PARTY_LICENSES.
      Ship LICENSE + LICENSES/OpenMDW-1.1-Kumo-Tabular-weights.txt in the Hugging Face repo too.
- [ ] Hugging Face repo for the checkpoint (e.g. `LUH-AI/FIRE-PFN`), model card with both licenses;
      then make `FIREPFNClassifier(model_path=None)` download it.
- [ ] Release checkpoint (now 135 e250, 2026-11-24: `python dev/export_release.py
      hydrapfn7_135_final_e250.cpkt fire-pfn.ckpt --release 135-e250`, output in
      `firepfn_release_artifacts/135_e250/`; the 131 e140 export stays in `firepfn_release_artifacts/`)
      writes
      weights + complete model config + string metadata (format `firepfn-v1`, loadable with
      `weights_only=True`), reads it back tensor by tensor, writes `fire-pfn.ckpt.json` (sizes,
      parameters per module, sha256) and checks that `FIREPFNClassifier` gives identical
      probabilities from the training and the release checkpoint. Output:
      `/bigwork/nhwpmawe/firepfn_release_artifacts/`.
- [x] TabICL: model code removed; training uses pip `tabicl==2.2.0` plus one modified file
      (firepfn/train/_tabicl_dataset.py, BSD-3, attributed).
- [x] No TabPFN v2+ code; TabPFN v1 code is Apache-2.0 (naming clause does not apply).
- [ ] No absolute `/bigwork/...` paths, no tokens, no wandb entity names (grep before the first
      public commit; `dev/check_equivalence.py` has a default research-repo path, remove `dev/`).
- [ ] Evaluation package `firepfn/eval/` (TabArena, runtime scaling, analysis/plots; FIRE-PFN only,
      baseline results shipped in `results/`). Verified: analysis on `results/` == research analysis
      (then FIRE-PFN = 131 e140) to 1.8e-15; TabArena-Lite smoke on B300 matched the paper rows (|dAUC| <= 1.7e-4).
      Open: hardware statement "one NVIDIA B300" for all shipped results (README) -- confirm;
      `dev/build_results.py` regenerates `results/` from the research outputs.
- [ ] Results for TALENT (200 tasks), BeyondArena (98) and RamanBench (21) added 2026-11-23 to
      `results/<benchmark>/` (dev/build_results.py); analysis subcommand `benchmark` (alias
      `tabarena`). dev/check_analysis.py: all 4 benchmarks == research analysis (max 7.1e-15).
      Results only, no runner for these three. Open: which GPU ran these benchmarks (no hardware
      column) -- the README no longer claims "one NVIDIA B300"; state the hardware in the paper.
      TabArena baselines gained 9 TabPFNv2.5 splits (task 363691) from the gap-fill pool.
- [ ] Target encoding te500 (user decision 2026-11-23): firepfn/encoding.py (public;
      firepfn/eval/encoding.py moved there) TargetEncodedClassifier(min_levels=500,
      skip_datetime=True) + OrdinalEncodedClassifier via make_dataframe_classifier; default in
      `firepfn.eval.tabarena` (--no-target-encode switches it off). CPU check
      job_queue/staged/release_trace/check_te_encoding.py: model input bit-identical to research
      HighCardTargetEncodeWrapper(500, skip_datetime) + SklearnCatWrapper on 2 synthetic + 10
      BeyondArena tables. Shipped FIRE-PFN rows now include te500 (135 final, see below).
- [x] ID guard (user, 2026-11-23; research HydraPFN_135_e130_fsub_te500_idguard):
      TargetEncodedClassifier(skip_id_like=True, id_lift=0.8, id_min_rows=2.0) by default --
      entity-ID-like columns stay ordinal. CLI --no-id-guard. check_te_encoding.py (research
      wrapper with skip_id_like=True): bit-identical on 2 synthetic (with an entity-ID column) + 11
      BeyondArena tables incl. amex (customer_ID: 4157 levels, 12 rows/level, lift 1.0 -> kept
      ordinal; target-encoded without the guard). Not ported: IdColumnDropWrapper (_dropid).
- [x] Default feature_selection = "f_classif_sub" (user decision 2026-11-23): ANOVA F on <= 20k
      stratified rows, seed random_state=42 as in research (HydraPFNClassifier2); also the
      protocol of the shipped results/ since the switch to 135 final.
- [x] Cross-attention temperature cap REMOVED from the release (user, 2026-11-23): no
      len_temp_max_ctx parameter, no len_temp_n_max in CrossAttention. Reason: paired results
      show no benefit -- 133 e190 tcap32k vs none +0.0012 BeyondArena (22 tasks, 12/10), -0.0004
      TALENT; 131 v2 vs fsub-only ~0; all within the rerun noise of identical settings
      (131 ref vs f_classif). Open: one TALENT task differs by 0.06 AUC
      between two runs of identical settings -- investigate before final paper numbers.
- [ ] Paper plots in the research repo use 133 e110 as FIRE-PFN (display_names.py); switch to HydraPFN_135_final.
- [x] Released model = 135 e250 with the research final inference config (user, 2026-11-24):
      FIREPFNClassifier defaults softmax_temperature 0.8 -> 1.0, max_context_rows None -> 100_000
      (same stratified subsample code as research); firepfn.eval.runtime passes max_context_rows=None
      (runtime grid = full context). dev/check_equivalence.py pins T=0.8 / no cap on the release side
      (it compares model code with the research classifier's defaults).
      Training configs stage2_cyc2 / stage2_cyc3 (lr 5e-5, ctx seeds 133 / 135) added; README +
      firepfn.train docstring document the three stage-2 cycles.
- [x] results/ rebuilt 2026-11-24 (dev/build_results.py): FIRE-PFN = HydraPFN_135_final
      (output/<bench>_135_final_1est*.csv, added explicitly -- not in the research analysis's
      POOL_TAGS); runtime FIRE-PFN = HydraPFN_135_e130_final_nocap (same architecture/config, e130
      weights; f500 faster than 131 thanks to f_classif_sub, 16M at f500 over_budget instead of
      timeout). Baseline CSVs unchanged. dev/check_analysis.py: all 4 benchmarks PASS (max 7.1e-15).
      Improvability (rank): TabArena 10.99 (7th), TALENT 20.72 (7th), BeyondArena 10.58 (5th),
      RamanBench 57.00 (8th).
- [x] Many-class strategy ECOC (user, 2026-11-24): `many_class.ClassDecomposition` strategy "ecoc" is
      now Seldon-style (sdm ECOC: 9 classes keep their own label per column, the rest share the
      last; max(ceil(K/9), 4 ceil(log10 K)) columns; best of 50 codebooks by min distance; score =
      mean log-prob over the columns where the class has its own label, softmax). The old generic
      ECOC (code_arity / min_distance / decoding) is removed. FIREPFNClassifier default
      many_class_strategy -> "ecoc" (default); nested dichotomies REMOVED from the release (user,
      2026-11-24; ClassDecomposition keeps "ecoc" and "ovr"). Research name: "ecoc_rest", config
      HydraPFN_135_final_ecoc.
      Evaluated on the 20 tasks with > 10 classes (TALENT 12, BeyondArena 3, RamanBench 5; TabArena
      has none), paired against the nested dichotomies it replaces: AUC +0.0009 (TALENT -0.0009, BeyondArena
      +0.0043, RamanBench +0.0032), accuracy +1.5 pts, log-loss +0.017 (TALENT +0.054 worse,
      RamanBench -0.06 better), fit + predict time 0.95 s vs 1.54 s per split (100-class tables
      3-6x faster, 22-30-class tables with many rows up to 1.4x slower). results/ FIRE-PFN rows
      on those tasks are the ECOC rows; improvability TALENT 20.72 -> 21.02, BeyondArena 10.58 ->
      10.61, RamanBench 57.00 -> 54.68, ranks unchanged (7/7/5/8). dev/check_equivalence.py (135
      e250, autotune pinned): release == research incl. the ECOC case (max|dp| = 0).
- [x] Analysis uses TabArena's bencheval (user, 2026-11-24): firepfn.eval.analysis leaderboard =
      bencheval.tabarena.TabArena (improvability, Elo calibrated to RandomForest = 1000, win rate,
      mean rank, bootstrap CIs; seeded); improvability identical to the former own implementation
      (max diff 0 pp on TabArena and TALENT, 7e-15 vs the research analysis on all four).
      Runtimes as on tabarena.ai: train time per 1K TRAIN rows, inference time per 1K TEST rows,
      separate, median over the common tasks (fit + predict per 1K removed). TabArena result rows
      now carry n_train / n_test (dev/build_results.py derives them from the OpenML splits; the
      runner records them). dev/check_analysis.py: all 4 benchmarks PASS, runtimes == independent pandas
      computation (1e-16). Runtime ranks of FIRE-PFN (median s / 1K): train 2nd / 1st / 1st / 2nd and
      inference 4th / 4th / 4th / 5th of 13 on TabArena / TALENT / BeyondArena / RamanBench; among the
      10 foundation models it is 2nd on inference everywhere (behind LightPFN, which subsamples to
      20k, and TabDPT on RamanBench). Baselines run with 1 ensemble member (see the open item on
      package-default ensembles).
- [x] Many-class default = balanced class tree (user, 2026-11-24): firepfn/class_tree.py (groups of
      <= 10 classes per node, branch probabilities multiplied along the path; TabICL / Inpriora
      grouping); FIREPFNClassifier many_class_strategy "tree" (default), "ecoc", "ovr", "error".
      Feature selection once on all classes, then one ordinary model state per node on the rows of its
      classes (same member config / class + feature shifts as a <= 10-class fit; n_estimators > 1 works).
      cache build / predict refactored into _make_state / _predict_state (<= 10-class numerics
      unchanged). Why not a shared encoder pass (TabICL style): the Kumo encoder reads the context
      labels; one pass with proxy labels cost 1.3 AUC pts / 5 acc pts on the 20 many-class tasks (per level:
      0.5 / 2.5 pts); the speed of the tree comes from encoding only the node's own rows.
      On the 20 tasks with > 10 classes (same 76 splits): AUC 0.9448 (ECOC 0.9478, ND 0.9469),
      log-loss 0.892 (0.891, 0.874), accuracy 0.721 (0.741, 0.726), time per split 0.33 s mean / 0.17 s
      median (ECOC 0.95 / 0.42, ND 1.54 / 1.10). dev/check_equivalence.py (135 e250, autotune pinned):
      release == research for the 14- and 105-class trees (max|dp| = 0; the first run differed because the
      research prototype used the identity member, the standard path rotates classes / features).
      results/ FIRE-PFN rows on those tasks = HydraPFN_135_final_tree_std (dev/build_results.py); analysis
      check PASS on all 4 benchmarks. Improvability (rank of 13): TabArena 10.99 (7th), TALENT 20.72 (7th),
      BeyondArena 10.81 (5th), RamanBench 56.70 (8th); Elo 1670 / 1456 / 1483 / 1445. Median runtimes
      s / 1K train + infer: 0.0235 + 0.0142, 0.0145 + 0.0148, 0.0366 + 0.0291, 0.0943 + 0.0904.
      Open: skipping leaves a test row is unlikely to reach (not implemented).
- [x] Faster preprocessing, bit-identical (user, 2026-11-24): profile of TabArena 363683 / 363616 showed the
      preprocessing pipeline at 0.3-0.4 s per fit (a quarter of the fit time), of which the F-score
      selection is only 0.06 s; the OutlierClipper (0.16-0.20 s), Normalizer and ConstantFeatureRemover
      dominate. firepfn/preprocessing.py: ConstantFeatureRemover = min == max per column instead of
      np.unique per column (exact incl. NaN handling); elementwise transforms of DataNormalizer and
      OutlierClipper on ~1 MB blocks (row blocks for C-ordered, column slabs for F-ordered input),
      no threads (they made the whole pipeline slower / noisier), skipped for tables < 32 columns.
      The fits stay single-pass: column sums depend on summation order and memory layout (found by
      dev/check_preprocessing.py: a 1-column block or a C-ordered copy of an F-ordered table rounds
      differently). dev/check_preprocessing.py: statistics and train / test transforms bit-identical to the
      original code on 96 tables (C and F order, NaN / inf / constant / all-NaN columns); dev/check_equivalence.py
      release == research still max|dp| = 0. Pipeline time (no selection): 33k x 212 249 -> 200 ms,
      51k x 170 338 -> 268 ms, 48k x 47 82 -> 71 ms, 100k x 10 unchanged (about 20% of the preprocessing,
      0.05-0.07 s per fit). More would need the fits on the GPU (changes the numbers at ~1e-6).
- [ ] Open: extra_trees_fast instead of f_classif_sub (HydraPFN_135_final_etfast, running on
      ai-n011; 135 e130 etfast: RamanBench +0.023 AUC). Switching would need a rebuild of results/.
- [ ] Open: TabArena-Lite smoke + dev/export_release.py PASS on the 135 e250 release checkpoint.
- [ ] Speedups of 2026-11-25 ported from research (user: "update the release repo with today's
      changes"), all bit-identical except binary-only target encoding (a protocol change):
      * firepfn/encoding.py: vectorised `_OrdinalEncoder` (== sklearn OrdinalEncoder, research
        verified on 179 tasks x 3 modes) and `_BinaryTargetEncoder` (== sklearn TargetEncoder on
        binary targets, research verified on 38 tasks / 246 columns); TargetEncodedClassifier
        binary_only=True by default (multiclass tasks pass through; make_dataframe_classifier
        target_encode_binary_only).
      * firepfn/model/triton_rope.py (new): fused RoPE + GatedLogScale tail; triton_rmsnorm.py:
        strided-input kernel (no .contiguous() copy). Hooks in kumo.py; off with
        FIREPFN_FUSED_ROPE=0 / FIREPFN_FUSED_GATE=0 / FIREPFN_FUSED_RMSNORM_STRIDED=0.
        Research: APSFailure fit 1649 -> 1303 ms, predict 597 -> 456 ms.
      * firepfn/eval/tabarena.py `_synthetic_like`: warmup draws every observed value of integer /
        low-cardinality / categorical columns, keeps missingness, so warmup and timed run have the
        same shapes (research: matched on 357/357 tasks; 363706 fit +30 ms first-call cost gone).
      Checks: job 9474814 (job_queue/staged/release_trace/rel_check_2511.sh): kernel tests,
      release fused == unfused and release == research (pinned autotune, 135 e250),
      check_te_encoding.py (4-class synthetic now expects no target encoding).
      results/: FIRE-PFN rows rerun with this code (research HydraPFN_135_final_tree_std on all
      tasks, pool relfinal_2511, array 9474750), runtime grid rerun (pool relfinal_runtime_2511,
      array 9474797, f{F}_hydrapfn_135_e130_final_nocap_2511.csv); dev/build_results.py +
      dev/check_analysis.py take these files.
      Benchmarks rebuilt 2026-11-25 (`dev/build_results.py ... --skip-runtime`; previous results/ in
      research output/backup_release_results_pre_relfinal_2511/): all 2303 splits, AUC unchanged
      (max per-split |diff| 0.007), dev/check_analysis.py PASS on all 4. FIRE-PFN median s / 1K
      train / infer (rank of 13): TabArena 0.0156 (1) / 0.0106 (4), TALENT 0.0116 (1) / 0.0119 (3),
      BeyondArena 0.0300 (1) / 0.0206 (4), RamanBench 0.0779 (1) / 0.0660 (4). Improvability
      10.99 / 20.67 / 10.87 / 56.70 (ranks 7 / 7 / 5 / 8). Open: results/runtime/ once array
      9474797 (f200 / f500) finishes, then rebuild without --skip-runtime.
