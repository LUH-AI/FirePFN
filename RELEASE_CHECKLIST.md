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
- [ ] Open: extra_trees_fast instead of f_classif_sub (HydraPFN_135_final_etfast, running on
      ai-n011; 135 e130 etfast: RamanBench +0.023 AUC). Switching would need a rebuild of results/.
- [ ] Open: TabArena-Lite smoke + dev/export_release.py PASS on the 135 e250 release checkpoint.
