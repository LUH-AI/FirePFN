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
- [ ] Release checkpoint: `python dev/export_release.py <131 e140 .cpkt> fire-pfn.ckpt` writes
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
      (FIRE-PFN = 131 e140) to 1.8e-15; TabArena-Lite smoke on B300 matches the paper rows (|dAUC| <= 1.7e-4).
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
      `firepfn.eval.tabarena` (--no-target-encode = shipped-results protocol). CPU check
      job_queue/staged/release_trace/check_te_encoding.py: model input bit-identical to research
      HighCardTargetEncodeWrapper(500, skip_datetime) + SklearnCatWrapper on 2 synthetic + 10
      BeyondArena tables. Open: shipped FIRE-PFN rows in results/ are WITHOUT te (131 e140,
      ordinal only) -- rerun with te500 (and f_classif_sub?) before the paper numbers are final,
      or keep both rows; the classifier itself (numeric input) is unchanged.
- [x] ID guard (user, 2026-11-23; research HydraPFN_135_e130_fsub_te500_idguard):
      TargetEncodedClassifier(skip_id_like=True, id_lift=0.8, id_min_rows=2.0) by default --
      entity-ID-like columns stay ordinal. CLI --no-id-guard. check_te_encoding.py (research
      wrapper with skip_id_like=True): bit-identical on 2 synthetic (with an entity-ID column) + 11
      BeyondArena tables incl. amex (customer_ID: 4157 levels, 12 rows/level, lift 1.0 -> kept
      ordinal; target-encoded without the guard). Not ported: IdColumnDropWrapper (_dropid).
- [x] Default feature_selection = "f_classif_sub" (user decision 2026-11-23): ANOVA F on <= 20k
      stratified rows, seed random_state=42 as in research (HydraPFNClassifier2). Shipped
      results/ used "f_classif"; differs only on tables with > 200 features and > 20k rows.
- [x] Cross-attention temperature cap REMOVED from the release (user, 2026-11-23): no
      len_temp_max_ctx parameter, no len_temp_n_max in CrossAttention. Reason: paired results
      show no benefit -- 133 e190 tcap32k vs none +0.0012 BeyondArena (22 tasks, 12/10), -0.0004
      TALENT; 131 v2 vs fsub-only ~0; all within the rerun noise of identical settings
      (131 ref vs f_classif). Open: one TALENT task differs by 0.06 AUC
      between two runs of identical settings -- investigate before final paper numbers.
- [ ] Paper plots in the research repo use 133 e110 as FIRE-PFN (display_names.py); switch to 131 e140.
- [ ] Classifier defaults: decide after the v2_eval pool (f_classif_sub, len_temp_max_ctx, extra_trees_fast).
