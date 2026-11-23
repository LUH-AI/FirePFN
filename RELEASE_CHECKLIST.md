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
- [ ] Paper plots in the research repo use 133 e110 as FIRE-PFN (display_names.py); switch to 131 e140.
- [ ] Classifier defaults: decide after the v2_eval pool (f_classif_sub, len_temp_max_ctx, extra_trees_fast).
