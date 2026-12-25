# Reproduction archive: Figures 3–6 (WheatGS-Hub)

This directory is a self-contained, runnable snapshot of the scripts, input tables and intermediate
data layers used to produce Figures 3–6 of the manuscript. It reproduces the published figure files
without retraining any model or rebuilding the genotype data packs.

## Run

```bash
PY=/path/to/python3.11 bash run_final.sh
```

The script runs from this directory and writes all outputs under `out/`:

1. creates `models/<panel>/` directories for the panel names listed in `models/index.tsv`;
2. rebuilds the Fig. 4 and Fig. 5–6 data layers with `scripts/fig4_data.py` and `scripts/fig5_data.py`
   (`WHEATGS_ACC_TAG=p2j`);
3. renders Figures 3–6 with `FIG_TITLES=0` (panel letters only) using the builders in `scripts/figbuild/`;
4. compares all 46 produced files against `expected_hashes.tsv` (SHA-256) and exits non-zero on any
   mismatch. A successful run prints `FINAL REPRO OK`.

## Requirements

Python 3.11 with numpy, pandas and matplotlib (see the repository's `requirements.txt`). Rendering runs
on a single machine; set `OMP_NUM_THREADS` to limit threading.

## Contents

```
run_final.sh             one-command reproduction entry
expected_hashes.tsv      SHA-256 of the 34 data-layer tables and 12 figure files (46 rows)
scripts/                 data-layer and figure scripts actually used
  fig4_data.py           Fig. 4 data layer (panels a-f and companion tables)
  fig5_data.py           Fig. 5-6 data layer (panels a-f, kp90 curve, verdicts)
  wheatgs_decide.py      decision-rule helper imported by fig5_data.py
  wheatgs_rules.py       threshold constants imported by fig5_data.py
  figbuild/              Fig. 3-6 builders (fig3_model_library.py, fig4_evaluation.py,
                         fig5_match.py, fig6_merge.py) and shared style modules
docs/                    input tables (cost, transfer, merge, environment, registry and panel metadata)
results/m2/              benchmark ledger m2_accuracy_analysis_p2j.tsv and environment baseline tables
models/                  index.tsv and index_summary.json
gsready/                 gs_core marker sets (40 packs) and folds.tsv for three query panels
work/_figbuild/data/     prerequisite tables and the 34 frozen data-layer tables
MANIFEST.tsv             size and SHA-256 of every file in this directory
```

## Inputs and provenance

| Group | Files | Used for |
|---|---|---|
| Benchmark ledger | `results/m2/m2_accuracy_analysis_p2j.tsv` | fold-level metrics behind Figures 3–6 |
| Cost and price | `docs/m2_cost_by_model.tsv`, `docs/m2_price_layers.tsv`, `docs/l1c_ranking_final_20261126.tsv` | Figures 4c, 4d |
| Transfer and retention | `docs/d6_transfer_effects.tsv`, `docs/fig5_t3_retention.tsv`, `docs/fig5_t4_transfer.tsv`, `docs/fig5_t5_borrow.tsv`, `docs/fig5_t6_borrow.tsv` | Figures 4e, 4f, 5c–5f |
| Merge and comparability | `docs/d6_panel_links.tsv`, `docs/d6_phenotype_comparability.tsv`, `docs/d6_merge_pair_matrix.tsv`, `docs/d6_decision_rule_summary.tsv`, `docs/panel_quality_tiers.tsv` | Figures 4, 6 |
| Environment | `results/m2/m2_env_baseline_summary.tsv`, `results/m2/m2_env_calibration_bound.tsv` | Figure 4f |
| Model library | `models/index.tsv`, `models/index_summary.json`, `results/m2/prebuilt_library_registry.tsv` | Figures 3, 5a–5b |
| Coverage sensitivity | `results/m2/m2_coverage_sensitivity_release.tsv` | Figure 3f |
| Decision tables | `docs/fig5_gate_sweep.tsv`, `docs/fig5_gradient_pairs.tsv`, `docs/fig5_merge_verdicts.tsv`, `docs/fig5_served.tsv`, `docs/fig5_threshold_sweep.tsv` | Figures 5, 6 |
| Other inputs | `docs/current_genome_versions.tsv`, `docs/m2_h2_reliability.tsv`, `work/_figbuild/data/fig_data_*.tsv`, `gsready/*_v1/gs_core/markers_gs_core.tsv`, `gsready/*_v1/folds.tsv` | helpers and panel metadata |

## Scope and notes

- Only reproduction of the data layers and figure files is covered; model training, genotype-panel
  assembly and the web service are outside this directory.
- The genotype matrices and phenotype tables themselves are distributed with the data release, not here;
  `gsready/` contains only the marker identifier sets and fold definitions needed by `fig5_data.py`.
- The benchmark ledger and per-panel model artifacts are fixed inputs; the scripts do not refit models.
