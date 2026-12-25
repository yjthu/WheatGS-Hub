# WheatGS-Hub — analysis code

Code accompanying *WheatGS-Hub: a comprehensive data resource and analytical platform for wheat genomic selection*.

The code reproduces the panels, the benchmark tables and the figures of the paper.

## Environment

Python 3.11 (developed on 3.11.18). Install with

```
pip install -r requirements.txt
```

`fig7_platform_run.py` and
`fig7_platform_h2.py` call the platform layer (`tool_runner` and its training modules), which is part of the web
service rather than of this analysis repository; without it these two scripts cannot run end to end, and the
committed outputs listed below are the ones used in the paper.

## Quick start

```
pip install -r requirements.txt
python examples/run_minimal.py      # no pack, no platform service needed
```

The example prints the decision thresholds and then runs the pooling decision on two synthetic panels, so the
refusal path can be inspected without any data download. See `examples/README.md`.

## Layout

```
scripts/                     analysis and tool entry points
scripts/figbuild/            one builder per figure panel set
```

Scripts are run from the repository root and take the pack root explicitly, e.g.
`python scripts/figbuild/fig1_overview.py --root . --out work/fig1`.

## What each script produces

| Output | Script(s) | Notes |
|---|---|---|
| Fig. 1 | `figbuild/fig1_overview.py` | reads the pack manifests and the panel inventory |
| Fig. 2 | `figbuild/_build_fig2_data.py`, `figbuild/_build_fig2_ld_bins.py`, `figbuild/_build_gsp.py`, `figbuild/fig2_governance.py` | data build, then draw |
| Fig. 3 | `figbuild/_build_fig3_acceptance.py`, `figbuild/fig3_model_library.py` | acceptance curves then panels |
| Fig. 4 | `fig4_data.py`, `figbuild/fig4_evaluation.py` | `fig4_data.py` rebuilds the panel tables from the benchmark ledger and `docs/` inputs; the builder draws panels a–f |
| Fig. 5 | `fig5_data.py`, `figbuild/fig5_match.py` | `fig5_data.py` rebuilds the match tickets from the ledger and `docs/` inputs; the builder draws panels a–f |
| Fig. 6 | `fig5_data.py`, `figbuild/fig6_merge.py` | `fig5_data.py` also rebuilds the merge ledger; the builder draws panels a–e |
| Fig. 7 | `fig7_platform_run.py --panel d1|d2`, `fig7_platform_h2.py`, `fig7_v9_qcjson.py`, `figbuild/fig7a_workflow.py`, `figbuild/fig7_v4_panels.py`, `figbuild/fig7_v4_compose.py`, `figbuild/fig7_tight_compose.py` | the platform runs come first and `fig7_v9_qcjson.py` runs after `fig7_v9_post.py`; `fig7_tight_compose.py` crops the blank margins of the panel files in `figbuild/src/` and stacks them into the 180 x 158.2 mm figure in `figbuild/out/` |
| Fig. S1 | `figbuild/figS1_assets.py` (data: `figS1_data.py`) | outputs `FigS1_assets` |
| Fig. S2 | `figbuild/figS2_phenotype.py` (data: `figS2_data.py`, `figS2_gp502_extract.py`) | outputs `FigS2_phenotype` |
| Fig. S3 | `figS3_selection.py` (in `scripts/`, alongside `figbuild/`) | outputs `FigS3_dnngp`; hyperparameter selection |
| Fig. S4 | `figbuild/figS4_coverage.py` (data: `figS4_data.py`) | outputs `FigS4_coverage` |
| Fig. S5 | `figbuild/figS4_criteria.py` | the builder keeps an earlier `figS4` file name; it outputs Fig. S5 (`FigS5_criteria` in the submission) |
| Fig. S6 | `figbuild/figS6_bc.py`, `figbuild/figS6_de.py`, `figbuild/figS6_compose.py` | panels then compose |

DNNGP is run through a PyTorch reimplementation (`dnngp_torch.py`, `dnngp_train.py`) of the published Keras/TensorFlow network, with the same layers, preprocessing and optimizer settings.

Tooling shared by the figures: `figbuild/figstyle.py`, `figbuild/icons.py`,
`figbuild/publication_typography.py`, `figbuild/basemap_conus.py`.

Analysis entry points behind the text: `wheatgs_rules.py` (thresholds with evidence), `wheatgs_decide.py`,
`wheatgs_match.py`, `wheatgs_integrate.py`, `wheatgs_route.py`, `library_selection.py`,
`model_lib.py`, `m2_p2_main.py`, `m2_p1_models.py`,
`m2_p2_solvers.py`, `m2_models.py`, `m2_p0_smoke.py`, `m2_p1_pilot.py`, `dnngp_torch.py`, `dnngp_train.py`,
`d6_comparability_merge.py`, `d6_structure.py`, `d6_panel_links.py`, `figS6_v3_rerun.py`.

## Inputs

* **GS-ready packs** (matrices, marker lists, phenotype tables, manifests, QC reports): distributed with the
  data release, not with this code. Each pack README and manifest state the source of every file.
* **Benchmark ledger** (`results/m2/`): per-fit records behind Figs. 3–4 and Tables S4–S7.
* **External panels**: D1 (Dryad `10.5061/dryad.vx0k6dk3p`, CC0 1.0) and D2 (Zenodo `10.5281/zenodo.23162912`,
  CC BY 4.0); for Fig. S6, the maize panel comes from the Zenodo record accompanying the cropGBM study
  (`10.5281/zenodo.5431934`) and the rice and soybean panels from EasyGeSe (Zenodo `10.5281/zenodo.15348871`).

## Paths

Nothing in this repository hard-codes an absolute path. Every location is resolved from the file that uses it
(`Path(__file__).resolve().parents[1]`), and the web-service checkout — the only input that cannot be guessed — is
taken from an environment variable:

```
export WHEATGS_PLATFORM_ROOT=/path/to/platform/checkout   # only needed by fig7_platform_*.py, figS6_v3_rerun.py
```

Outputs are written under the repository itself (`work/`, `figures/`), which are ignored by git.

## Notes for re-running

1. Packs store dosage as 0/1/2 with missing cells as NaN (`float32`). Means over markers must use `nanmean`;
   `mean()` silently contaminates a column.
2. D1 was scored on a `+1` shift (deposited −1..1 mapped to 0..2) before entering the platform; without the
   shift, 16% of cells are read as missing and dosages are halved.
3. D2 phenotype rows were re-ordered to genotype order by material ID; the two source tables agree at only
   2 of 142 positions.
4. DNNGP ran 200 epochs for the library and 30 epochs for the external-panel and cross-species tests; the two
   are not interchangeable when quoting absolute accuracy.
5. Figures are written as vector PDF with a fixed creation date, so a re-run reproduces the published files
   byte for byte when the inputs are identical.

## Licence

Code: MIT (see `LICENSE`). The released data packs and the external datasets keep their own licences.

The builder and output name of each figure are also listed in `scripts/figbuild/FIGURE_MAP.tsv`.
