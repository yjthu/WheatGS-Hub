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
| Fig. 4 | `figbuild/fig4_evaluation.py` | reads the benchmark ledger |
| Fig. 5 | `figbuild/fig5_match.py` | reads the match tickets |
| Fig. 6 | `figbuild/fig6_merge.py` | reads the merge ledger |
| Fig. 7 | `fig7_platform_run.py --panel d1|d2`, `fig7_platform_h2.py`, `fig7_v9_qcjson.py`, `figbuild/fig7a_workflow.py`, `figbuild/fig7_v4_panels.py`, `figbuild/fig7_v4_compose.py`, `figbuild/fig7_tight_compose.py` | platform runs first; `fig7_v9_qcjson.py` must run after `fig7_v9_post.py`; `fig7_tight_compose.py` crops the blank bands of the panel PDF/PNG files placed in `figbuild/src/` and stacks them into the final 180 x 157.7 mm figure in `figbuild/out/` |
| Fig. S1 | `figbuild/figS1_assets.py` (data: `figS1_data.py`) | writes `FigS1_assets` |
| Fig. S2 | `figbuild/figS2_phenotype.py` (data: `figS2_data.py`, `figS2_gp502_extract.py`) | writes `FigS2_phenotype` |
| Fig. S3 | `figS3_selection.py` (repository root, not `figbuild/`) | writes `FigS3_dnngp`; do not use the archived `figS3_service.py` |
| Fig. S4 | `figbuild/figS4_coverage.py` (data: `figS4_data.py`) | writes `FigS4_coverage` |
| Fig. S5 | `figbuild/figS4_criteria.py` | writes `FigS4_criteria.pdf`; renamed to `FigS5_criteria` on delivery |
| Fig. S6 | `figbuild/figS6_bc.py`, `figbuild/figS6_de.py`, `figbuild/figS6_compose.py` | panels then compose |

Tooling shared by the figures: `figbuild/figstyle.py`, `figbuild/icons.py`,
`figbuild/publication_typography.py`, `figbuild/basemap_conus.py`.

Analysis entry points behind the text: `wheatgs_rules.py` (thresholds with evidence), `wheatgs_decide.py`,
`wheatgs_match.py`, `wheatgs_integrate.py`, `wheatgs_route.py`, `library_selection.py`,
`model_lib.py`, `m2_p2_main.py`, `m2_p1_models.py`,
`m2_p2_solvers.py`, `m2_models.py`, `m2_p0_smoke.py`, `m2_p1_pilot.py`, `dnngp_torch.py`,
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

Outputs go under the repository itself (`work/`, `figures/`), which are ignored by git.

## Conventions that must be respected when re-running

1. Packs store dosage as 0/1/2 with missing cells as NaN (`float32`). Means over markers must use `nanmean`;
   `mean()` silently contaminates a column.
2. D1 was scored on a `+1` shift (deposited −1..1 mapped to 0..2) before entering the platform; without the
   shift, 16% of cells are read as missing and dosages are halved.
3. D2 phenotype rows were re-ordered to genotype order by material ID; the two source tables agree at only
   2 of 142 positions.
4. DNNGP ran 200 epochs for the library and 30 epochs for the external-panel and cross-species tests; the two
   are not interchangeable when quoting absolute accuracy.
5. Figures are emitted as vector PDF with a fixed creation date, so a re-run reproduces the delivered bytes when
   the inputs are identical.

## Licence

Code: MIT (see `LICENSE`). The released data packs and the external datasets keep their own licences.


Builder-to-output mapping is authoritative in `scripts/figbuild/FIGURE_MAP.tsv`; legacy builders were archived under `scripts/figbuild/_archive_20261219/` on the build machine and must not be used for figures.
