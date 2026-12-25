# Build commands and environment

## Environment

- Python 3.11 with numpy, pandas and matplotlib (versions compatible with the repository's
  `requirements.txt`).
- Environment variables used for the three steps:

```bash
export WHEATGS_ACC_TAG=p2j   # benchmark ledger: results/m2/m2_accuracy_analysis_p2j.tsv
export FIG_TITLES=0          # no panel titles inside figures; panel letters only
export OMP_NUM_THREADS=4
```

## 1. Data layer

```bash
python scripts/fig4_data.py     # -> work/_figbuild/data/fig4_*.tsv
python scripts/fig5_data.py     # -> work/_figbuild/data/fig5_*.tsv and fig6_d_kp90.tsv
```

`fig4_data.py` reads `results/m2/m2_accuracy_analysis_p2j.tsv` together with the cost, transfer,
merge, tier and environment tables under `docs/` and `results/m2/`. `fig5_data.py` reads the Fig. 5
decision tables under `docs/`, `models/index.tsv` and the `gs_core` marker sets under `gsready/`.
Before running `fig5_data.py`, the `models/<panel>/` directories must exist; `run_final.sh` creates
them from the `panel` column of `models/index.tsv` (the archived `models/` folder stores only the
index files).

## 2. Render Figures 3–6

```bash
mkdir -p out/Fig3 out/Fig4 out/Fig5 out/Fig6
python scripts/figbuild/fig3_model_library.py --root . --out out/Fig3
python scripts/figbuild/fig4_evaluation.py  --root . --out out/Fig4
python scripts/figbuild/fig5_match.py       --root . --out out/Fig5
python scripts/figbuild/fig6_merge.py       --root . --out out/Fig6
```

Each command writes `<stem>.pdf`, `<stem>.png` (400 dpi) and `<stem>.titles.json` to the output
directory. With `FIG_TITLES=0` the figures contain panel letters only (Fig. 3 A–H, Fig. 4 A–F,
Fig. 5 A–F, Fig. 6 A–E).

## 3. Verify

```bash
python - <<'PY'
import csv, hashlib, sys
bad = 0
for row in csv.DictReader(open("expected_hashes.tsv", encoding="utf-8"), delimiter="\t"):
    h = hashlib.sha256(open(row["path"], "rb").read()).hexdigest()
    if h != row["sha256"]:
        bad += 1; print("MISMATCH", row["path"])
print("expected_hashes:", "OK" if not bad else "%d mismatches" % bad)
sys.exit(bool(bad))
PY
```

`expected_hashes.tsv` covers 46 files: 34 data-layer tables (`work/_figbuild/data/fig4_*.tsv`,
`fig5_*.tsv`, `fig6_d_kp90.tsv`, `fig3e_panel.tsv`) and 12 figure files (4 PDF, 4 PNG, 4 titles.json).

## Notes

- All paths are relative to this directory; no absolute host path is required.
- The script expects the same Python environment for all steps; figure PDF metadata is deterministic,
  so identical inputs reproduce the published files byte for byte.
