#!/usr/bin/env bash
# Reproduction entry -- WheatGS-Hub Figures 3-6
# Usage:  bash run_final.sh          (override interpreter with PY=/path/to/python)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"
cd "$HERE"

export WHEATGS_ACC_TAG=p2j
export FIG_TITLES=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

echo "== [0] prepare panel directories expected by fig5_data =="
"$PY" - <<'PY'
import csv, os
os.makedirs("models/_index", exist_ok=True)
with open("models/index.tsv", encoding="utf-8") as fh:
    for r in csv.DictReader(fh, delimiter="\t"):
        os.makedirs(os.path.join("models", r["panel"]), exist_ok=True)
print("models/ panel dirs ready")
PY

echo "== [1] rebuild the Fig. 4 / Fig. 5-6 data layer =="
"$PY" scripts/fig4_data.py
"$PY" scripts/fig5_data.py

echo "== [2] render Figs. 3-6 (panel titles off; letters only) =="
mkdir -p out/Fig3 out/Fig4 out/Fig5 out/Fig6
"$PY" scripts/figbuild/fig3_model_library.py --root . --out out/Fig3
"$PY" scripts/figbuild/fig4_evaluation.py  --root . --out out/Fig4
"$PY" scripts/figbuild/fig5_match.py       --root . --out out/Fig5
"$PY" scripts/figbuild/fig6_merge.py       --root . --out out/Fig6

echo "== [3] compare outputs with expected_hashes.tsv =="
"$PY" - <<'PY'
import csv, hashlib, sys
bad = 0; n = 0
with open("expected_hashes.tsv", encoding="utf-8") as fh:
    for row in csv.DictReader(fh, delimiter="\t"):
        p = row["path"]
        try:
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        except FileNotFoundError:
            print("MISSING", p); bad += 1; continue
        n += 1
        if h != row["sha256"]:
            bad += 1; print("MISMATCH", p, h[:12], row["sha256"][:12])
print("hash check: %d/%d files match, %d mismatches" % (n - bad, n, bad))
sys.exit(1 if bad else 0)
PY
echo "FINAL REPRO OK"
