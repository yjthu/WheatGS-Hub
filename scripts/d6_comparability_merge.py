# -*- coding: utf-8 -*-
"""Rebuild a COMPLETE phenotype-comparability table under the v2 rule.

Why this exists
---------------
The v1 table (git 6cac7bd) carried the measured merge effects (`delta`, `kp90`,
`r_base`) together with a raw Cohen's d computed on a *representative column*
per trait. On 2026-11-15 the phenotype side was recomputed under a stricter
rule -- compare the **same environment column** on both sides, and refuse when
either side has fewer than 25 lines -- but the effects were dropped in that
rewrite, which left `d6_merge_answers.py` and `wheatgs_decide.py` reading
columns that no longer existed (silently: `_num(r.get(...))` returns None, so
every gate answered `cannot_tell`).

This script re-joins the two halves:

    rule / abs_d_new / ks_z_new   <- docs/d6_phenotype_comparability.tsv (v2)
    delta / kp90 / r_base / ...   <- git 6cac7bd:docs/d6_phenotype_comparability.tsv

and writes one table whose `abs_cohen_d` and `ks_z` hold the **v2** values for
R3 rows (the old ones are kept as `abs_cohen_d_v1` / `ks_z_v1`), so downstream
readers keep their column names while getting the corrected numbers.

Rules (verified against the v2 table, 252 / 430 / 174):
    R3                 same-named column on both sides, min(n_t, n_d) >= 25
    R3_too_few         same-named column exists, min(n_t, n_d) <  25
    R4_not_comparable  no same-named column

Outputs
-------
docs/d6_phenotype_comparability.tsv        the complete table (856 rows)
logs/d6_comparability_merge.json           counts and the join audit
"""
import json
import subprocess
import tempfile
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(__file__).resolve().parents[1]
DOCS = B / "docs"
LOGS = B / "logs"
KEYS = ["trait_token", "target", "donor"]


def git_version(path="docs/d6_phenotype_comparability.tsv", rev="6cac7bd"):
    txt = subprocess.run(["git", "show", "%s:%s" % (rev, path)],
                         cwd=str(B), capture_output=True, check=True).stdout
    tmp = Path(tempfile.gettempdir()) / "_comp_v1.tsv"
    tmp.write_bytes(txt)
    return pd.read_csv(tmp, sep="\t")


def main():
    v1 = git_version()
    v2 = pd.read_csv(DOCS / "d6_phenotype_comparability.tsv", sep="\t")

    print("v1 rows %d | v2 rows %d" % (len(v1), len(v2)))
    k1 = set(map(tuple, v1[KEYS].values))
    k2 = set(map(tuple, v2[KEYS].values))
    assert k1 == k2, ("key mismatch: v1-only %d, v2-only %d"
                      % (len(k1 - k2), len(k2 - k1)))
    assert not v1.duplicated(KEYS).any() and not v2.duplicated(KEYS).any()

    out = v1.merge(v2[KEYS + ["rule", "col_t", "col_d", "abs_d_new", "ks_z_new",
                              "old_abs_d", "old_ks_z"]],
                   on=KEYS, how="inner", validate="one_to_one")
    assert len(out) == len(v1) == 856

    out["abs_cohen_d_v1"] = out["abs_cohen_d"]
    out["ks_z_v1"] = out["ks_z"]
    m = out["rule"] == "R3"
    out.loc[m, "abs_cohen_d"] = out.loc[m, "abs_d_new"]
    out.loc[m, "ks_z"] = out.loc[m, "ks_z_new"]
    # cohen_d carries the sign; keep v1's sign and take v2's magnitude
    sign = np.sign(out["cohen_d"].fillna(0.0)).replace(0, 1.0)
    out.loc[m, "cohen_d"] = sign[m] * out.loc[m, "abs_d_new"]

    n_r3 = int(m.sum())
    n_pass = int((out.loc[m, "abs_cohen_d"] < 0.20).sum())
    print("R3 %d | pass |d|<0.20 %d | too_few %d | not_comparable %d"
          % (n_r3, n_pass,
             int((out["rule"] == "R3_too_few").sum()),
             int((out["rule"] == "R4_not_comparable").sum())))
    assert n_r3 == 252 and n_pass == 186

    # the effects must survive the join
    for c in ("delta", "kp90", "r_base"):
        assert out[c].notna().all(), c

    order = [c for c in v1.columns] + ["rule", "col_t", "col_d", "abs_d_new",
                                       "ks_z_new", "abs_cohen_d_v1", "ks_z_v1"]
    out = out[order]
    out.to_csv(DOCS / "d6_phenotype_comparability.tsv", sep="\t", index=False)

    LOGS.mkdir(exist_ok=True)
    json.dump(dict(rows=int(len(out)), r3=n_r3, r3_pass=n_pass,
                   r3_too_few=int((out["rule"] == "R3_too_few").sum()),
                   r4=int((out["rule"] == "R4_not_comparable").sum()),
                   v1_rows=int(len(v1)), v2_rows=int(len(v2))),
              open(LOGS / "d6_comparability_merge.json", "w"), indent=1)
    print("written", DOCS / "d6_phenotype_comparability.tsv")


if __name__ == "__main__":
    sys.exit(main())
