# -*- coding: utf-8 -*-
"""Minimal end-to-end demo that needs neither the web platform nor any released pack.

It does two things:

1. prints the decision thresholds and the evidence attached to them (`wheatgs_rules`);
2. builds two synthetic panels in a temporary directory and runs the genotype-only
   integration path (`wheatgs_integrate --a-matrix/--b-matrix`), i.e. the same code the
   platform calls, on data that anyone can regenerate here.

Run from the repository root:

    python examples/run_minimal.py

Exit code is 0 when both steps succeed.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import wheatgs_rules as R  # noqa: E402


def write_panel(path, ids, markers, X):
    """TSV: header = marker ids, first column = sample id, empty cell = missing call."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("id\t" + "\t".join(markers) + "\n")
        for name, row in zip(ids, X):
            cells = ["" if not np.isfinite(v) else str(int(v)) for v in row]
            fh.write(name + "\t" + "\t".join(cells) + "\n")


def main():
    print("== thresholds used by the decision layer")
    for name in ("PH_MAX", "KP_MIN", "MIN_ALIGN", "COV_MIN", "MERGE_MIN_GAIN"):
        value = getattr(R, name, None)
        if value is not None:
            print("   %-14s %s" % (name, value))
    ev = getattr(R, "EVIDENCE", None) or getattr(R, "evidence", None)
    if isinstance(ev, dict):
        for k in list(ev)[:4]:
            print("   evidence[%-10s] %s" % (k, str(ev[k])[:90]))
    else:
        print("   (evidence table is attached per threshold inside wheatgs_rules.py)")

    rng = np.random.default_rng(42)
    n_a, n_b = 60, 55
    shared = ["m%04d" % i for i in range(1200)]          # above MIN_ALIGN, so L2 can pass
    only_a = ["a%04d" % i for i in range(300)]
    only_b = ["b%04d" % i for i in range(300)]
    markers_a, markers_b = shared + only_a, shared + only_b
    ids_a = ["A%03d" % i for i in range(n_a)]
    ids_b = ["B%03d" % i for i in range(n_b)]
    Xa = rng.integers(0, 3, size=(n_a, len(markers_a))).astype(float)
    Xb = rng.integers(0, 3, size=(n_b, len(markers_b))).astype(float)
    Xa[rng.random(Xa.shape) < 0.05] = np.nan    # 5% missing, as in a delivered pack
    Xb[rng.random(Xb.shape) < 0.05] = np.nan

    tmp = tempfile.mkdtemp(prefix="wheatgs_demo_")
    pa, pb = os.path.join(tmp, "panel_a.tsv"), os.path.join(tmp, "panel_b.tsv")
    write_panel(pa, ids_a, markers_a, Xa)
    write_panel(pb, ids_b, markers_b, Xb)
    print("\n== synthetic panels written to %s" % tmp)
    print("   A: %d lines x %d markers | B: %d lines x %d markers | shared markers: %d"
          % (n_a, len(markers_a), n_b, len(markers_b), len(shared)))

    cmd = [sys.executable, os.path.join(ROOT, "scripts", "wheatgs_integrate.py"),
           "--a-matrix", pa, "--b-matrix", pb]
    print("\n== %s" % " ".join(os.path.basename(c) if c.startswith(ROOT) else c for c in cmd))
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if not out.stdout.strip().startswith("{"):
        print(out.stdout[-2000:])
        print(out.stderr[-2000:])
        return out.returncode or 1
    res = json.loads(out.stdout)
    print("   scope          :", res.get("scope"))
    print("   reason         :", res.get("reason"))
    for key in ("merge_ok", "cannot", "verdict"):
        if res.get(key) is not None:
            print("   %-14s : %s" % (key, res[key]))
    gates = res.get("gates") or {}
    for name in ("L1_phenotype", "L2_alignable", "L3_kinship", "L4_independent"):
        if name in gates:
            print("   %-14s : %s" % (name, gates[name]))
    gd = res.get("genotype_distance") or {}
    for k in ("n_kin_markers", "kp90", "fst", "nei", "mean_profile_r"):
        if k in gd:
            print("   %-14s : %s" % (k, gd[k]))
    if "phenotype_gate" in res:
        print("   phenotype_gate :", res["phenotype_gate"])

    print("\nDone. The same code path serves the platform; only the inputs differ.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
