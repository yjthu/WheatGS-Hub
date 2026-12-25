# Examples

`run_minimal.py` is the smallest runnable thing in this repository. It needs no released pack and no
platform service, only the code here and `numpy`.

```
python examples/run_minimal.py
```

What it does:

1. prints the decision thresholds and the evidence attached to each of them in `scripts/wheatgs_rules.py`;
2. writes two synthetic panels (60 lines × 1,500 markers and 55 × 1,500, 1,200 markers shared, 5% missing
   calls) into a temporary directory;
3. calls `scripts/wheatgs_integrate.py` on those two files, which is the same code path the platform runs when
   it decides whether two panels may be pooled;
4. prints the verdict: which gate decided, the kinship distribution (kp90), *F*ST, Nei and the mean marker-profile
   correlation.

With random genotypes the run is blocked at **L3 kinship** (`kp90 ≈ 0.03` against the 0.10 threshold), which is
the expected outcome and shows the refusal path rather than a happy one. Alignment passes because 1,200 shared
markers exceed the 1,000-marker minimum.

What the example does **not** show: model training, the benchmark ledger, or the figure panels. Those need the
released packs and the ledger, whose locations are listed in the top-level README.
