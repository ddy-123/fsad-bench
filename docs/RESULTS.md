# Results

**No real results yet.** This file is overwritten by `python -m fsad report` once the
sweep has been run on a real dataset. Until then it documents what is expected to land
here and what each number has to be paired with.

## How to produce it

```bash
python -m fsad --config configs/mvtec_5cls.yaml check    # integrity gate, must exit 0
python -m fsad --config configs/mvtec_5cls.yaml eval     # -> runs.csv + by_defect.csv + badcases.csv
python -m fsad --config configs/mvtec_5cls.yaml bench    # -> docs/results/bench_*.csv
python -m fsad report                                    # -> this file + docs/figures/
```

## The four numbers this project exists to produce

1. **Cold-start curve** — image AUROC for each method at
   `k = 1, 2, 4, 8, 16, all`, mean ± std over 3 seeds × 5 categories.
   The finding to state is the *slope*: how many AUROC points are lost between
   `k = 16` and `k = 1`, and which method loses them slowest.
2. **Failure attribution** — two tables, both generated from `by_defect.csv`:
   the texture-vs-object split (do texture classes collapse first under a low shot
   budget?) and a per-defect-type table (which specific defect is being missed?).
   `badcases.csv` is where the *why* comes from: a missed defect with a high
   `mask_hit_rate` is an aggregation failure, not a feature failure.
3. **Cost of the coreset** — bank size and memory versus AUROC, at
   `coreset_ratio ∈ {0.001, 0.01, 0.1}`. The trade-off is the deliverable, not a
   single point.
4. **Deployment split** — per-image latency of feature extraction versus memory-bank
   search, torch CPU/GPU versus ONNX Runtime CPU/GPU, plus ONNX parity.

## Rules for filling this in

- Every cell must trace to a row in `docs/results/runs.csv` and a config in
  `docs/results/config_used.yaml`. No number typed by hand.
- No paper value (PatchCore 99.1, PaDiM 97.5) is quoted as this project's result.
  Reporting a reproduction gap is worth more than a borrowed number.
- Negative results stay in. If `meanfeat` matches PatchCore on some category, that is
  a finding about the category, not an embarrassment.
