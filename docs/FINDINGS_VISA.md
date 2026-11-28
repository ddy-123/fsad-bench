> Hand-written. Numbers come from `docs/results/visa/*.csv`; see Provenance at the end.
> This is the same protocol as the MVTec result, run on a different dataset. It is a
> **second evaluation**, not evidence of transfer learning — no weights are moved
> between datasets.

### 1. The method ranking flips on VisA

Image AUROC, mean over 5 categories × 3 seeds (`docs/results/visa/runs.csv`):

| k | patchcore | padim | meanfeat |
|---:|---:|---:|---:|
| 1 | 0.6132 | **0.6487** | 0.4811 |
| 2 | 0.6771 | **0.6843** | 0.4818 |
| 4 | **0.7351** | 0.7126 | 0.4813 |
| 8 | **0.7816** | 0.7356 | 0.4824 |
| 16 | **0.8100** | 0.7656 | 0.4810 |
| all | **0.8649** | 0.8243 | 0.4810 |

On MVTec, padim led at every shot count (by 4.7–5.9 points). On VisA the two cross
between `k = 2` and `k = 4`, and patchcore inverts the comparison at full shots by
**4.1 points**. Whatever made padim the safer method on the MVTec five, it does not
survive the move.

The slopes also separate here, which they did not on MVTec: going from `k = all` to
`k = 1` costs patchcore **25.2** points but padim only **17.6**. So the honest summary
is not "patchcore is better" — it is "patchcore starts lower, ends higher, and moves
faster": a level/slope trade-off that a single number cannot express.

At a 5 % false-alarm budget the same ordering holds, and both are weak: TPR@FPR5 at
`k = all` is **0.443** (patchcore) vs **0.347** (padim); at `k = 1` it is 0.155 vs
0.169. One anomaly image in six is caught, at best, when data is scarce.

### 2. VisA is harder, and the loss is not uniform

| dataset | patchcore | padim | meanfeat |
|---|---:|---:|---:|
| MVTec AD (5 classes) | 0.9404 | 0.9519 | 0.4869 |
| VisA (5 classes) | 0.8649 | 0.8243 | 0.4810 |

patchcore loses 7.6 points, padim 12.8, the floor 0.6. Per category
(`visa/runs.csv`, `k = all`):

| category | patchcore | padim | meanfeat |
|---|---:|---:|---:|
| candle | 0.9082 | 0.9045 | 0.5759 |
| cashew | 0.9119 | 0.8793 | 0.5630 |
| pcb1 | 0.8854 | 0.8371 | 0.5154 |
| macaroni1 | 0.8410 | 0.8007 | 0.3380 |
| capsules | **0.7782** | **0.6998** | 0.4125 |

`capsules` is the hard one on both methods, and the floor method collapses to 0.34–0.41
on the two pasta categories. If a reader takes one thing from this table it should be
that a 5-class average on VisA is not comparable to a 5-class average on MVTec — the
categories were not chosen to match difficulty.

### 3. The failure-hypothesis tests partly replicate, and that is the interesting part

`python -m fsad badcase` on the uncapped VisA export (22922 bad cases, 45 configurations)
versus the same run on MVTec (`docs/results/visa/BADCASE_REPORT.md`,
`docs/BADCASE_REPORT.md`):

| hypothesis | MVTec | VisA |
|---|---|---|
| H1 misses are near-misses | rejected (38.4 %) | rejected (42.1 %) |
| H2 `mask_hit` orders misses by distance | **supported** (effect 0.34) | **rejected** (effect 0.03) |
| H3 misses concentrate in defect types | rejected | inconclusive (1 defect type, by construction) |
| H4 false positives concentrate in categories | rejected | rejected |

H1 replicates: on both datasets the misses are *not* mostly "just under the line".
H2 does not: the weak ordering that `mask_hit_rate` carries on MVTec is absent on VisA.
That is the correct use of a cross-dataset check — it downgrades a single-dataset
observation from a property to a coincidence, which is exactly what the MVTec number
alone could not tell us.

H3 is skipped on VisA because a category with one defect type cannot show
concentration, and the tool says so instead of reporting a chi-square on a single bin.

### 4. What this does *not* show

- **No transfer of any kind is measured.** "Cross-dataset" here means the same protocol
  and the same knobs (`configs/visa_5cls.yaml` is identical to the MVTec config except
  the dataset). Nothing is trained on one dataset and evaluated on another.
- **The categories are not difficulty-matched**, so the 7.6 / 12.8 point drops mix a
  dataset effect with a category-selection effect.
- **patchcore still runs at the published bank budget** (1 % of patches) and without
  k-NN reweighting, so the absolute numbers are not comparable to the paper's VisA row.
- **Test normals are only 50–100 per category**, so TPR@FPR5 keeps its 5 %-resolution
  problem from `docs/FINDINGS.md` (known limitation 2).

### Provenance

| Claim | Source |
|---|---|
| VisA tables, per category, TPR | `docs/results/visa/runs.csv` (+ `config_used.yaml`) |
| VisA integrity (0 dup / 0 leak / 0 missing masks) | `docs/results/visa/integrity.md` |
| hypothesis verdicts | `docs/results/visa/BADCASE_REPORT.md` |
| MVTec comparison numbers | `docs/results/runs.csv`, `docs/BADCASE_REPORT.md` |
