> Hand-written. Every number below is read from the CSVs listed in
> **Provenance** at the end; none of it is typed in from memory.

### 1. Cold start: identical slopes, a near-tie, and a floor below chance

Image AUROC and TPR@FPR5, mean over 5 categories × 3 seeds (`docs/results/runs.csv`,
the main run at the shipped read-out: mean of the top 1 % of patch scores):

| k | patchcore AUROC | padim AUROC | meanfeat AUROC | patchcore TPR@5 % | padim TPR@5 % |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.6364 | 0.6416 | 0.4889 | 0.305 | 0.257 |
| 2 | 0.6865 | 0.6905 | 0.4807 | 0.381 | 0.328 |
| 4 | 0.7401 | 0.7468 | 0.4964 | 0.456 | 0.443 |
| 8 | **0.7784** | 0.7749 | 0.4819 | 0.523 | 0.451 |
| 16 | 0.8086 | 0.8208 | 0.4862 | 0.509 | 0.594 |
| all | 0.9404 | 0.9519 | 0.4869 | 0.760 | 0.799 |

**The two methods are the same curve.** Going from `k = all` to `k = 1` costs 30.4
AUROC points for patchcore and 31.0 for padim — six tenths of a point apart. Below
full shots they sit within 4.4 points of each other, and at `k = 8` patchcore is
actually ahead (0.7784 vs 0.7749). The clean statement is: **on four of five
categories the choice of method does not matter until the data runs out; what
matters is that the memory bank has enough patches to be a bank at all.** §3 prices
that.

**At the operating point that matters, both are weak.** A line rejecting at a 5 %
false-alarm budget catches 30.5 % of defects with one normal image and 76 % with all
of them. The `k = 1` corners (0.636 AUROC, 0.305 TPR) are the region a "few-shot"
claim lives in, and it is the region where every method here fails.

**The floor is now below chance, and that is a finding about the read-out.** The
mean-feature baseline averages 0.4869 across all shots — worse than random ranking.
Its *pixel* AUROC is fine (0.77); what fails is the image-level statistic. This is
the cleanest evidence that the read-out rule is a modelling choice with a price:
the same rule that lifts patchcore by 15 points on `grid` costs the floor method 3.2.

### 2. Attribution: the gap is one category, and the read-out is the lever

Per-category image AUROC at `k = all` (`runs.csv`):

| category | patchcore | padim | meanfeat |
|---|---:|---:|---:|
| bottle | 1.0000 | 0.9968 | 0.5452 |
| metal_nut | 0.9987 | 0.9671 | 0.5562 |
| transistor | 0.9733 | 0.9871 | 0.5021 |
| screw | 0.8882 | 0.8668 | 0.4105 |
| grid | **0.8415** | **0.9415** | 0.4202 |

patchcore wins bottle (+0.3), metal_nut (+3.2) and screw (+2.1), loses transistor
(−1.4) and grid (−10.0). **The entire method difference is `grid`**, and it is
worth remembering that the category average hides a method that is at 0.97–1.00 on
three classes.

**What is missed** (one-vs-normal AUROC at `k = all`, `by_defect.csv`): the worst
six are grid/glue 0.644, screw/thread_side 0.802, grid/thread 0.847,
screw/manipulated_front 0.854, grid/broken 0.888, grid/bent 0.901. Every bottle
defect type is at 1.000. Thin, low-contrast, low-area defects; large structure and
colour breaks are solved at every shot count. Each cell rests on 10–25 images, so
the ordering inside the tail is noisy — the "0.64–0.90" vs "1.00" gap is not.

**The read-out experiment (this is the one intervention that worked).** The image
score used to be `max` over patches. Comparing the two read-outs at `k = all`,
same features, same bank, same thresholds rule:

| category | patchcore max | patchcore top-1 % | Δ | padim max | padim top-1 % | Δ |
|---|---:|---:|---:|---:|---:|---:|
| bottle | 1.0000 | 1.0000 | 0.0 | 0.9913 | 0.9968 | +0.6 |
| metal_nut | 0.9982 | 0.9987 | +0.1 | 0.9410 | 0.9671 | +2.6 |
| transistor | 0.8996 | 0.9733 | **+7.4** | 0.9757 | 0.9871 | +1.1 |
| screw | 0.8459 | 0.8882 | +4.2 | 0.8548 | 0.8668 | +1.2 |
| grid | 0.6912 | 0.8415 | **+15.0** | 0.9290 | 0.9415 | +1.3 |

(archived max read-out: `docs/results/agg_max/`; shipped read-out: `runs.csv`.)
TPR@FPR5 moves with it: patchcore 0.598 → 0.760, with transistor 0.350 → 0.792 and
grid 0.345 → 0.632. The mechanism is that a single patch decides the image score
under `max`, so a few unusual **normal** images lift the threshold; averaging the
top 11 patches makes the normal tail shorter. padim barely moves because its score
map is already smooth — which is the expected signature if this explanation is right.

**A diagnostic that has been re-read three times, and the last reading is the useful one.**
`badcases.csv` records `mask_hit_rate`: the share of the ground-truth mask above the pixel
threshold. Misses with a high hit rate were first read as "aggregation failures — the bank
saw it, the score lost it". That reading motivated the read-out experiment above, and the
read-out change delivered (+5.3 AUROC overall, +15.0 on grid). But it does not work as a
*progress metric*: the share of misses with `mask_hit_rate ≥ 0.8` at `k = all` was 75.7 %
under `max` and **73.2 % under the shipped read-out**, even though AUROC rose 5.3 points.

That much still stands. What does not stand is the stronger claim I wrote next — that the
column carries no ordering information at all. It was based on the **capped** export
(`--badcase-cap 30`), which keeps the highest-scoring misses and therefore compresses
exactly the difference being measured. On an uncapped export
(`docs/results/analysis/`, 1728 misses over 45 configurations) the ordering is real:

| misses at `k = all` | method | n (hot) | n (rest) | median score / threshold | effect | verdict |
|---|---|---:|---:|---:|---:|---|
| `mask_hit ≥ 0.8` vs rest | patchcore | 257 | 53 | **0.880 vs 0.818** | +0.34 | supported (p < 1e-4) |
| same | padim | 216 | 68 | 0.901 vs 0.842 | +0.34 | supported |
| same | meanfeat | 57 | 978 | 0.921 vs 0.953 | −0.24 | rejected |

So: a **weak but real** signal, plus one strong caveat — it is weak enough that the two
thresholds still live on different scales (image threshold = 95th percentile of normal
*maxima*, pixel threshold = 95th percentile of normal *pixels*, 1.4–2.9× apart), so any real
defect lights up much of its mask regardless. Read it as a soft ordering inside one export,
never as a scoreboard for whether a fix worked, and never from a capped file.

**Misses are not near-misses.** A related idea — that the failures are mostly "just under
the line" — is rejected: only **38.4 %** of patchcore's misses (119/310, 95 % CI
33.1–43.9 %) sit within 10 % of the threshold, and the share is nearly the same for padim
(43.7 %). The pooled figure of 68 % is an artefact of mixing in the floor method, whose
scores barely vary so every one of its misses looks like a near-miss.

**Where the remaining headroom actually is: the descriptor.** An earlier version of this
section said it was "aggregation and threshold calibration". The aggregation half was
right and has been taken (+5.3 points). The calibration half was wrong: relaxing the
threshold by 5 % (≈ FPR 10 %) recovers only 15.3 % of the high-hit misses and 8.3 % of the
rest. So the misses are not marginal, and the two cheap feature-side levers — more bank,
higher resolution — are both rejected in the table below. §5 of `docs/BADCASE_REPORT.md`
now runs these four hypotheses as a script rather than by hand, with the decision rules
declared in `src/fsad/badcase.py` before the numbers are looked at.

**Explanations tested and rejected** — kept because a rejected hypothesis is a
result:

| hypothesis | test | outcome |
|---|---|---|
| bank coverage: grid needs more prototypes | grid, `coreset_ratio` 0.1 / 0.3 / 1.0 (bank 2703 / 8109 / 27031) | **rejected** — AUROC 0.691 → 0.670 → 0.656; more bank is slightly *worse* |
| resolution: glue is sub-patch at 256 px | grid at `image_size` 512 | **not supported** — grid 0.691 → 0.737, but glue only 0.479 → 0.584 (pre-registered bar was 0.70), and the bank doubled at the same time, so resolution is not isolated |
| positional misalignment of the grid lattice | ±1 patch shift of the score map | **untestable as designed** — the image score is a max, and `min_over_shift(max) ≡ max`, so the test was a no-op; needs bank positions exported |
| the missing k-NN reweighting explains the grid gap | Eq. 7 of the PatchCore paper implemented as written (denominator over the winning patch's *bank* neighbours), b = 3 and b = 9, same features and bank | **rejected** — it makes every category worse: mean AUROC 0.8870 (plain max) → 0.8607 (b=3) / 0.8737 (b=9), grid 0.6912 → 0.6469 / 0.6605, TPR@FPR5 0.598 → 0.532 / 0.558 |

On that last row: the `max` column of the check reproduces the archived max read-out to four
decimals (0.8870), so the refit is the same bank the benchmark used — the loss is a property
of the reweighting, not of a mis-built bank. Two caveats keep this from being a verdict on
the paper: the text does not pin down `b` (it is a hyperparameter, and the recipe is tuned
around a much larger bank than the 1 % this project uses), and a faithful comparison would
need their full bank and their published defaults. What it does establish is that **adding
the missing term does not close the gap this project was chasing**, which is why it stays a
documented deviation rather than becoming an implementation.

### 3. Cost of the coreset: the capacity curve is much flatter than it looked

Main run is `coreset_ratio 0.1` (× 0.1 subsample = 1 % of all patches, the published
budget). The smaller arms are `docs/results/coreset/{0.001,0.01}/runs.csv`:

| k | bank (0.001 / 0.01 / 0.1) | AUROC 0.001 | AUROC 0.01 | AUROC 0.1 |
|---:|---|---:|---:|---:|
| 1 | 1 / 1 / 10 | 0.5047 | 0.5047 | 0.6364 |
| 2 | 1 / 2 / 20 | 0.4708 | 0.4285 | 0.6865 |
| 4 | 1 / 4 / 41 | 0.4373 | 0.5515 | 0.7401 |
| 8 | 1 / 8 / 82 | 0.4703 | 0.6536 | 0.7784 |
| 16 | 2 / 16 / 164 | 0.4717 | 0.7174 | 0.8086 |
| all | 25 / 251 / 2511 | 0.7727 | 0.9238 | 0.9404 |
| memory at `k = all` | 0.14 / 1.5 / 14.7 MB | | | |

**Ten times the bank buys 13.2 points at `k = 2` and 1.7 at `k = all`, for ten
times the RAM.** The curve is capacity-limited when data is scarce and already
saturated at full shots: 251 patches get within 1.7 points of 2511.

**`coreset_ratio 0.001` is not a cheaper patchcore, it is a different model.**
`m_n_bank` stays at 1 for every `k ≤ 8` (greedy k-center converges to one centre)
and the curve is flat at 0.44–0.50 — the mean-feature regime, not a frugal coreset.
The 0.01 arm keeps `bank = k`, and at `k = 2` that is `bank = 2`, which produces the
only non-monotonic cell in the study (0.4285, below its own `k = 1`).

Read together with §1: the difference between a useless bank and a working one is
roughly "10 patches per shot versus 1", and once there are ~250 prototypes the
marginal value of more is small.

### 4. Deployment split: which half to optimise depends on the device

Feature extraction, `docs/results/bench_extract.csv`; memory-bank search,
`docs/results/bench_search.csv` (bank 1024 / 4096 / 16384 patches, 32×32 grid,
1536-d descriptors). At the observed `k = all` bank of ≈2500 patches, interpolating
the two search rows gives ≈21.7 ms on CPU and ≈1.4 ms on GPU:

| route | extract | search | per image | throughput | bottleneck |
|---|---:|---:|---:|---:|---|
| CPU, torch fp32 b32 + cdist | 82.0 ms | ≈21.7 ms | ≈104 ms | 9.6 img/s | extraction **79 %** |
| CPU, ONNX Runtime b32 + cdist | 36.6 ms | ≈21.7 ms | ≈58 ms | 17 img/s | extraction 63 % |
| GPU, torch fp16 b8 + cdist | 1.52 ms | ≈1.4 ms | ≈2.9 ms | 342 img/s | **split evenly** |

- **On CPU the extractor is the bottleneck**, and ONNX Runtime is the only lever
  with a large payoff: 36.6 ms vs 82.0 ms, a 2.24× speedup on the dominant stage.
- **On GPU the two halves are already balanced** after fp16 (1.52 ms vs ≈1.4 ms).
  Further gains have to come from the bank size or an approximate search structure,
  not from the backbone.
- **fp16 is free on GPU**: 1.52 ms vs 2.88 ms at batch 8, with lower peak memory
  (735 vs 946 MB).
- **ONNX is not universally faster**: 2.24× on CPU, but *slower* on GPU
  (3.94 ms vs 2.88 ms at batch 8). "Export to ONNX" is a CPU-deployment decision.
- **The search stage is 8–16× slower on CPU than on GPU** (bank 16384: 167.7 ms vs
  11.4 ms), and it is the stage that cannot be exported to ONNX at all. That is the
  real argument for splitting the pipeline in two.

ONNX parity: max absolute difference **1.94e-05** on torch-CPU vs ONNX-CPU
(threshold 1e-4). The extractor exports cleanly; the search does not export, by
construction.

### 5. A fourth method: EfficientAD's autoencoder branch, in feature space

The roadmap asked for a fourth method that fits in 8 GB. What is implemented is the
**autoencoder branch of EfficientAD transplanted into feature space** (`feat_ae`), not
EfficientAD, for three reasons that are listed on the class itself: it trains on patch
descriptors instead of pixels (so it satisfies the same `fit(patches)` contract as the
other three), the student-teacher distillation branch is absent, and the reconstruction
error is **not** normalised with test-set quantiles — the published recipe does that, and
this protocol does not fit anything on test data.

| k | feat_ae | patchcore | padim | meanfeat |
|---:|---:|---:|---:|---:|
| 1 | 0.6317 | 0.6364 | 0.6416 | 0.4889 |
| 2 | 0.6580 | 0.6865 | 0.6905 | 0.4807 |
| 4 | 0.7229 | 0.7401 | 0.7468 | 0.4964 |
| 8 | 0.7609 | 0.7784 | 0.7749 | 0.4819 |
| 16 | 0.8041 | 0.8086 | 0.8208 | 0.4862 |
| all | 0.8482 | 0.9404 | 0.9519 | 0.4869 |

TPR@FPR5 climbs 0.247 → 0.640 across the same range (patchcore 0.305 → 0.760, padim
0.257 → 0.799).

**My own prediction was wrong, and the wrongness is the finding.** I expected a
reconstruction model fitted on one image to be useless at `k = 1`. It is not: 0.6317 is a
dead heat with patchcore (0.6364) and padim (0.6416), and 14 points above the floor. What
the model learns from a single image is the *shape of the descriptor manifold* — the
standardisation statistics and the low-rank structure — which is enough to rank.

**It is also the flattest curve in the study.** From `all` to `k = 1` it loses 21.7
points, against 30.4 for patchcore and 31.0 for padim. The three methods do not differ in
whether they degrade, but in *where*: the trained method starts level and ends 9.2 points
behind, the memory banks start level and end highest. A "few-shot" benchmark that only
reported `k = 1` would rank these three as equivalent.

**The full-shot gap is architectural, not undertrained.** Four times the training budget
(300 → 1200 Adam steps) moves AUROC from 0.8482 to 0.8584 (+1.0) and TPR@FPR5 from 0.640
to 0.647, while the reconstruction loss keeps falling (0.370 → 0.325). More optimisation
does not close the 9-point gap; the 64-unit latent bottleneck, or the absence of the
nearest-neighbour memory, does.

**Where it collapses is `screw`** (0.6399 at full shots, the worst cell of any method on
any category; patchcore gets 0.888 there). Per category: bottle 0.9870, metal_nut 0.9765,
transistor 0.8286, grid 0.8090, screw 0.6399 — the same ordering as the other methods, so
this is the descriptor failing on that class, not the method disagreeing with them.

### Known limitations

1. **The read-out rule is a declared choice with a measurable price.**
   `eval.image_agg: topfrac 0.01` is used for all three methods; it lifts patchcore
   by 5.3 points overall and by 15 on grid, and costs the mean-feature floor 3.2.
   The `max` read-out is archived in `docs/results/agg_max/` and both are reported.
2. **The FPR threshold is estimated from ~20 normal images per category**, so
   TPR@FPR5 has a resolution of 5 % and its confidence interval is wide: under the
   `max` read-out a bootstrap over the normal set gave a mean 95 % CI width of 0.317,
   with 17 of 30 cells above 0.25 (worst: screw/patchcore 0.669). TPR@FPR10 on the
   same scores is 8.5 points higher on average. Treat single-cell TPR differences of
   a few points as noise.
3. **patchcore here is not the paper's patchcore**: no k-NN score reweighting,
   squared L2, and a bank of 1 % of patches. No published number is quoted.
4. **Five categories, one texture class.** The texture-vs-object split is 1 vs 4 and
   cannot support a group-level claim.
5. **Single machine, single GPU** (RTX 5060 Laptop, 8 GB). Latencies are relative
   comparisons on one device, not a throughput commitment.
6. **CPU extraction latency varies ≈15 % between runs**; ratios are more
   trustworthy than absolute milliseconds.
7. **`badcases.csv` is truncated by `--badcase-cap`** (30) and holds the most
   confident errors, not all of them.

### Provenance

| Claim | Source |
|---|---|
| main table, per category, cost, TPR@FPR5 | `docs/results/runs.csv` (+ `config_used.yaml`) |
| the `max` read-out comparison | `docs/results/agg_max/*` (archived) |
| texture/object and per-defect-type tables | `docs/results/by_defect.csv` |
| `mask_hit_rate` evidence | `docs/results/badcases.csv`, and the two coreset arms' `badcases.csv` |
| coreset trade-off | `docs/results/coreset/0.001/runs.csv`, `docs/results/coreset/0.01/runs.csv` |
| extraction latencies and ONNX parity | `docs/results/bench_extract.csv` |
| search latencies (CPU and CUDA) | `docs/results/bench_search.csv` |
