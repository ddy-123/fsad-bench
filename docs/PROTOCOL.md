# Evaluation protocol

The point of pinning this down in writing is that an anomaly-detection number is
only meaningful together with the choices that produced it. Everything below is
either enforced in code or recorded in `docs/results/config_used.yaml`.

## 1. Data

| Item | Decision | Where |
|---|---|---|
| Training data | normal images only, never defect images | `evaluate.run_sweep` |
| Test data | all test images of the category (normal + defective) | `data.build_index` |
| Resize | force `(S, S)` bilinear for images, NEAREST for masks | `utils.load_image`, `utils.load_mask` |
| Normalisation | ImageNet mean/std | `utils.IMAGENET_MEAN`, `utils.IMAGENET_STD` |
| Leak guard | a test image identical (md5) to a training image is an **error**, not a warning | `data.check_integrity` |
| Missing mask | a defective test image without a ground-truth mask is an **error** (pixel metrics would be invalid) | `data.check_integrity` |
| Duplicate normals | reported as a warning, because it silently reduces the effective shot count | `data.check_integrity` |

## 2. The shot budget

`k` is the number of **distinct normal images** available for fitting. The subset is

```
k_shot_indices(n, k, category, seed) = sorted(rng(sha256(f"{category}|{k}|{seed}")).choice(n, k))
```

- pure function of `(category, k, seed)` — no dependence on file order, mtimes or `PYTHONHASHSEED`
- `k = "all"` means every normal training image
- the same index set is used for every method, so method comparisons are paired

Seeds: `{0, 1, 2}` by default. Reported values are mean ± std over seeds and categories.

## 3. Descriptors

| Item | Value |
|---|---|
| Backbone | `wide_resnet50_2`, ImageNet weights, frozen |
| Layers | `layer2` (512) + `layer3` (1024), concatenated → 1536-d |
| Local aggregation | 3×3 average pooling, `count_include_pad=False` |
| Patch grid | 32 × 32 = 1024 patches at 256×256 input |
| Dtype | `float16` for the feature cache, `float32` for scoring |
| Backbone init | `model.init_seed` seeds the RNG **before** the backbone is built, so `pretrained: false` is reproducible too |

Cross-method fairness: all three methods consume **the same cached patch tensor**, so a
difference between methods cannot come from re-extracting features.

## 4. Scoring

- patch score = minimum **squared** L2 distance to the memory bank (PatchCore),
  per-position Mahalanobis² (PaDiM), L2 to the global mean (meanfeat)
- image score = **mean of the top `image_agg_frac` of patch scores** (default
  `0.01`, i.e. the 11 hottest of 1024 patches), applied identically to every method so
  that a method difference cannot come from a different read-out rule.
  `eval.image_agg: max` restores the single-hottest-patch rule, which is kept as
  the reference read-out and is reported next to the shipped one.
    * why: `max` lets one patch decide the image score, so a handful of unusual
      *normal* images can lift the whole threshold. On MVTec AD at full shots this
      costs patchcore 15.0 points of AUROC on `grid`, 7.4 on `transistor` and 4.2
      on `screw`; the same change moves padim by +1.4 and *costs* the
      mean-feature floor 3.2 points, which is reported rather than hidden.
    * the threshold at FPR = 5% remains the 95th percentile of normal image
      scores, i.e. the estimator is unchanged; only the image statistic is.
- pixel map = patch grid → bilinear upsample to `(S, S)` → Gaussian with
  `sigma = pixel_smooth_sigma` (default 4.0, matching the published PatchCore pixel
  protocol; set `0` to see the blocky raw map)

## 5. Metrics

| Metric | Definition | Direction |
|---|---|---|
| `image_auroc` | rank-based ROC AUC over image scores, average ranks for ties | higher better |
| `pixel_auroc` | same, pooling every pixel of the category | higher better |
| `tpr_at_fpr5` | recall when the threshold is the 95th percentile of normal image scores (FPR = 5%) | higher better |
| `pro` | per-region overlap ∫ vs FPR, normalised by `fpr_limit = 0.3`; averaged over defect-containing images | higher better |

AUROC is computed with an explicit tie-aware rank implementation, not
`sklearn.metrics.roc_auc_score`. Quantised anomaly maps produce large tied blocks, and a
naive rank assignment biases the score.

### 5b. Attribution metrics (`by_defect.csv`)

A category-level AUROC averages "misses scratches" and "misses stains" into one number.
The attribution file separates them:

| Field | Definition |
|---|---|
| `defect` | defect type folder name from `test/<defect_type>/` |
| `group` | `texture` / `object` / `unmapped`, from `data.category_group` (MVTec's 5/10 split, overridable via `eval.groups`) |
| `image_auroc` | **one-vs-normal** AUROC: positives are the images of this defect type only, negatives are all normal test images of the category |

`n_defect` / `n_normal` are recorded because a one-vs-normal AUROC on four defect images
is noisy, and the reader deserves to see that.

### 5c. Bad cases (`badcases.csv`)

Every configuration exports its most confident mistakes at the FPR = 5% operating point.
Two *different* thresholds are used, deliberately:

| Field | Definition |
|---|---|
| `image_threshold` | 95th percentile of **normal image scores** — decides FP vs FN |
| `pixel_threshold` | 95th percentile of **normal image pixels** — the pixel-level analogue |
| `mask_hit_rate` | fraction of ground-truth mask pixels above `pixel_threshold` (FN only) |
| `false_area` | fraction of non-defect pixels above `pixel_threshold` |

Comparing a pixel map against an image-level threshold would be a category error, hence
the split. The two thresholds also live on different scales — the image threshold is the
95th percentile of normal *image scores*, while the pixel threshold is the 95th
percentile of normal *pixels*, and the former is 1.4–2.9× larger — so a defect can leave
most of its mask "hot" and still sit under the image threshold with no aggregation
defect involved.

`mask_hit_rate` therefore describes a single miss; it is not an index of where the headroom
is, and it must be computed from an **uncapped** export. The share of full-shot misses with
`mask_hit_rate >= 0.8` was 75.7 % under the `max` read-out and 73.2 % after switching to the
top-1 % read-out — a change that lifted patchcore image AUROC by 5.3 points (15.0 on `grid`),
so the column does not track whether a fix worked.

It does carry a weak ordering signal, and a capped export destroys it. On the uncapped
export (`docs/results/analysis/`, `k = all`) misses with `mask_hit_rate >= 0.8` sit at a
median `score / image_threshold` of 0.880 against 0.818 for the rest (one-sided
Mann-Whitney p < 1e-4, rank-biserial 0.34). With `--badcase-cap 30` the export keeps the
highest-scoring misses, which compresses exactly that gap. Rule: read this column only from
an uncapped file, and only as a soft ordering between individual misses.

`python -m fsad badcase` runs the four declared failure hypotheses (near-miss share,
`mask_hit` ordering, defect-type concentration, false-positive concentration) and marks the
ones it cannot test when the input is truncated. The decision rules live in
`src/fsad/badcase.py` and are echoed into `docs/BADCASE_REPORT.md`.

Paths in the file are relative to `data.root`, so the CSV can be shared without leaking
an absolute path.


## 6. Cost metrics

| Field | Meaning |
|---|---|
| `fit_ms` | time to build the memory bank / statistics |
| `score_ms`, `ms_per_image` | scoring the whole category, and per image |
| `m_n_bank` | coreset size actually used |
| `m_bank_mb` | memory-bank memory |
| `peak_gpu_mb` | peak CUDA allocation during fit+score |

## 7. Deployment profiling

Two stages are timed **separately**, because PatchCore is not end-to-end
ONNX-exportable:

| Stage | Backends measured |
|---|---|
| feature extraction | torch CPU fp32, torch CUDA fp32, torch CUDA fp16, ONNX Runtime CPU, ONNX Runtime CUDA |
| memory-bank search | torch `cdist` for bank sizes 256 / 1024 / 4096 / 16384 patches |

ONNX parity is measured **torch-CPU against ONNX-CPU**. Comparing a CUDA tensor against
an ONNX CPU tensor measures cuDNN's default TF32 convolutions (~5e-3 activation delta),
not the export; the export itself agrees to `< 1e-5`. The assertion threshold is
`1e-4`, and a run above it is reported as a failure rather than silently averaged in.

## 8. What is *not* claimed

- No paper number from PatchCore/PaDiM is reproduced here and none is quoted as a result.
- The synthetic demo dataset (`configs/demo_synthetic.yaml`) exercises the pipeline only.
- Results on a laptop RTX 5060 are not a claim about production throughput; they are a
  relative comparison of stages on one machine.
- **VisA numbers exist (see `docs/VISA_RESULTS.md`) but they are a second evaluation,
  not a transfer result**: no weights move between datasets, the five VisA categories
  were not difficulty-matched to the five MVTec ones, and the absolute levels are not
  comparable to any published VisA row because the bank budget and the read-out are this
  project's, not the paper's.

## 9. Cross-dataset transfer (VisA)

VisA is indexed from its own published split, not by reshaping the folders:

| Item | Decision |
|---|---|
| split source | `split_csv/1cls.csv` shipped with the dataset; `train` rows become the fitting pool, `test` rows the evaluation set |
| layout detection | a root containing `split_csv/1cls.csv` is read as VisA; everything else as the MVTec folder layout |
| defect label | every anomalous image is under `Anomaly/`, so the defect label is the single string `anomaly` and the per-defect table has one row per category |
| group tag | `unmapped` for all VisA categories (`category_group` only knows MVTec's split); set `eval.groups` to override |
| knobs | `configs/visa_5cls.yaml` is identical to `configs/mvtec_5cls.yaml` except `data.root` and `data.categories`, so a difference between the two tables is a difference in data |

Because the split comes from the CSV, the leak guard still applies: an image listed in
both a `train` and a `test` row is an error, not a warning.

## 10. The fourth method (`feat_ae`) is not EfficientAD

The roadmap asked for a fourth method that fits in 8 GB. What is implemented is
EfficientAD's **autoencoder branch, transplanted into feature space**, and the report
never calls it EfficientAD. Three deviations:

| Item | Published EfficientAD | Here | Why |
|---|---|---|---|
| input | pixels, trained end to end | patch descriptors (the same 1536-d map the other methods see) | keeps the shared `fit(patches)` contract and makes the comparison about the scoring rule, not the backbone |
| components | student-teacher distillation **and** an autoencoder | autoencoder only | the distillation branch needs image-level gradients and a training schedule that the few-shot grid cannot pay for 90 times |
| score normalisation | test-set quantiles | none (raw reconstruction error) | §1: nothing is fitted on the test split |

Consequences that must travel with any number quoted from it: it is a *different method*
from the paper's, its ceiling at full shots is set by a 64-unit latent bottleneck rather
than by its training budget (four times the steps buys one AUROC point), and it is
reported in `docs/results/ae/` rather than in the main table — because it trains, it does
not belong to the store-and-compare family the sweep is built around.

