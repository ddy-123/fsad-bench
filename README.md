# fsad-bench

[![CI](https://github.com/ddy-123/fsad-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ddy-123/fsad-bench/actions/workflows/ci.yml)

**Few-shot industrial anomaly detection: a reproducible benchmark, error attribution and deployment profiling.**

Most anomaly-detection repositories report a single number. This one tries to answer the questions a line engineer actually asks before trusting a model:

> A new production line has **eight good parts and no defect samples yet**. Which method survives that, how fast do I lose accuracy as the shot count drops, and when I deploy it, which half of the pipeline is the bottleneck?

---

## Documentation

| Document | What is in it |
|---|---|
| **[docs/RESULTS.md](docs/RESULTS.md)** | the measured numbers: the four findings, every table, both figures |
| **[docs/PROTOCOL.md](docs/PROTOCOL.md)** | the evaluation protocol — every choice that changes a number, pinned in writing |
| **[docs/FINDINGS.md](docs/FINDINGS.md)** | the prose findings on their own (this is what gets inlined into RESULTS) |
| **[docs/BADCASE_REPORT.md](docs/BADCASE_REPORT.md)** | four declared failure hypotheses, tested against an uncapped bad-case export |
| **[docs/VISA_RESULTS.md](docs/VISA_RESULTS.md)** | the same protocol on VisA — where the method ranking flips |

## What this repository measures

| Question | How it is answered |
|---|---|
| Does it work when normal data is scarce? | Every method is trained on `k ∈ {1, 2, 4, 8, 16, all}` normal images, 3 seeds each, and reported as a curve with mean ± std |
| Is AUROC hiding an unusable operating point? | AUROC **and** TPR@FPR=5%, because a line rejects parts at a fixed false-alarm budget, not at a threshold-free rank |
| Which method degrades first, and why? | Per-category breakdown (texture vs. object parts), plus each method's own cost profile |
| What does it cost to deploy? | Feature extraction timed separately from memory-bank search, across `torch` CPU/GPU fp32/fp16 and ONNX Runtime CPU/GPU, with peak memory |
| Is the exported model the same model? | torch-CPU vs ONNX-CPU max absolute difference, asserted below `1e-4` |

## Status

The pipeline is complete and tested (63 tests, CPU-only, no dataset required).
[docs/RESULTS.md](docs/RESULTS.md) now holds **measured** numbers: 5 MVTec AD categories × 3 methods ×
6 shot budgets × 3 seeds (270 runs), a coreset ablation at three bank budgets, and a
deployment profile with both halves timed on CPU and GPU.

The headline is not flattering, and it is reported as measured. Below full shots
PatchCore and PaDiM are effectively the same curve — `k = all` → `k = 1` costs 30.4
AUROC points for PatchCore and 31.0 for PaDiM, and they sit within 4.4 points of each
other at every shot count. The method difference shows up only at full shots, and
almost entirely in one category: PatchCore wins bottle, metal_nut and screw, ties
transistor, and loses **10.0 points on grid**. At a 5 % false-alarm budget one normal
image buys a 0.30 recall; the whole image set buys 0.76.

Four methods are implemented from scratch, deliberately without importing `anomalib`:

| Method | Idea | Needs more than 1 image? |
|---|---|---|
| `patchcore` | Nearest-neighbour distance to a greedy k-center coreset of normal patch features | no |
| `padim` | Per-position multivariate Gaussian, Mahalanobis distance | yes (a covariance from one sample is singular) |
| `meanfeat` | L2 distance to the global mean normal patch — an intentional floor | no |
| `feat_ae` | Autoencoder reconstruction error in feature space — EfficientAD's AE branch, **not** EfficientAD | no |

`feat_ae` is the fourth method and the only trained one. It is reported separately from the
main 270-row sweep (`docs/results/ae/`) because it needs a training loop, and its deviations
from the published EfficientAD are stated on the class and in
[docs/FINDINGS.md §5](docs/FINDINGS.md): no student-teacher distillation, trained on patch
descriptors rather than pixels, and no test-set quantile normalisation. Its result is worth
reading for the shape rather than the level: it ties PatchCore at `k = 1`, is the *flattest*
curve of the four (21.7 points lost from `all` to `k = 1`, against 30.4 and 31.0), and ends
9.2 points behind at full shots — where four times the training budget recovers only one
point.

The `meanfeat` floor exists so that a reader can tell how much of a number comes from the memory bank and how much would come from *any* descriptor.

## Quickstart (about one minute, no dataset download)

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,deploy]"

# a synthetic dataset in the MVTec folder layout, so the pipeline is verifiable
# without accepting the MVTec licence first
python scripts/make_demo_dataset.py --out data/demo

python -m fsad --config configs/demo_synthetic.yaml check
python -m fsad --config configs/demo_synthetic.yaml eval
python -m fsad --config configs/demo_synthetic.yaml bench
python -m fsad report
```

The demo dataset is painted plastic with synthetic scratches, holes and stains; its numbers say **nothing** about real inspection performance. It exists so that `check → eval → bench → report` can be exercised end to end before 4.9 GB of real data arrives.

## Real data

MVTec AD is distributed under CC BY-NC-SA 4.0: you must accept the terms on the [official page](https://www.mvtec.com/company/research/datasets/mvtec-ad), and redistribution is not allowed. **This repository ships no images and no weights.**

```bash
python -m fsad download                          # prints the licence instructions
python -m fsad download --archive /path/mvtec.zip --root data/mvtec
python -m fsad check --root data/mvtec           # layout, duplicates, train/test leak, missing masks
python -m fsad --config configs/mvtec_5cls.yaml eval
python -m fsad --config configs/mvtec_5cls.yaml bench
python -m fsad report
```

Any dataset in this folder layout works unchanged — MPDD, BTAD, or your own line data:

```
<root>/<category>/train/good/*.png
<root>/<category>/test/good/*.png
<root>/<category>/test/<defect_type>/*.png
<root>/<category>/ground_truth/<defect_type>/<stem>_mask.png
```

## VisA cross-dataset transfer

VisA is **not** in that layout, despite what this README claimed until it was checked:
the raw download has no `train/` or `test/` directories at all. It ships an official
1-class split instead, and the loader reads that split rather than reshaping the folders:

```
<root>/split_csv/1cls.csv                                   # category, split, label, image_path, mask_path
<root>/<category>/Data/Images/Normal/*.JPG
<root>/<category>/Data/Images/Anomaly/*.JPG
<root>/<category>/Data/Masks/Anomaly/*.png
```

`build_index` detects a VisA root by the presence of `split_csv/1cls.csv` and indexes
straight from it, so no ~2 GB copy is made and the published train/test division is the
one that is used. Two consequences worth knowing before reading any VisA numbers:

- **VisA has no defect taxonomy.** Every anomalous image lives under `Anomaly/`, so the
  defect label is the single string `anomaly` and the per-defect attribution table
  degenerates to one row per category. That is a property of the data, not of the loader.
- **No texture/object split either.** `category_group` returns `unmapped` for VisA
  categories; set `eval.groups` in the config if you want the attribution table to say
  something other than "unmapped".

```bash
python -m fsad --config configs/visa_5cls.yaml check  --root /path/to/VisA_20220922
python -m fsad --config configs/visa_5cls.yaml eval   --root /path/to/VisA_20220922
```

The 1.8 GB archive is at `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`
(CC BY-NC-SA 4.0, research only — same terms as MVTec, and nothing from it is committed here).
The archive's SHA-256 is `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`;
the run behind the link below was taken from a download that matched it.

**Result: [docs/VISA_RESULTS.md](docs/VISA_RESULTS.md).** 270 runs, same protocol, same
knobs. The headline is that the method ranking **flips**: PaDiM led on every MVTec shot
count, but on VisA PatchCore overtakes it from `k = 4` and ends 4.1 AUROC points ahead
(0.8649 vs 0.8243), while degrading *faster* (25.2 points lost from `all` to `k = 1`
against PaDiM's 17.6). The bad-case hypothesis the MVTec run supported — that
`mask_hit_rate` orders misses by distance to the threshold — does **not** replicate on
VisA (effect 0.34 → 0.03), which is exactly what a second dataset is for.

## Commands

| Command | Purpose |
|---|---|
| `fsad info` | environment, versions, resolved config |
| `fsad check` | dataset integrity: layout, duplicate normals, train/test leak, defects without masks |
| `fsad eval` | the `category × method × shots × seed` sweep → `docs/results/runs.csv` |
| `fsad bench` | latency / throughput / peak memory / ONNX parity → `docs/results/bench_*.csv` |
| `fsad report` | CSVs → markdown tables + figures in [docs/RESULTS.md](docs/RESULTS.md) |
| `fsad badcase` | the bad-case export → [docs/BADCASE_REPORT.md](docs/BADCASE_REPORT.md): four declared failure hypotheses, with the ones it cannot test marked as such |

`eval` writes three files, all traceable to `config_used.yaml` in the same folder:

| File | Contents |
|---|---|
| `runs.csv` | one row per (category, method, shots, seed) |
| `by_defect.csv` | **one-vs-normal AUROC per defect type** — the attribution table |
| `badcases.csv` | false positives / false negatives at a fixed-FPR point, with pixel diagnostics |

Useful flags: `--smoke` (8 test images, `k ∈ {1, all}`), `--limit N`, `--shots 1 2 4 all`, `--categories bottle grid`, `--pro` (adds per-region overlap), `--set key=value` (override any config key, e.g. `--set patchcore.coreset_ratio=0.001`), `--no-defect` / `--no-badcase` to skip the attribution files.

`eval` writes `config_used.yaml` next to its CSV, so any row in the results can be traced back to the exact configuration that produced it.

A coreset-size ablation is three runs and a shared report, not a new subcommand:

```bash
for r in 0.001 0.01 0.1; do
  python -m fsad --config configs/mvtec_5cls.yaml eval \
    --set patchcore.coreset_ratio=$r --out docs/results/coreset_$r.csv
done
```

## Repository layout

```
src/fsad/
  config.py     YAML + dotted overrides, deep-merged over defaults
  data.py       MVTec index, deterministic k-shot sampling, integrity checks, group tags
  features.py   frozen backbone -> patch descriptors (the only torchvision import)
  methods.py    PatchCore, PaDiM, mean-feature floor, from scratch
  metrics.py    tie-aware AUROC, TPR@FPR, per-region overlap
  evaluate.py   the sweep driver, defect-type attribution, bad-case export
  bench.py      latency / memory / ONNX export and parity
  report.py     aggregation into tables and figures
```

## Design decisions worth knowing

Three things here are opinions, not defaults, and they change the numbers:

1. **Fixed-FPR recall is a first-class metric.** AUROC is reported for comparability, but `TPR@FPR5` sits next to it in every table because that is the operating point a production line uses.
2. **The k-shot subset is a pure function of `(category, k, seed)`** — hashed, not sampled from directory order. Two machines produce the same subsets, so a difference in results is a difference in code.
3. **Feature extraction and memory-bank search are timed separately.** PatchCore is not end-to-end exportable: the descriptor map exports to ONNX, the nearest-neighbour search over the bank does not. Reporting one combined latency figure would hide which half you actually have to optimise.

## Known deviations from the papers

Stated explicitly, because these are exactly the questions a reviewer should ask, and a number quoted without them is not comparable:

- **PatchCore**: no k-NN reweighting (`n_neighbors` softmax term) of the patch scores. Scores are PixelCore-style **squared** distances. Therefore this implementation is *not* expected to reproduce the published 99.1% image AUROC, and no paper number is quoted as a result here. The term was implemented and measured anyway — eq. 7 as written, `b = 3` and `b = 9`, on the same features and bank — and it makes **every** category worse (mean AUROC 0.8870 → 0.8607 / 0.8737, `grid` 0.6912 → 0.6469 / 0.6605), so it stays out and the numbers are recorded in [docs/FINDINGS.md](docs/FINDINGS.md) as a rejected explanation.
- **The image score is not `max` over patches.** All three methods use the mean of the top 1 % of patch scores (`eval.image_agg`), because a single patch deciding the image score lets a few unusual normal images lift the whole threshold. This is worth 5.3 AUROC points for PatchCore overall (15.0 on `grid`), 1.4 for PaDiM, and it *costs* the mean-feature floor 3.2 — all three are reported, and the `max` read-out is archived in `docs/results/agg_max/` rather than deleted.
- **PaDiM**: random selection of 100 channels from the concatenated descriptor, per-position covariance with `eps` shrinkage, Gaussian-smoothed Mahalanobis map. At `k = 1` the covariance degenerates to `eps · I` and the score becomes a scaled L2 distance — that is a finding to report, not a bug to hide.
- **Inputs** are force-resized to `256 × 256`, which distorts the aspect ratio of non-square categories (e.g. `transistor`). Masks are resized with NEAREST, the anomaly map with bilinear + Gaussian (`pixel_smooth_sigma`).
- **PRO** is averaged over defect-containing images only; normal images contribute to the false-positive axis but not to the overlap.
- **The memory-bank budget is stated, not implied.** The coreset is drawn from a 10 % random subsample of patches, so `coreset_ratio: 0.1` is 1 % of all patches — the published PatchCore budget — and leaves ≈2500 patches at full shots. [Section 3 of the results](docs/RESULTS.md) reports the 0.01 and 0.001 arms alongside it, because at those budgets the bank holds only `k` or 1 patches and the method stops being patchcore at all.

## Dataset and licence

- Code: MIT (see `LICENSE`).
- Data: MVTec AD, CC BY-NC-SA 4.0, **not** included. Any result published from this repository must keep that attribution.

## Roadmap

- [x] Run the 5-category sweep on MVTec AD and publish [docs/RESULTS.md](docs/RESULTS.md)
- [ ] Add EfficientAD as a fourth method (it fits in 8 GB, unlike a diffusion baseline)
- [x] Turn the misdetection export into a structured bad-case file (`badcases.csv`: `mask_hit_rate`, `false_area`, image/pixel thresholds, `--badcase-cap`)
- [ ] Optional: VisA cross-dataset transfer (`data.root` already supports it)
