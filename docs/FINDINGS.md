> Hand-written. Every number below is read from the CSVs listed in
> **Provenance** at the end; none of it is typed in from memory.

### 1. Cold start: the curve falls from below chance, not from the top

Image AUROC, mean over 5 categories × 3 seeds (`docs/results/runs.csv`):

| k | patchcore | padim | meanfeat |
|---:|---:|---:|---:|
| 1 | 0.5216 | 0.6215 | 0.5214 |
| 2 | **0.4524** | 0.6634 | 0.5103 |
| 4 | 0.5428 | 0.7272 | 0.5251 |
| 8 | 0.6208 | 0.7478 | 0.5164 |
| 16 | 0.6930 | 0.7851 | 0.5183 |
| all | 0.8784 | 0.9384 | 0.5190 |

Two things in this table are not the story we expected to tell.

**The slope.** Going from `k = all` to `k = 1` costs 35.7 AUROC points for patchcore
and 31.7 for padim — the *slopes* are nearly the same. What differs is the
intercept: padim is 10–17 points higher at every shot count. So "which method
degrades slowest" is not the discriminating question at this bank budget; "which
method starts higher" is.

**The non-monotonicity.** patchcore at `k = 2` (0.4524) is *worse* than at `k = 1`
(0.5216), and below chance. The cause is traceable: `m_n_bank` in the same CSV is
1, 2, 4, 8, 16 patches for `k = 1, 2, 4, 8, 16`. With two bank entries, a `max`
over patch distances lets one idiosyncratic normal patch outscore the defects.
A capacity effect, not a sample-size effect — and the reason the coreset ablation
below matters.

**At the operating point that matters, everything is broken.** TPR@FPR5 at `k = 1`
is 0.137 (patchcore), 0.183 (padim), 0.119 (meanfeat). A line rejecting at a 5 %
false-alarm budget would catch roughly one defect in six. AUROC near 0.5 and
TPR@FPR5 near 0.12 are the same fact seen twice; the second one is the number a
production reader should look at.

### 2. Attribution: what is missed, and whether it is a feature or an aggregation failure

Per-category image AUROC at `k = all` (`runs.csv`): patchcore 1.0000 (bottle),
0.9896 (metal_nut), 0.9089 (transistor), 0.7692 (screw), 0.7243 (grid);
padim 0.9913, 0.9410, 0.9757, 0.8548, 0.9290.

**Texture is not obviously the problem — and we cannot claim it is.** The
texture-vs-object split (`by_defect.csv`, group table) reads 0.723 vs 0.902 for
patchcore at `k = all`, which looks like "texture collapses first". But this
5-category configuration contains exactly **one** texture class (`grid`) against
four object classes. One category is not a group; that comparison needs the full
15-class split before it means anything. Stated here so a reader does not quote
0.723 vs 0.902 as a group effect.

**What is missed, per defect type** (one-vs-normal AUROC at `k = all`,
`by_defect.csv`): the five worst cells are all `grid` and `screw` —
grid/glue 0.584, screw/thread_side 0.615, grid/thread 0.675, screw/manipulated_front
0.741, grid/broken 0.755. Every `bottle` and `metal_nut` defect type is ≥ 0.967.
The failure is concentrated in thin, low-contrast, positionally ambiguous defects;
large colour/structure breaks are solved at every shot count. Each cell rests on
10–25 defect images, so the ordering inside the tail is noisy — the gap between
"0.58–0.76" and "0.97+" is not.

**Feature failure or aggregation failure?** `badcases.csv` carries
`mask_hit_rate`: the fraction of the ground-truth mask above the pixel threshold.
At `k = 1` the missed bottlenecks have `mask_hit_rate` **0.00–0.24** while scoring
just under the image threshold (e.g. `broken_large/006.png`: 2507.6 vs threshold
2527, `mask_hit_rate` 0.063). Low hit rate means the pixel map never lit up either
— a **feature** failure (the memory bank had nothing comparable), not the
aggregation failure the protocol predicted for high-hit / low-score cases. At this
bank budget there are almost no aggregation failures to find: the representation
fails first.

Caveat on this file: `--badcase-cap` truncates. At the default cap of 10 the
`k = 1` patchcore export keeps 10 of ≈51 misses (chosen as the most confident),
so `badcases.csv` is a sample for *reading*, while `by_defect.csv` is the
aggregate for *counting*.

### 3. Cost of the coreset: the trade-off is entirely in the low-shot region

patchcore only, 5 categories × 3 seeds, `docs/results/coreset/{0.001,0.1}/runs.csv`
plus the main `runs.csv` (which *is* the 0.01 arm):

| k | bank (0.001 / 0.01 / 0.1) | AUROC 0.001 | AUROC 0.01 | AUROC 0.1 |
|---:|---|---:|---:|---:|
| 1 | 1 / 1 / 10 | 0.5216 | 0.5216 | 0.5730 |
| 2 | 1 / 2 / 20 | 0.5002 | 0.4524 | 0.6284 |
| 4 | 1 / 4 / 41 | 0.4892 | 0.5428 | 0.6749 |
| 8 | 1 / 8 / 82 | 0.5039 | 0.6208 | 0.7266 |
| 16 | 2 / 16 / 164 | 0.4788 | 0.6930 | 0.7599 |
| all | 25 / 251 / 2511 | 0.7422 | 0.8784 | 0.8870 |
| memory at `k = all` | 0.14 / 1.5 / 14.7 MB | | | |

**Ten times the bank buys 17.6 points at `k = 2` and 0.9 points at `k = all`.**
The curve is capacity-limited at low shot counts and aggregation-limited at full
data: adding memory beyond ~250 patches in the `k = all` regime is 10× the RAM for
under one AUROC point.

**`coreset_ratio = 0.001` is not "cheaper", it is degenerate.** `m_n_bank` stays
at 1 for every `k ≤ 8` (greedy k-center converges to a single centre), and the
resulting curve is flat at 0.48–0.52 — the same regime as `meanfeat`. A 0.001
arm should be read as "the floor method with extra steps", not as a cost-accuracy
trade-off.

**The default is 10× smaller than the published protocol.** PatchCore's coreset is
1 % of *all* patches; this configuration subsamples 10 % first and then takes 1 %
of that. The main table therefore measures patchcore at roughly a tenth of the
paper's bank, which is why its `k = 1` result collapses onto the mean-feature
floor (0.5216 vs 0.5214) instead of merely degrading. The 0.1 arm is the
paper-comparable budget; both are reported above rather than swapping the default
after seeing the numbers.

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

### Known limitations

1. **Defaults are declared, not tuned.** The main table uses `coreset_ratio = 0.01`
   because that is what `configs/mvtec_5cls.yaml` shipped before any result was
   seen. The 0.1 arm outperforms it and is reported in §3, but the default was not
   changed post hoc.
2. **patchcore here is not the paper's patchcore**: no k-NN score reweighting,
   plain `max` over patch distances, squared L2, and the bank budget in item 1.
   No published number is quoted as this project's result.
3. **Five categories, one texture class.** The texture-vs-object split is 1 vs 4 in
   this configuration and cannot support a group-level claim.
4. **Single machine, single GPU** (RTX 5060 Laptop, 8 GB). Latencies are relative
   comparisons on one device, not a throughput commitment.
5. **CPU extraction latency varies ≈15 % between runs** (74–82 ms observed);
   ratios are more trustworthy than absolute milliseconds.
6. **`badcases.csv` is truncated by `--badcase-cap`** (10 by default, 30 for the
   main run) and holds the most confident errors, not all of them.

### Provenance

| Claim | Source |
|---|---|
| main table, per category, cost, TPR@FPR5 | `docs/results/runs.csv` (+ `config_used.yaml`) |
| texture/object and per-defect-type tables | `docs/results/by_defect.csv` |
| `mask_hit_rate` evidence | `docs/results/badcases.csv` |
| coreset trade-off | `docs/results/coreset/0.001/runs.csv`, `docs/results/coreset/0.1/runs.csv` |
| extraction latencies and ONNX parity | `docs/results/bench_extract.csv` |
| search latencies (CPU and CUDA) | `docs/results/bench_search.csv` |
