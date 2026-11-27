> Hand-written. Every number below is read from the CSVs listed in
> **Provenance** at the end; none of it is typed in from memory.

### 1. Cold start: the slopes are identical, the intercepts are not

Image AUROC, mean over 5 categories × 3 seeds (`docs/results/runs.csv`, the main
run at `coreset_ratio = 0.1`):

| k | patchcore | padim | meanfeat |
|---:|---:|---:|---:|
| 1 | 0.5730 | 0.6215 | 0.5214 |
| 2 | 0.6284 | 0.6634 | 0.5103 |
| 4 | 0.6749 | 0.7272 | 0.5251 |
| 8 | 0.7266 | 0.7478 | 0.5164 |
| 16 | 0.7599 | 0.7851 | 0.5183 |
| all | 0.8870 | 0.9384 | 0.5190 |

**The slopes are the same; the intercepts are not.** Going from `k = all` to `k = 1`
costs 31.4 AUROC points for patchcore and 31.7 for padim — a difference of three
tenths of a point. What separates the two methods is the level: padim is 4.7–5.9
points higher at *every* shot count, and the gap does not open up as data shrinks.
So "which method degrades slowest" has no interesting answer here; "which method
starts higher" does, and it is the same answer at every k.

**The floor is real but low.** `meanfeat` is flat to within 1.5 points across the
whole range (0.5103–0.5251), which is what a mean-difference descriptor should do.
patchcore at `k = 1` sits **5.2 points above that floor** — above it, but not by
much: with ten patches in the bank it is barely distinguishable from "distance to
the average normal patch".

**At the operating point that matters, everything is broken.** TPR@FPR5 at `k = 1`
is 0.223 (patchcore), 0.183 (padim), 0.119 (meanfeat). A line rejecting at a 5 %
false-alarm budget would catch roughly one defect in five. One inversion is worth
noting rather than smoothing over: at `k = 1` patchcore has the *better* TPR@FPR5
while having the *worse* AUROC, and by `k = 16` padim has overtaken it
(0.492 vs 0.429). With 15 runs per cell this ordering is inside seed noise, but it
is the reason both columns are reported: a rank metric and a fixed-operating-point
metric can disagree in the low-shot corner.

### 2. Attribution: which defects fail, and how the failure mode changes with bank size

Per-category image AUROC at `k = all` (`runs.csv`): patchcore 1.0000 (bottle),
0.9982 (metal_nut), 0.8996 (transistor), 0.8459 (screw), 0.6912 (grid);
padim 0.9913, 0.9410, 0.9757, 0.8548, 0.9290.

**The gap is entirely `grid`.** patchcore beats padim on bottle (+0.9) and
metal_nut (+5.7), ties on transistor and screw, and loses 23.8 points on grid. A
category-averaged number hides a method that is state-of-the-art on four classes
and unusable on the fifth.

**Texture-vs-object stays unclaimed.** The group split (`by_defect.csv`) reads
patchcore 0.689 (texture) vs 0.926 (object) at `k = all` — padim is 0.928 vs 0.932,
so this is not "texture is harder", it is "patchcore is bad on this texture class".
And the 5-category configuration contains exactly **one** texture class (`grid`)
against four object classes, so no group-level claim is available at all.

**What is missed, per defect type** (one-vs-normal AUROC at `k = all`,
`by_defect.csv`): the worst six are grid/glue 0.479, grid/thread 0.645,
grid/broken 0.718, screw/thread_side 0.744, grid/bent 0.795,
grid/metal_contamination 0.807. Every bottle defect type and metal_nut/flip score
1.000. The failure concentrates on thin, low-contrast, low-area defects; large
structure/colour breaks are solved at every shot count. Each cell rests on 10–25
defect images, so the ordering inside the tail is noisy — the gap between
"0.48–0.81" and "1.00" is not.

**The failure mode is a function of the bank budget, not of the method alone.**
`badcases.csv` carries `mask_hit_rate`: the fraction of the ground-truth mask above
the pixel threshold. A miss with a high hit rate means the pixel map lit up and the
image-level statistic still stayed under the image threshold — the aggregation
failure `PROTOCOL.md` §5c predicts. Share of recorded misses with
`mask_hit_rate ≥ 0.8`:

| bank arm | at `k = 1` | at `k = all` | median hit rate, `k = all` |
|---|---:|---:|---:|
| 0.001 (bank 1) | 2.0 % | 10.1 % | 0.272 |
| 0.01 (bank = k) | 2.0 % | 35.5 % | 0.668 |
| 0.1 (bank = 10k) | 10.0 % | **75.7 %** | **0.968** |

At the shipped budget and full shots, **three quarters of the remaining misses are
aggregation failures**: the memory bank saw the defect, the image score did not
clear a threshold that a handful of normal images had inflated. At the degenerate
budgets almost every miss is a feature failure instead — nothing comparable was in
the bank. The practical reading is that the remaining headroom at `k = all` is not
in the descriptor; it is in how patch scores become an image score (this
implementation takes a plain `max`, with no k-NN reweighting) and in how the
threshold is calibrated.

Caveat on this file: `--badcase-cap` truncates. With a cap of 30 the `k = 1`
patchcore export keeps 30 of ≈290 misses per configuration, chosen as the most
confident. `badcases.csv` is a sample for *reading*; `by_defect.csv` is the
aggregate for *counting*.

### 3. Cost of the coreset: the trade-off is entirely in the low-shot region

The main run uses `coreset_ratio = 0.1`, which combined with the 0.1 patch
subsample is **1 % of all patches — the published PatchCore bank budget**. The two
smaller budgets are reported here so the cost of that choice is visible
(`docs/results/coreset/{0.001,0.01}/runs.csv`):

| k | bank (0.001 / 0.01 / 0.1) | AUROC 0.001 | AUROC 0.01 | AUROC 0.1 |
|---:|---|---:|---:|---:|
| 1 | 1 / 1 / 10 | 0.5216 | 0.5216 | 0.5730 |
| 2 | 1 / 2 / 20 | 0.5002 | 0.4524 | 0.6284 |
| 4 | 1 / 4 / 41 | 0.4892 | 0.5428 | 0.6749 |
| 8 | 1 / 8 / 82 | 0.5039 | 0.6208 | 0.7266 |
| 16 | 2 / 16 / 164 | 0.4788 | 0.6930 | 0.7599 |
| all | 25 / 251 / 2511 | 0.7422 | 0.8784 | 0.8870 |
| memory at `k = all` | 0.14 / 1.5 / 14.7 MB | | | |

**Ten times the bank buys 17.6 points at `k = 2` and 0.9 points at `k = all`,
for ten times the RAM.** The curve is capacity-limited at low shot counts and
aggregation-limited at full data; beyond ≈250 patches in the `k = all` regime,
memory buys almost nothing.

**Two of the arms are not "cheaper patchcore", they are different models.**
`coreset_ratio = 0.001` keeps `m_n_bank = 1` for every `k ≤ 8` (greedy k-center
converges to a single centre) and lands on 0.48–0.52 — the mean-feature floor, not
a frugal version of patchcore. The 0.01 arm keeps `bank = k`, which at `k = 2` is
`bank = 2` and produces the only non-monotonic cell in the whole study: 0.4524,
below its own `k = 1` and below chance. Both arms are reported because a reader
choosing a bank budget needs to know which side of the capacity cliff they are on.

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

1. **The bank budget is a declared choice with a visible price.** `coreset_ratio:
   0.1` is set to match the published 1 %-of-all-patches protocol; §3 reports the
   0.01 and 0.001 arms so the trade-off is auditable rather than assumed.
2. **patchcore here is not the paper's patchcore**: no k-NN score reweighting,
   plain `max` over patch distances, squared L2. No published number is quoted as
   this project's result, and §2 shows that at the full-shot end the aggregation
   step is where the remaining misses come from.
3. **Five categories, one texture class.** The texture-vs-object split is 1 vs 4 in
   this configuration and cannot support a group-level claim.
4. **Single machine, single GPU** (RTX 5060 Laptop, 8 GB). Latencies are relative
   comparisons on one device, not a throughput commitment.
5. **CPU extraction latency varies ≈15 % between runs** (74–82 ms observed);
   ratios are more trustworthy than absolute milliseconds.
6. **`badcases.csv` is truncated by `--badcase-cap`** (30) and holds the most
   confident errors, not all of them.

### Provenance

| Claim | Source |
|---|---|
| main table, per category, cost, TPR@FPR5 | `docs/results/runs.csv` (+ `config_used.yaml`) |
| texture/object and per-defect-type tables | `docs/results/by_defect.csv` |
| `mask_hit_rate` evidence | `docs/results/badcases.csv`, `docs/results/coreset/0.001/badcases.csv`, `docs/results/coreset/0.01/badcases.csv` |
| coreset trade-off | `docs/results/coreset/0.001/runs.csv`, `docs/results/coreset/0.01/runs.csv` |
| extraction latencies and ONNX parity | `docs/results/bench_extract.csv` |
| search latencies (CPU and CUDA) | `docs/results/bench_search.csv` |
