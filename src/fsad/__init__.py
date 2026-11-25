"""fsad-bench: few-shot industrial anomaly detection benchmark.

The package is intentionally small and dependency-light so that every number
in the accompanying report can be traced back to a few hundred lines of code.

Layout
------
config      config loading / deep-merge with defaults
data        MVTec AD index, deterministic k-shot sampling, integrity checks
features    frozen pretrained backbone -> patch descriptors (ONNX-exportable)
methods     PatchCore, PaDiM and a mean-feature floor baseline
metrics     AUROC (tie-aware), TPR@FPR, per-region overlap
evaluate    the sweep driver: category x method x shots x seed
bench       latency / memory / ONNX-parity profiling
report      aggregation into markdown tables and figures
"""

__version__ = "0.1.0"
