"""Deployment profiling: latency, throughput, peak memory and ONNX parity.

The interesting finding this module exists to produce: PatchCore is *not*
end-to-end exportable. The feature extractor exports cleanly to ONNX, but the
nearest-neighbour search over the memory bank does not, so a deployment has to
be split into "ONNX feature pass" + "vector search". Timing both halves
separately is therefore the only honest number -- a single end-to-end figure
would hide which half you actually have to optimise.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import torch

from fsad.evaluate import build_extractor
from fsad.methods import pairwise_min_dist
from fsad.utils import human_mb, peak_gpu_mb, reset_gpu_peak, resolve_device


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _time(fn, warmup: int, iters: int, device: torch.device) -> float:
    """Mean wall time of one call, in ms."""
    for _ in range(max(1, warmup)):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(max(1, iters)):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) / max(1, iters) * 1000.0


# --------------------------------------------------------------------------
# ONNX
# --------------------------------------------------------------------------
def export_onnx(extractor, path: str | Path, image_size: int, opset: int = 17) -> Path:
    """Export only the descriptor map (``B,3,S,S -> B,C,H,W``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, image_size, image_size, device=next(extractor.parameters()).device)
    dynamic_axes = {"images": {0: "batch"}, "features": {0: "batch"}}
    try:
        torch.onnx.export(
            extractor,
            dummy,
            str(path),
            input_names=["images"],
            output_names=["features"],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            extractor,
            dummy,
            str(path),
            input_names=["images"],
            output_names=["features"],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
        )
    return path


def onnx_parity(extractor, onnx_path: str | Path, image_size: int, samples: int = 3) -> dict:
    """Max absolute difference between torch and ONNX descriptor maps.

    The torch reference is run on a **CPU copy** of the extractor on purpose:

    * cuDNN executes convolutions in TF32 by default on Ampere and newer, which
      shifts activations by ~5e-3 relative to true fp32. Comparing a GPU tensor
      against an onnxruntime CPU tensor therefore measures the TF32 setting, not
      the export. (Reproduce: run this on a CUDA build without the CPU copy and
      watch the diff jump to ~5e-3.)
    * CPU-vs-CPU is also the comparison that matters, because the ONNX path is
      meant for CPU/edge deployment.
    """
    import copy

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    reference_model = copy.deepcopy(extractor).cpu().eval()
    max_diff = 0.0
    for seed in range(samples):
        torch.manual_seed(seed)
        x = torch.randn(2, 3, image_size, image_size)
        with torch.no_grad():
            ref = reference_model(x).numpy()
        got = session.run(None, {input_name: x.numpy()})[0]
        max_diff = max(max_diff, float(abs(ref - got).max()))
    return {
        "onnx_mb": human_mb(Path(onnx_path).stat().st_size),
        "onnx_max_abs_diff": max_diff,
        "onnx_parity_ok": bool(max_diff < 1e-4),
    }


# --------------------------------------------------------------------------
# benchmarks
# --------------------------------------------------------------------------
def _effective_iters(iters: int, batch_size: int, budget_images: int = 64) -> int:
    """Cap the number of timed images so CPU runs stay in the minutes range."""
    return max(1, min(iters, max(1, budget_images // max(batch_size, 1))))


def bench_extractor(cfg, onnx_path: str | Path | None = None, out_csv: str | Path | None = None) -> list[dict]:
    """Latency / throughput / peak memory for the feature-extraction stage.

    Four backends are measured so the comparison is apples-to-apples:

    * ``torch / cpu``  -- the honest edge baseline (what ONNX must beat)
    * ``torch / cuda`` -- fp32 and fp16, the training-side number
    * ``onnxruntime``  -- CPU, plus CUDA when the provider is available

    Mixing these into a single "latency" number would be the easiest way to
    publish something meaningless.
    """
    import copy

    image_size = int(cfg.get("data.image_size", 256))
    warmup = int(cfg.get("bench.warmup", 5))
    iters = int(cfg.get("bench.iters", 20))
    batch_sizes = list(cfg.get("bench.batch_sizes", [1, 8, 32]))
    device = resolve_device(cfg.get("bench.device", "auto"))

    extractor = build_extractor(cfg, device)
    n_params = sum(p.numel() for p in extractor.parameters())
    rows: list[dict] = []

    def record(backend: str, dtype: str, bs: int, ms: float, dev: str, extra: dict | None = None) -> None:
        rows.append(
            {
                "stage": "feature_extract",
                "backend": backend,
                "dtype": dtype,
                "device": dev,
                "batch_size": bs,
                "image_size": image_size,
                "ms_per_batch": round(ms, 2),
                "ms_per_image": round(ms / bs, 2),
                "images_per_sec": round(1000.0 * bs / ms, 1) if ms > 0 else float("nan"),
                "params_m": round(n_params / 1e6, 1),
                "timed_images": bs * _effective_iters(iters, bs),
                **(extra or {}),
            }
        )

    def run_torch(dev: torch.device, dtype: str) -> None:
        model = copy.deepcopy(extractor).to(dev).eval()
        if dtype == "fp16":
            model = model.half()
        torch_dtype = torch.float16 if dtype == "fp16" else torch.float32
        for bs in batch_sizes:
            x = torch.randn(bs, 3, image_size, image_size, device=dev, dtype=torch_dtype)
            reset_gpu_peak(dev)
            with torch.no_grad():
                ms = _time(lambda: model(x), warmup, _effective_iters(iters, bs), dev)
            record("torch", dtype, bs, ms, dev.type, {"peak_gpu_mb": peak_gpu_mb(dev)})

    run_torch(torch.device("cpu"), "fp32")
    if device.type == "cuda":
        run_torch(device, "fp32")
        run_torch(device, "fp16")

    if onnx_path is not None and Path(onnx_path).is_file():
        try:
            import onnxruntime as ort

            available = ort.get_available_providers()
        except Exception as exc:  # pragma: no cover - environment dependent
            print(f"[fsad] onnxruntime bench skipped: {type(exc).__name__}: {exc}")
            available = []

        providers = [("CPUExecutionProvider", "cpu")]
        if "CUDAExecutionProvider" in available:
            providers.append(("CUDAExecutionProvider", "cuda"))
        for provider, dev_name in providers:
            try:
                session = ort.InferenceSession(
                    str(onnx_path),
                    providers=[provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"],
                )
                input_name = session.get_inputs()[0].name
                for bs in batch_sizes:
                    x = torch.randn(bs, 3, image_size, image_size).numpy()
                    ms = _time(
                        lambda: session.run(None, {input_name: x}),
                        warmup,
                        _effective_iters(iters, bs),
                        torch.device(dev_name),
                    )
                    record("onnxruntime", "fp32", bs, ms, dev_name, {"peak_gpu_mb": float("nan")})
            except Exception as exc:  # pragma: no cover - environment dependent
                print(f"[fsad] onnxruntime/{provider} skipped: {type(exc).__name__}: {exc}")

    _write_csv(rows, out_csv)
    return rows


def bench_search(cfg, out_csv: str | Path | None = None) -> list[dict]:
    """Latency of the memory-bank search stage alone (not ONNX-exportable).

    Measured on CPU *and* on the configured device when a GPU is present. The
    search half is precisely the cost a CPU-only deployment cannot escape, so a
    GPU-only number would leave "what does this cost without a GPU?" unanswered --
    and the extract side of the same table already reports a CPU baseline.
    """
    device = resolve_device(cfg.get("bench.device", "auto"))
    image_size = int(cfg.get("data.image_size", 256))
    warmup = int(cfg.get("bench.warmup", 5))
    iters = int(cfg.get("bench.iters", 10))

    extractor = build_extractor(cfg, device)
    n_patches = extractor.num_patches
    dim = extractor.out_channels
    rows: list[dict] = []

    devices = [torch.device("cpu")]
    if device.type == "cuda":
        devices.append(device)

    for dev in devices:
        for bank_size in (256, 1024, 4096, 16384):
            bank = torch.randn(bank_size, dim, device=dev)
            queries = torch.randn(1, n_patches, dim, device=dev)
            reset_gpu_peak(dev)
            ms = _time(lambda: pairwise_min_dist(queries, bank), warmup, iters, dev)
            rows.append(
                {
                    "stage": "bank_search",
                    "backend": "torch-cdist",
                    "dtype": "fp32",
                    "device": dev.type,
                    "batch_size": 1,
                    "image_size": image_size,
                    "bank_size": bank_size,
                    "n_patches": n_patches,
                    "patch_dim": dim,
                    "ms_per_batch": round(ms, 2),
                    "ms_per_image": round(ms, 2),
                    "images_per_sec": round(1000.0 / ms, 1) if ms > 0 else float("nan"),
                    "peak_gpu_mb": peak_gpu_mb(dev),
                }
            )
    _write_csv(rows, out_csv)
    return rows


def run_bench(cfg, out_dir: str | Path = "docs/results", skip_onnx: bool = False) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_size = int(cfg.get("data.image_size", 256))
    device = resolve_device(cfg.get("bench.device", "auto"))

    onnx_path = None
    parity: dict = {}
    if not skip_onnx:
        extractor = build_extractor(cfg, device)
        try:
            onnx_path = export_onnx(extractor, out_dir / "feature_extractor.onnx", image_size)
            parity = onnx_parity(extractor, onnx_path, image_size)
            print(f"[fsad] onnx: {parity}", flush=True)
            if not parity["onnx_parity_ok"]:
                print("[fsad] WARNING: ONNX parity above 1e-4 -- do not quote these numbers", flush=True)
        except Exception as exc:  # pragma: no cover - environment dependent
            print(f"[fsad] ONNX export failed: {type(exc).__name__}: {exc}", flush=True)
            onnx_path = None

    extract_rows = bench_extractor(cfg, onnx_path, out_csv=out_dir / "bench_extract.csv")
    search_rows = bench_search(cfg, out_csv=out_dir / "bench_search.csv")
    return {"extract": extract_rows, "search": search_rows, "onnx": parity}


def _write_csv(rows: list[dict], out_csv: str | Path | None) -> None:
    if not rows or out_csv is None:
        return
    import pandas as pd

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
