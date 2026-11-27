"""Deployment profiling: ONNX parity and the bank-search timing."""

from __future__ import annotations

import pandas as pd
import pytest

from fsad.bench import bench_extractor, bench_search, export_onnx, onnx_parity, run_bench
from fsad.features import FeatureExtractor


@pytest.fixture(scope="module")
def extractor():
    ex = FeatureExtractor(backbone="resnet18", pretrained=False, patch_size=3)
    ex.warmup(64)
    return ex


def test_onnx_export_matches_torch(extractor, tmp_path):
    pytest.importorskip("onnxruntime")
    try:
        path = export_onnx(extractor, tmp_path / "extractor.onnx", 64)
    except Exception as exc:  # pragma: no cover - depends on the torch/onnx pair
        pytest.skip(f"onnx export unavailable in this environment: {type(exc).__name__}: {exc}")
    result = onnx_parity(extractor, path, 64)
    assert result["onnx_parity_ok"], result
    assert result["onnx_max_abs_diff"] < 1e-4


def test_bench_extractor_records_cpu_latency(tiny_cfg, tmp_path):
    rows = bench_extractor(tiny_cfg, onnx_path=None, out_csv=tmp_path / "extract.csv")
    assert rows, "no benchmark rows"
    assert {"backend", "ms_per_image", "images_per_sec"} <= set(rows[0])
    assert pd.read_csv(tmp_path / "extract.csv").shape[0] == len(rows)


def test_bench_search_scales_with_bank_size(tiny_cfg, tmp_path):
    rows = bench_search(tiny_cfg, out_csv=tmp_path / "search.csv")
    by_device: dict[str, list[dict]] = {}
    for row in rows:
        by_device.setdefault(row["device"], []).append(row)
    # CPU is always measured; CUDA is added when the machine has it.
    assert "cpu" in by_device
    for device_rows in by_device.values():
        assert len(device_rows) == 4
        assert [r["bank_size"] for r in device_rows] == [256, 1024, 4096, 16384]
        assert all(r["n_patches"] == 64 for r in device_rows)


def test_run_bench_writes_both_csvs(tiny_cfg, tmp_path):
    result = run_bench(tiny_cfg, out_dir=tmp_path, skip_onnx=True)
    assert (tmp_path / "bench_extract.csv").is_file()
    assert (tmp_path / "bench_search.csv").is_file()
    assert result["extract"] and result["search"]


def test_patch_scores_to_maps_upsamples_to_image_size():
    import torch

    from fsad.evaluate import patch_scores_to_maps

    maps = patch_scores_to_maps(torch.rand(2, 64), image_size=32, sigma=0.0)
    assert maps.shape == (2, 32, 32)


def test_patch_scores_to_maps_rejects_non_square_grids():
    import torch

    from fsad.evaluate import patch_scores_to_maps

    with pytest.raises(ValueError):
        patch_scores_to_maps(torch.rand(2, 10), image_size=32, sigma=0.0)
