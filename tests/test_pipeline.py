"""End-to-end: the sweep must produce a CSV, and re-running it must produce the
same numbers (that is the whole premise of a benchmark)."""

from __future__ import annotations

import pandas as pd
import pytest

from fsad.config import load
from fsad.evaluate import run_sweep, subsample_balanced
from fsad.report import build_report

BASE_OVERRIDES = {
    "data.image_size": 64,
    "model.backbone": "resnet18",
    "model.pretrained": False,
    "model.batch_size": 4,
    "eval.device": "cpu",
    "eval.pixel_smooth_sigma": 0.0,
    "patchcore.sampling_ratio": 0.5,
    "patchcore.coreset_ratio": 0.1,
    "padim.embed_dim": 16,
}


def _cfg(root, **extra):
    overrides = dict(BASE_OVERRIDES)
    overrides.update(
        {
            "data.root": str(root),
            "data.categories": ["widget"],
            "eval.shots": [1, "all"],
            "eval.seeds": [0],
            "eval.methods": ["patchcore", "padim", "meanfeat"],
        }
    )
    overrides.update(extra)
    return load(None, overrides=overrides)


def test_sweep_writes_one_row_per_configuration(dataset, tmp_path):
    rows = run_sweep(_cfg(dataset), out_csv=tmp_path / "runs.csv", verbose=False)
    assert len(rows) == 3 * 2 * 1  # methods x shots x seeds
    df = pd.read_csv(tmp_path / "runs.csv")
    for column in ("category", "method", "shots", "image_auroc", "pixel_auroc", "tpr_at_fpr5"):
        assert column in df.columns
    assert set(df["method"]) == {"patchcore", "padim", "meanfeat"}
    assert df["image_auroc"].between(0.0, 1.0).all()
    # the k=1 row must actually have used a single normal image
    assert (df[df["shots"] == "1"]["n_train_used"] == 1).all()
    assert (df[df["shots"] == "all"]["n_train_used"] == 8).all()


def test_sweep_is_reproducible_regardless_of_ambient_rng(dataset, tmp_path):
    """The backbone may be randomly initialised (`pretrained: false`), so the same
    config must still produce the same numbers no matter what global torch RNG
    state the caller happens to leave behind."""
    import torch

    cfg = _cfg(dataset, **{"eval.methods": ["meanfeat"], "eval.shots": [4]})
    torch.manual_seed(1111)
    first = run_sweep(cfg, out_csv=tmp_path / "a.csv", verbose=False)
    torch.manual_seed(2222)
    second = run_sweep(cfg, out_csv=tmp_path / "b.csv", verbose=False)
    assert [r["image_auroc"] for r in first] == pytest.approx([r["image_auroc"] for r in second])
    assert [r["pixel_auroc"] for r in first] == pytest.approx([r["pixel_auroc"] for r in second])


def test_report_renders_tables_and_figures(dataset, tmp_path):
    runs = tmp_path / "runs.csv"
    run_sweep(_cfg(dataset), out_csv=runs, verbose=False)
    out_md = build_report(
        runs_csv=runs,
        bench_dir=tmp_path / "bench",
        out_md=tmp_path / "docs" / "RESULTS.md",
        fig_dir=tmp_path / "docs" / "figures",
    )
    text = out_md.read_text(encoding="utf-8")
    assert "| method | shots |" in text
    assert "patchcore" in text
    assert (tmp_path / "docs" / "figures" / "fig_fewshot_curve.png").is_file()


def test_subsample_balanced_keeps_both_classes(dataset):
    from fsad.data import build_index

    index = build_index(dataset, "widget")
    picked = subsample_balanced(index.test, 4)
    assert len(picked) == 4
    assert {s.label for s in picked} == {0, 1}


def test_cli_check_and_info(dataset, tmp_path):
    from fsad.cli import main

    assert main(["info"]) == 0
    out = tmp_path / "integrity.md"
    code = main(
        ["check", "--root", str(dataset), "--categories", "widget", "--no-md5", "--out", str(out)]
    )
    assert code == 0
    assert "Dataset integrity report" in out.read_text(encoding="utf-8")


def test_cli_eval_end_to_end(dataset, tmp_path):
    import yaml

    from fsad.cli import main

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "data": {"root": str(dataset), "categories": ["widget"], "image_size": 64},
                "model": {"backbone": "resnet18", "pretrained": False, "batch_size": 4},
                "eval": {
                    "methods": ["meanfeat"],
                    "shots": [2],
                    "seeds": [0],
                    "device": "cpu",
                    "pixel_smooth_sigma": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    out_csv = tmp_path / "runs.csv"
    code = main(["--config", str(cfg_path), "eval", "--out", str(out_csv)])
    assert code == 0
    assert pd.read_csv(out_csv).shape[0] == 1
    # the resolved config must be snapshotted next to the results
    assert (tmp_path / "config_used.yaml").is_file()

    assert main(["report", "--runs", str(out_csv), "--bench-dir", str(tmp_path), "--out", str(tmp_path / "R.md"), "--fig-dir", str(tmp_path / "figs")]) == 0
    assert (tmp_path / "R.md").is_file()


def test_repeated_set_flags_accumulate():
    """`--set a=1 --set b=2` must keep both overrides, not silently drop the first."""
    from fsad.cli import _parse_sets, build_parser

    args = build_parser().parse_args(
        ["eval", "--set", "eval.image_agg=max", "--set", "patchcore.coreset_ratio=0.3"]
    )
    overrides = _parse_sets(args.sets)
    assert overrides == {"eval.image_agg": "max", "patchcore.coreset_ratio": 0.3}
