"""Command line entry point: ``python -m fsad <command>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fsad import __version__
from fsad.config import load


def _parse_shots(values) -> list | None:
    if values is None:
        return None
    out = []
    for value in values:
        text = str(value).strip().lower()
        out.append("all" if text in ("all", "-1", "full") else int(text))
    return out


def _coerce(text: str):
    """Turn a CLI string into the closest Python type (used by --set)."""
    low = text.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    if "," in text:
        return [_coerce(part) for part in text.split(",")]
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _parse_sets(items) -> dict:
    """``--set patchcore.coreset_ratio=0.001`` -> ``{"patchcore.coreset_ratio": 0.001}``."""
    overrides: dict = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        overrides[key.strip()] = _coerce(value)
    return overrides


def _apply_common(cfg, args) -> None:
    if getattr(args, "categories", None):
        cfg.set("data.categories", list(args.categories))
    if getattr(args, "root", None):
        cfg.set("data.root", args.root)
    if getattr(args, "device", None):
        cfg.set("eval.device", args.device)
        cfg.set("bench.device", args.device)
    if getattr(args, "image_size", None):
        cfg.set("data.image_size", args.image_size)


def cmd_info(args) -> int:
    import torch
    import torchvision

    cfg = load(args.config)
    _apply_common(cfg, args)
    print(f"fsad-bench {__version__}")
    print(f"torch      {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu        {torch.cuda.get_device_name(0)}")
        free, total = torch.cuda.mem_get_info()
        print(f"vram       {free / 2**30:.1f} / {total / 2**30:.1f} GiB free")
    print(f"torchvision{torchvision.__version__}")
    for name in ("onnx", "onnxruntime", "pandas", "scipy", "matplotlib"):
        try:
            mod = __import__(name)
            print(f"{name:11s}{getattr(mod, '__version__', '?')}")
        except Exception:
            print(f"{name:11s}-- not installed")
    print(f"dataset    {cfg.get('data.root')}  categories={cfg.get('data.categories')}")
    return 0


def cmd_check(args) -> int:
    from fsad.data import DOWNLOAD_HINT, check_integrity, format_report

    cfg = load(args.config)
    _apply_common(cfg, args)
    root = cfg.get("data.root")
    if not Path(root).is_dir():
        print(DOWNLOAD_HINT, file=sys.stderr)
        return 2
    report = check_integrity(root, cfg.get("data.categories"), use_md5=not args.no_md5)
    text = format_report(report)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 1 if report["errors"] else 0


def cmd_download(args) -> int:
    from fsad.data import DOWNLOAD_HINT, extract_archive

    cfg = load(args.config)
    _apply_common(cfg, args)
    root = Path(cfg.get("data.root"))
    if not args.archive:
        print(DOWNLOAD_HINT)
        return 0
    extract_archive(args.archive, root)
    print(f"extracted {args.archive} -> {root}")
    print("now run: python -m fsad check")
    return 0


def cmd_eval(args) -> int:
    from fsad.evaluate import run_sweep, summarise

    cfg = load(args.config, overrides=_parse_sets(args.sets))
    _apply_common(cfg, args)
    if args.smoke:
        args.limit = args.limit or 8
        cfg.set("eval.shots", [1, "all"])
        cfg.set("eval.seeds", [0])
        if not args.methods:
            cfg.set("eval.methods", ["patchcore", "meanfeat"])
        print("[fsad] smoke mode: 8 test images, shots=[1, all], seeds=[0]")
    if args.methods:
        cfg.set("eval.methods", list(args.methods))
    if args.shots:
        cfg.set("eval.shots", _parse_shots(args.shots))
    if args.seeds:
        cfg.set("eval.seeds", list(args.seeds))
    if args.pro:
        cfg.set("eval.pro", True)

    out_csv = Path(args.out)
    cfg_out = out_csv.parent / "config_used.yaml"
    cfg.save(cfg_out)
    defect_csv = None if args.no_defect else out_csv.parent / "by_defect.csv"
    badcase_csv = None if args.no_badcase else out_csv.parent / "badcases.csv"

    rows = run_sweep(
        cfg,
        out_csv=out_csv,
        categories=args.categories or None,
        methods=list(cfg.get("eval.methods")),
        shots=list(cfg.get("eval.shots")),
        seeds=list(cfg.get("eval.seeds")),
        limit_test=args.limit,
        defect_csv=defect_csv,
        badcase_csv=badcase_csv,
        badcase_cap=args.badcase_cap,
    )
    print()
    print(summarise(rows))
    print(f"\nconfig snapshot -> {cfg_out}")
    return 0 if rows else 1


def cmd_bench(args) -> int:
    cfg = load(args.config)
    _apply_common(cfg, args)
    from fsad.bench import run_bench

    result = run_bench(cfg, out_dir=args.out_dir, skip_onnx=args.skip_onnx)
    print(f"[fsad] extract rows: {len(result['extract'])}, search rows: {len(result['search'])}")
    if result["onnx"]:
        print(f"[fsad] onnx parity: {result['onnx']}")
    return 0


def cmd_report(args) -> int:
    from fsad.report import build_report

    out = build_report(
        runs_csv=args.runs,
        bench_dir=args.bench_dir,
        out_md=args.out,
        fig_dir=args.fig_dir,
        defect_csv=args.defect_runs,
        prose_md=args.findings,
    )
    print(f"wrote {out}")
    return 0


def cmd_badcase(args) -> int:
    from fsad.badcase import build_badcase_report

    out = build_badcase_report(
        runs_csv=args.runs,
        badcases_csv=args.badcases,
        out_md=args.out,
        defects_csv=args.defects,
    )
    print(f"wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fsad",
        description="fsad-bench: few-shot industrial anomaly detection benchmark",
    )
    parser.add_argument("--version", action="version", version=f"fsad-bench {__version__}")
    parser.add_argument("--config", default=None, help="path to a YAML config")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        # SUPPRESS so `fsad eval` does not clobber a --config given before the subcommand.
        p.add_argument("--config", default=argparse.SUPPRESS, help="path to a YAML config")
        p.add_argument("--root", default=None, help="dataset root (overrides data.root)")
        p.add_argument("--categories", nargs="+", default=None, help="subset of categories")
        p.add_argument("--device", default=None, help="cpu | cuda | auto")

    p_info = sub.add_parser("info", help="show environment and resolved config")
    p_info.add_argument("--image-size", type=int, default=None)
    add_common(p_info)
    p_info.set_defaults(func=cmd_info)

    p_check = sub.add_parser("check", help="validate dataset layout, duplicates and leaks")
    p_check.add_argument("--image-size", type=int, default=None)
    p_check.add_argument("--no-md5", action="store_true", help="skip duplicate/leak checks (fast)")
    p_check.add_argument("--out", default="docs/results/integrity.md")
    add_common(p_check)
    p_check.set_defaults(func=cmd_check)

    p_dl = sub.add_parser("download", help="explain or extract an MVTec-style archive")
    p_dl.add_argument("--archive", default=None, help="local zip of a MVTec-style dataset")
    add_common(p_dl)
    p_dl.set_defaults(func=cmd_download)

    p_eval = sub.add_parser("eval", help="run the method x shots x seed sweep")
    p_eval.add_argument("--image-size", type=int, default=None)
    p_eval.add_argument("--methods", nargs="+", default=None)
    p_eval.add_argument("--shots", nargs="+", default=None, help="e.g. --shots 1 2 4 all")
    p_eval.add_argument("--seeds", nargs="+", type=int, default=None)
    p_eval.add_argument("--limit", type=int, default=0, help="cap test images per category")
    p_eval.add_argument("--pro", action="store_true", help="also compute per-region overlap (slow)")
    p_eval.add_argument("--smoke", action="store_true", help="tiny run to verify the pipeline")
    p_eval.add_argument(
        "--set",
        dest="sets",
        nargs="+",
        action="extend",
        default=None,
        metavar="KEY=VALUE",
        help="override any config key, e.g. --set patchcore.coreset_ratio=0.001. "
        "Repeatable: --set a=1 --set b=2 keeps both (a bare second --set would "
        "otherwise silently discard the first).",
    )
    p_eval.add_argument(
        "--no-defect",
        action="store_true",
        help="skip the per-defect-type AUROC CSV",
    )
    p_eval.add_argument(
        "--no-badcase",
        action="store_true",
        help="skip the false-positive/false-negative CSV",
    )
    p_eval.add_argument(
        "--badcase-cap",
        type=int,
        default=10,
        help="max FP and max FN exported per configuration",
    )
    p_eval.add_argument("--out", default="docs/results/runs.csv")
    add_common(p_eval)
    p_eval.set_defaults(func=cmd_eval)

    p_bench = sub.add_parser("bench", help="latency, memory and ONNX parity")
    p_bench.add_argument("--image-size", type=int, default=None)
    p_bench.add_argument("--out-dir", default="docs/results")
    p_bench.add_argument("--skip-onnx", action="store_true")
    add_common(p_bench)
    p_bench.set_defaults(func=cmd_bench)

    p_report = sub.add_parser("report", help="CSV -> markdown tables and figures")
    p_report.add_argument("--runs", default="docs/results/runs.csv")
    p_report.add_argument("--defect-runs", default="docs/results/by_defect.csv")
    p_report.add_argument("--bench-dir", default="docs/results")
    p_report.add_argument("--out", default="docs/RESULTS.md")
    p_report.add_argument("--fig-dir", default="docs/figures")
    p_report.add_argument(
        "--findings",
        default="docs/FINDINGS.md",
        help="hand-written findings to inline at the top (skip if the file is absent)",
    )
    p_report.set_defaults(func=cmd_report)

    p_bad = sub.add_parser(
        "badcase",
        help="test declared failure hypotheses against the bad-case export",
    )
    p_bad.add_argument("--runs", default="docs/results/runs.csv")
    p_bad.add_argument("--defects", default="docs/results/by_defect.csv")
    p_bad.add_argument("--badcases", default="docs/results/badcases.csv")
    p_bad.add_argument("--out", default="docs/BADCASE_REPORT.md")
    p_bad.set_defaults(func=cmd_badcase)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
