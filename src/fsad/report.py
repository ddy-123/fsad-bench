"""Turn raw CSV rows into markdown tables and figures.

The report is generated, never hand-edited: every table cell must be traceable to
a row in ``docs/results/runs.csv`` and a command in ``docs/PROTOCOL.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SHOT_ORDER = ["1", "2", "4", "8", "16", "32", "64", "all"]
METHOD_ORDER = ["patchcore", "padim", "meanfeat"]


def _order_shots(values) -> list[str]:
    present = [str(v) for v in dict.fromkeys(values)]
    return sorted(present, key=lambda v: (SHOT_ORDER.index(v) if v in SHOT_ORDER else 99, v))


def _order_methods(values) -> list[str]:
    present = [str(v) for v in dict.fromkeys(values)]
    return sorted(present, key=lambda v: (METHOD_ORDER.index(v) if v in METHOD_ORDER else 99, v))


def load_runs(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["shots"] = df["shots"].astype(str)
    return df


def _fmt(mean: float, std: float, digits: int = 4) -> str:
    if pd.isna(mean):
        return "-"
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def load_defects(path: str | Path | None) -> pd.DataFrame | None:
    """Load the per-defect-type CSV, or None when the sweep did not produce one."""
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    df["shots"] = df["shots"].astype(str)
    return df


def table_by_group(defects: pd.DataFrame | None) -> str:
    """group x method x shots -- the texture/object cold-start split."""
    if defects is None:
        return "_no `by_defect.csv`: run `python -m fsad eval` without `--no-defect`_"
    shots = _order_shots(defects["shots"])
    methods = _order_methods(defects["method"])
    groups = list(dict.fromkeys(defects["group"]))
    lines = [
        "| group | method | " + " | ".join(shots) + " |",
        "|---|---|" + "---:|" * len(shots),
    ]
    for group in groups:
        for method in methods:
            cells = []
            for shot in shots:
                cell = defects[
                    (defects["group"] == group) & (defects["method"] == method) & (defects["shots"] == shot)
                ]["image_auroc"]
                cells.append("-" if cell.empty else f"{cell.mean():.3f}")
            lines.append(f"| {group} | {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_by_defect(defects: pd.DataFrame | None, shots: str = "all") -> str:
    """category x defect type, one column per method, at the full shot count."""
    if defects is None:
        return "_no `by_defect.csv`: run `python -m fsad eval` without `--no-defect`_"
    sub = defects[defects["shots"] == shots]
    if sub.empty:
        sub = defects[defects["shots"] == _order_shots(defects["shots"])[-1]]
    methods = _order_methods(sub["method"])
    pairs = list(dict.fromkeys(zip(sub["category"], sub["defect"])))
    lines = [
        "| category | defect | n | " + " | ".join(methods) + " |",
        "|---|---|---:|" + "---:|" * len(methods),
    ]
    for category, defect in pairs:
        cell_df = sub[(sub["category"] == category) & (sub["defect"] == defect)]
        n = int(cell_df["n_defect"].max()) if "n_defect" in cell_df else 0
        cells = []
        for method in methods:
            cell = cell_df[cell_df["method"] == method]["image_auroc"]
            cells.append("-" if cell.empty else f"{cell.mean():.3f}")
        lines.append(f"| {category} | {defect} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_main(df: pd.DataFrame) -> str:
    """Method x shots, averaged over categories and seeds."""
    shots = _order_shots(df["shots"])
    methods = _order_methods(df["method"])
    lines = [
        "| method | shots | image AUROC | pixel AUROC | TPR@FPR5 | n |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for method in methods:
        for shot in shots:
            sub = df[(df["method"] == method) & (df["shots"] == shot)]
            if sub.empty:
                continue
            lines.append(
                f"| {method} | {shot} | {_fmt(sub['image_auroc'].mean(), sub['image_auroc'].std())} | "
                f"{_fmt(sub['pixel_auroc'].mean(), sub['pixel_auroc'].std())} | "
                f"{_fmt(sub['tpr_at_fpr5'].mean(), sub['tpr_at_fpr5'].std())} | {len(sub)} |"
            )
    return "\n".join(lines)


def table_by_category(df: pd.DataFrame, shots: str = "all") -> str:
    sub = df[df["shots"] == shots]
    if sub.empty:
        sub = df[df["shots"] == _order_shots(df["shots"])[-1]]
    methods = _order_methods(sub["method"])
    categories = list(dict.fromkeys(sub["category"]))
    header = "| category | " + " | ".join(methods) + " |"
    sep = "|---|" + "---:|" * len(methods)
    lines = [header, sep]
    for category in categories:
        cells = []
        for method in methods:
            cell = sub[(sub["category"] == category) & (sub["method"] == method)]["image_auroc"]
            cells.append("-" if cell.empty else f"{cell.mean():.4f}")
        lines.append(f"| {category} | " + " | ".join(cells) + " |")
    # mean row
    cells = []
    for method in methods:
        cell = sub[sub["method"] == method]["image_auroc"]
        cells.append("-" if cell.empty else f"**{cell.mean():.4f}**")
    lines.append("| **mean** | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_cost(df: pd.DataFrame) -> str:
    """What each method costs: bank size, memory, fit and per-image latency."""
    shots = _order_shots(df["shots"])
    methods = _order_methods(df["method"])
    lines = [
        "| method | shots | bank patches | bank MB | fit ms | ms / image |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for method in methods:
        for shot in shots:
            sub = df[(df["method"] == method) & (df["shots"] == shot)]
            if sub.empty:
                continue
            bank = sub["m_n_bank"].mean() if "m_n_bank" in sub else np.nan
            bank_mb = sub["m_bank_mb"].mean() if "m_bank_mb" in sub else np.nan
            lines.append(
                f"| {method} | {shot} | "
                f"{'-' if pd.isna(bank) else f'{bank:.0f}'} | "
                f"{'-' if pd.isna(bank_mb) else f'{bank_mb:.1f}'} | "
                f"{sub['fit_ms'].mean():.1f} | {sub['ms_per_image'].mean():.2f} |"
            )
    return "\n".join(lines)


def table_bench(bench_csv: str | Path) -> str:
    path = Path(bench_csv)
    if not path.is_file():
        return "_no benchmark CSV yet: run `python -m fsad bench`_"
    df = pd.read_csv(path)
    lines = [
        "| stage | backend | dtype | device | batch | ms / image | img / s | peak GPU MB |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        peak = r.get("peak_gpu_mb", np.nan)
        lines.append(
            f"| {r['stage']} | {r['backend']} | {r['dtype']} | {r['device']} | {int(r['batch_size'])} | "
            f"{r['ms_per_image']:.2f} | {r['images_per_sec']:.0f} | "
            f"{'-' if pd.isna(peak) else f'{peak:.0f}'} |"
        )
    return "\n".join(lines)


def table_bench_search(bench_csv: str | Path) -> str:
    """The bank-search half of the deployment split -- the part ONNX cannot carry.

    Kept as its own table on purpose: PROTOCOL.md §7 measures extraction and search
    separately, so a report that showed only the extraction half would quietly drop
    the stage that dominates once the memory bank grows.
    """
    path = Path(bench_csv)
    if not path.is_file():
        return "_no bank-search CSV yet: run `python -m fsad bench`_"
    df = pd.read_csv(path)
    lines = [
        "| backend | device | bank size | patches | ms / image | img / s | peak GPU MB |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        peak = r.get("peak_gpu_mb", np.nan)
        lines.append(
            f"| {r['backend']} | {r['device']} | {int(r['bank_size'])} | {int(r['n_patches'])} | "
            f"{r['ms_per_image']:.2f} | {r['images_per_sec']:.0f} | "
            f"{'-' if pd.isna(peak) else f'{peak:.0f}'} |"
        )
    return "\n".join(lines)


def fig_fewshot(df: pd.DataFrame, out: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # "all" is kept as a categorical tick rather than dropped: the full-data point
    # is the reference the cold-start numbers are read against.
    shots = _order_shots(df["shots"])
    if not shots:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=150)
    for method in _order_methods(df["method"]):
        means, stds = [], []
        for shot in shots:
            cell = df[(df["method"] == method) & (df["shots"] == shot)]["image_auroc"]
            means.append(cell.mean() if not cell.empty else np.nan)
            stds.append(cell.std() if len(cell) > 1 else 0.0)
        ax.errorbar(range(len(shots)), means, yerr=stds, marker="o", capsize=3, label=method)
    ax.set_xticks(range(len(shots)))
    ax.set_xticklabels(shots)
    ax.set_xlabel("normal training images (k)")
    ax.set_ylabel("image AUROC")
    ax.set_title("Cold-start degradation")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_per_category(df: pd.DataFrame, out: Path, shots: str = "all") -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = df[df["shots"] == shots]
    if sub.empty:
        return None
    methods = _order_methods(sub["method"])
    categories = list(dict.fromkeys(sub["category"]))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    for i, method in enumerate(methods):
        vals = [
            sub[(sub["category"] == c) & (sub["method"] == method)]["image_auroc"].mean()
            for c in categories
        ]
        ax.bar(np.arange(len(categories)) + i * width, vals, width, label=method)
    ax.set_xticks(np.arange(len(categories)) + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(categories, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("image AUROC")
    ax.set_title(f"Per-category (k={shots})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def build_report(
    runs_csv: str | Path = "docs/results/runs.csv",
    bench_dir: str | Path = "docs/results",
    out_md: str | Path = "docs/RESULTS.md",
    fig_dir: str | Path = "docs/figures",
    defect_csv: str | Path | None = "docs/results/by_defect.csv",
    prose_md: str | Path | None = None,
) -> Path:
    runs_csv = Path(runs_csv)
    if not runs_csv.is_file():
        raise FileNotFoundError(f"no runs CSV at {runs_csv}; run `python -m fsad eval` first")
    df = load_runs(runs_csv)
    bench_dir = Path(bench_dir)
    fig_dir = Path(fig_dir)
    defects = load_defects(defect_csv) if defect_csv else None

    # The four findings are the only hand-written part of this file. They live in
    # their own markdown file and are inlined here, so RESULTS.md stays regenerable
    # and a number can never drift away from the table it came from.
    prose_path = Path(prose_md) if prose_md else None
    findings = ""
    if prose_path is not None and prose_path.is_file():
        findings = prose_path.read_text(encoding="utf-8").strip()

    fig_curve = fig_fewshot(df, fig_dir / "fig_fewshot_curve.png")
    fig_cat = fig_per_category(df, fig_dir / "fig_per_category.png")

    first = df[df["shots"] == _order_shots(df["shots"])[0]]
    header_numbers = []
    for method in _order_methods(df["method"]):
        cell = first[first["method"] == method]["image_auroc"]
        if not cell.empty:
            header_numbers.append(f"- **{method}**, k={_order_shots(df['shots'])[0]}: image AUROC {cell.mean():.4f}")

    parts = [
        "# Results",
        "",
        "> Tables and figures are generated by `python -m fsad report` from "
        "`docs/results/*.csv`; do not hand-edit them. The *Findings* section is "
        "hand-written and inlined from `docs/FINDINGS.md` -- edit that file instead.",
        "",
        f"Rows: {len(df)} | categories: {', '.join(dict.fromkeys(df['category']))} | "
        f"seeds: {', '.join(str(s) for s in dict.fromkeys(df['seed']))}",
        "",
    ]
    if findings:
        parts += ["## Findings", "", findings, ""]
    parts += [
        "## Headline at the smallest shot count",
        "",
        *header_numbers,
        "",
        "## Main table (mean ± std over categories × seeds)",
        "",
        table_main(df),
        "",
        "## Per category",
        "",
        table_by_category(df),
        "",
        "## Attribution: texture vs. object parts",
        "",
        "One-vs-normal AUROC averaged over the defect types inside each group. "
        "Each cell is a mean over seeds and defect types, so it answers ",
        "_does the cold-start collapse hit texture classes harder?_",
        "",
        table_by_group(defects),
        "",
        "## Attribution: per defect type",
        "",
        "Each defect type scored against all normal test images of its category, "
        "at the full shot count. This is the table that says *what* is being missed, "
        "which a category-level AUROC cannot.",
        "",
        table_by_defect(defects),
        "",
        "## Cost",
        "",
        table_cost(df),
        "",
        "## Latency and memory: feature extraction",
        "",
        table_bench(bench_dir / "bench_extract.csv"),
        "",
        "## Latency and memory: memory-bank search",
        "",
        "The search half is timed on CPU as well as CUDA because it is the cost a "
        "CPU-only deployment cannot avoid, and it is the half that cannot be exported "
        "to ONNX at all.",
        "",
        table_bench_search(bench_dir / "bench_search.csv"),
        "",
        "## Figures",
        "",
        f"![few-shot curve]({_rel(fig_curve, out_md)})" if fig_curve else "",
        "",
        f"![per category]({_rel(fig_cat, out_md)})" if fig_cat else "",
        "",
    ]
    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(parts), encoding="utf-8")
    return out_md


def _rel(target: Path | None, from_md: str | Path) -> str:
    if target is None:
        return ""
    try:
        return str(Path(target).resolve().relative_to(Path(from_md).resolve().parent)).replace("\\", "/")
    except ValueError:
        return str(target).replace("\\", "/")
