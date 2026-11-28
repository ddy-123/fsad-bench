"""Dataset indexing, deterministic k-shot sampling and integrity checks.

Two layouts are understood:

* the MVTec AD folder layout, which has become the de-facto convention::

    <root>/<category>/
        train/good/*.png
        test/good/*.png
        test/<defect_type>/*.png
        ground_truth/<defect_type>/<stem>_mask.png

* the VisA raw layout, which is **not** the same thing::

    <root>/split_csv/1cls.csv            # category, split, label, image_path, mask_path
    <root>/<category>/Data/Images/Normal|Anomaly/*.JPG
    <root>/<category>/Data/Masks/Anomaly/*.png

VisA is indexed straight from its own split CSV instead of being converted: the
published split is the authoritative train/test division, and copying ~5 GB to
reshape the folders would also mean inventing a split when the file is missing.
An earlier version of this docstring claimed VisA "works unchanged", which was
false -- the raw download has no ``train/`` or ``test/`` directories at all.

Design note: a k-shot subset is a pure function of (category, k, seed). Sampling
never depends on directory listing order that could change between machines,
because :func:`list_images` sorts and :func:`seed_from` hashes the triple.
"""

from __future__ import annotations

import csv
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "test", "ground_truth")

# VisA ships its official 1-class split as a CSV next to the category folders.
VISA_SPLIT_CSV = Path("split_csv") / "1cls.csv"

# The header of that CSV is `object,split,label,image,mask`. Some third-party
# conversions rename the first/last columns, so the loader accepts both spellings
# instead of silently indexing zero rows -- which is exactly what happened the first
# time this ran against the real archive.
VISA_FIELD_ALIASES = {
    "category": ("category", "object"),
    "split": ("split",),
    "label": ("label",),
    "image_path": ("image_path", "image"),
    "mask_path": ("mask_path", "mask"),
}


def _visa_field_map(fieldnames) -> dict[str, str]:
    """Map our field names onto the actual CSV header, tolerating a BOM and case."""
    normalised = {
        str(name).strip().lstrip("\ufeff").lower(): name for name in (fieldnames or [])
    }
    resolved: dict[str, str] = {}
    for target, aliases in VISA_FIELD_ALIASES.items():
        for alias in aliases:
            if alias in normalised:
                resolved[target] = normalised[alias]
                break
        else:
            raise ValueError(
                f"VisA split CSV has no column for {target!r}; header is {sorted(normalised)}"
            )
    return resolved

# MVTec AD splits its 15 categories into 5 texture and 10 object-part classes.
# The distinction matters for attribution: texture categories tend to collapse
# first under a small shot budget, because their "normal" variation is itself
# high-frequency. Keeping the map here (rather than in the report) means every
# swept row can be tagged with its group.
MVTEC_TEXTURE_CATEGORIES = frozenset({"carpet", "grid", "leather", "tile", "wood"})
MVTEC_OBJECT_CATEGORIES = frozenset(
    {
        "bottle",
        "cable",
        "capsule",
        "hazelnut",
        "metal_nut",
        "pill",
        "screw",
        "toothbrush",
        "transistor",
        "zipper",
    }
)


def category_group(category: str, overrides: dict | None = None) -> str:
    """``texture`` / ``object`` / ``unmapped``, with config overrides for custom sets."""
    if overrides and category in overrides:
        return str(overrides[category])
    if category in MVTEC_TEXTURE_CATEGORIES:
        return "texture"
    if category in MVTEC_OBJECT_CATEGORIES:
        return "object"
    return "unmapped"



@dataclass(frozen=True)
class Sample:
    """One image, with its label and (optionally) its ground-truth mask."""

    path: Path
    label: int  # 0 = normal, 1 = defective
    defect: str  # "good" or the defect type name
    mask: Path | None = None

    @property
    def name(self) -> str:
        return self.path.stem


@dataclass
class CategoryIndex:
    category: str
    root: Path
    train_good: list[Sample]
    test: list[Sample]

    @property
    def defect_types(self) -> list[str]:
        return sorted({s.defect for s in self.test if s.label == 1})

    def summary(self) -> dict:
        return {
            "category": self.category,
            "n_train_good": len(self.train_good),
            "n_test": len(self.test),
            "n_test_normal": sum(1 for s in self.test if s.label == 0),
            "n_test_defect": sum(1 for s in self.test if s.label == 1),
            "defect_types": self.defect_types,
        }


def list_images(directory: Path) -> list[Path]:
    """Sorted image files directly inside ``directory`` (non-recursive)."""
    if not directory.is_dir():
        return []
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS),
        key=lambda p: p.name,
    )


def mask_path_for(gt_dir: Path, stem: str) -> Path | None:
    """MVTec convention is ``<stem>_mask.png``; a few mirrors drop the suffix."""
    for candidate in (gt_dir / f"{stem}_mask.png", gt_dir / f"{stem}.png", gt_dir / f"{stem}_mask.png".upper()):
        if candidate.is_file():
            return candidate
    for candidate in gt_dir.glob(f"{stem}*"):
        if candidate.is_file() and candidate.suffix.lower() in IMG_EXTS:
            return candidate
    return None


def is_visa_root(root: str | Path) -> bool:
    """True when ``root`` carries VisA's official split CSV."""
    return (Path(root) / VISA_SPLIT_CSV).is_file()


def visa_categories(root: str | Path) -> list[str]:
    """Categories listed in VisA's split CSV, in file order."""
    csv_path = Path(root) / VISA_SPLIT_CSV
    seen: dict[str, None] = {}
    with csv_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = _visa_field_map(reader.fieldnames)
        for row in reader:
            seen.setdefault((row.get(fields["category"]) or "").strip(), None)
    return [c for c in seen if c]


def _build_visa_index(root: Path, category: str) -> CategoryIndex:
    """Index one VisA category from ``split_csv/1cls.csv``.

    VisA has no defect taxonomy: every anomalous image lives under ``Anomaly/``,
    so the defect label is the single string ``anomaly``. Per-defect attribution
    therefore degenerates on this dataset, which is a property of the data, not of
    the loader.
    """
    csv_path = root / VISA_SPLIT_CSV
    train_good: list[Sample] = []
    test: list[Sample] = []
    with csv_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = _visa_field_map(reader.fieldnames)
        for row in reader:
            if (row.get(fields["category"]) or "").strip() != category:
                continue
            split = (row.get(fields["split"]) or "").strip().lower()
            label = (row.get(fields["label"]) or "").strip().lower()
            rel_image = (row.get(fields["image_path"]) or "").strip()
            if not rel_image:
                continue
            image = root / rel_image
            if split == "train":
                if label == "normal":
                    train_good.append(Sample(image, 0, "good"))
                continue
            if label == "normal":
                test.append(Sample(image, 0, "good"))
                continue
            rel_mask = (row.get(fields["mask_path"]) or "").strip()
            mask = root / rel_mask if rel_mask else None
            if mask is not None and not mask.is_file():
                mask = None
            test.append(Sample(image, 1, "anomaly", mask))

    train_good.sort(key=lambda s: s.path.name)
    test.sort(key=lambda s: (s.label, s.path.name))
    return CategoryIndex(category=category, root=root / category, train_good=train_good, test=test)


def build_index(root: str | Path, category: str) -> CategoryIndex:
    """Index one category. Missing directories yield empty lists, not exceptions.

    Dispatches on the layout: a VisA root is recognised by its ``split_csv/1cls.csv``
    and indexed from that file; everything else is read as the MVTec folder layout.
    """
    root = Path(root)
    cdir = root / category
    if not cdir.is_dir():
        raise FileNotFoundError(f"category directory not found: {cdir}")
    if is_visa_root(root):
        return _build_visa_index(root, category)

    train_good = [Sample(p, 0, "good") for p in list_images(cdir / "train" / "good")]

    test: list[Sample] = []
    test_root = cdir / "test"
    if test_root.is_dir():
        for defect_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
            is_normal = defect_dir.name == "good"
            gt_dir = cdir / "ground_truth" / defect_dir.name
            for img in list_images(defect_dir):
                mask = None if is_normal else mask_path_for(gt_dir, img.stem)
                test.append(Sample(img, 0 if is_normal else 1, defect_dir.name, mask))

    return CategoryIndex(category=category, root=cdir, train_good=train_good, test=test)


def k_shot_indices(n_available: int, k: int | str | None, category: str, seed: int) -> list[int]:
    """Deterministic subset of ``range(n_available)`` of size ``min(k, n_available)``.

    ``k`` may be the string ``"all"`` (or ``None``), which returns everything.
    """
    if n_available <= 0:
        return []
    if k is None or (isinstance(k, str) and k.lower() == "all"):
        return list(range(n_available))
    k_int = int(k)
    if k_int <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if k_int >= n_available:
        return list(range(n_available))
    from fsad.utils import seed_from

    rng = np.random.default_rng(seed_from(category, k_int, seed))
    return sorted(int(i) for i in rng.choice(n_available, size=k_int, replace=False))


def file_md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def check_integrity(root: str | Path, categories: Iterable[str], use_md5: bool = True) -> dict:
    """Validate layout and look for the two mistakes that silently inflate metrics.

    Checks, per category:
      1. ``train/good`` is non-empty and ``test`` is non-empty.
      2. every defective test image has a ground-truth mask (else pixel metrics lie).
      3. no duplicate images inside ``train/good`` (duplicates shrink effective shot count).
      4. no image shared between ``train/good`` and ``test/good`` (train/test leak).
    """
    root = Path(root)
    report: dict = {"root": str(root), "categories": {}, "errors": [], "warnings": []}

    for category in categories:
        try:
            idx = build_index(root, category)
        except FileNotFoundError as exc:
            report["errors"].append(str(exc))
            continue

        entry = idx.summary()
        missing_masks = [s.name for s in idx.test if s.label == 1 and s.mask is None]
        entry["n_missing_masks"] = len(missing_masks)
        if missing_masks:
            report["errors"].append(
                f"[{category}] {len(missing_masks)} defective test images have no mask "
                f"(first: {missing_masks[0]}); pixel-level metrics would be invalid"
            )

        if not idx.train_good:
            report["errors"].append(f"[{category}] train/good is empty")
        if not idx.test:
            report["errors"].append(f"[{category}] test/ is empty")

        if use_md5 and idx.train_good:
            seen: dict[str, Path] = {}
            dupes: list[tuple[str, str]] = []
            for s in idx.train_good:
                digest = file_md5(s.path)
                if digest in seen:
                    dupes.append((seen[digest].name, s.name))
                else:
                    seen[digest] = s.path
            entry["n_train_duplicates"] = len(dupes)
            if dupes:
                report["warnings"].append(
                    f"[{category}] {len(dupes)} duplicate image(s) in train/good, "
                    f"e.g. {dupes[0][0]} == {dupes[0][1]} -> effective k is smaller than requested"
                )

            overlap = []
            for s in idx.test:
                if s.label == 0 and file_md5(s.path) in seen:
                    overlap.append(s.name)
            entry["n_train_test_overlap"] = len(overlap)
            if overlap:
                report["errors"].append(
                    f"[{category}] {len(overlap)} test/good image(s) also appear in train/good "
                    f"-> train/test leak, metrics are not trustworthy"
                )
        else:
            entry["n_train_duplicates"] = None
            entry["n_train_test_overlap"] = None

        report["categories"][category] = entry

    return report


def format_report(report: dict) -> str:
    """Render :func:`check_integrity` output as markdown."""
    lines = ["# Dataset integrity report", "", f"root: `{report['root']}`", ""]
    if not report["categories"]:
        lines.append("_no category could be indexed_")
    else:
        lines += [
            "| category | train/good | test | normal | defect | defect types | dup | leak | missing masks |",
            "|---|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
        for name, e in report["categories"].items():
            lines.append(
                f"| {name} | {e['n_train_good']} | {e['n_test']} | {e['n_test_normal']} | "
                f"{e['n_test_defect']} | {', '.join(e['defect_types']) or '-'} | "
                f"{'-' if e['n_train_duplicates'] is None else e['n_train_duplicates']} | "
                f"{'-' if e['n_train_test_overlap'] is None else e['n_train_test_overlap']} | "
                f"{e['n_missing_masks']} |"
            )

    lines.append("")
    if report["errors"]:
        lines.append("## Errors (must fix)")
        lines += [f"- {msg}" for msg in report["errors"]]
        lines.append("")
    if report["warnings"]:
        lines.append("## Warnings")
        lines += [f"- {msg}" for msg in report["warnings"]]
        lines.append("")
    if not report["errors"] and not report["warnings"]:
        lines.append("All checks passed.")
    return "\n".join(lines)


def extract_archive(archive: str | Path, dest: str | Path) -> Path:
    """Unzip an MVTec-style archive, flattening a single top-level directory."""
    archive, dest = Path(archive), Path(dest)
    if not archive.is_file():
        raise FileNotFoundError(archive)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        tops = {n.split("/")[0] for n in names if n and not n.startswith("__MACOSX")}
        has_nested_root = len(tops) == 1 and all(("/" in n or n.endswith("/")) for n in names if n)
        if has_nested_root:
            # strip the single wrapping directory
            for member in zf.infolist():
                parts = member.filename.split("/", 1)
                if len(parts) < 2 or not parts[1]:
                    continue
                target = dest / parts[1]
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, target.open("wb") as dst:
                    dst.write(src.read())
        else:
            zf.extractall(dest)
    return dest


DOWNLOAD_HINT = """\
MVTec AD cannot be fetched automatically: the licence (CC BY-NC-SA 4.0) requires
accepting terms on https://www.mvtec.com/company/research/datasets/mvtec-ad and
redistribution is not allowed, so this repository never ships the data.

Two supported options:

  1. Download `mvtec_anomaly_detection.tar.xz` from the page above, unzip it, and
     point the config at the folder:
         data.root: /abs/path/to/mvtec_anomaly_detection

  2. If you already have a zip:
         python -m fsad download --archive /path/to/mvtec.zip --root data/mvtec

Any dataset with the same folder layout works (VisA, MPDD, BTAD, your own).
"""
