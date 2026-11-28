"""VisA support: the split CSV is the index, not a folder convention."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from fsad.config import load
from fsad.data import build_index, is_visa_root, visa_categories
from fsad.data import check_integrity
from fsad.evaluate import run_sweep

CATEGORY = "candle"
HEADER = "category,split,label,image_path,mask_path"


def _img(path, seed: int, size: int = 32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(path, format="JPEG")


def _mask(path, size: int = 32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[8:20, 8:20] = 255
    Image.fromarray(mask).save(path)


def _row(cat: str, split: str, label: str, rel_image: str, rel_mask: str = "") -> str:
    return f"{cat},{split},{label},{rel_image},{rel_mask}"


def make_fake_visa(root, n_train: int = 6, n_normal: int = 3, n_anomaly: int = 3):
    """A miniature dataset in VisA's *raw* layout, with its split CSV."""
    cat = root / CATEGORY
    rows = [HEADER]
    for i in range(n_train):
        rel = f"{CATEGORY}/Data/Images/Normal/t{i:03d}.JPG"
        _img(root / rel, i)
        rows.append(_row(CATEGORY, "train", "normal", rel))
    for i in range(n_normal):
        rel = f"{CATEGORY}/Data/Images/Normal/v{i:03d}.JPG"
        _img(root / rel, 100 + i)
        rows.append(_row(CATEGORY, "test", "normal", rel))
    for i in range(n_anomaly):
        rel_img = f"{CATEGORY}/Data/Images/Anomaly/a{i:03d}.JPG"
        rel_mask = f"{CATEGORY}/Data/Masks/Anomaly/a{i:03d}.png"
        _img(root / rel_img, 200 + i)
        _mask(root / rel_mask)
        rows.append(_row(CATEGORY, "test", "anomaly", rel_img, rel_mask))
    split_csv = root / "split_csv" / "1cls.csv"
    split_csv.parent.mkdir(parents=True, exist_ok=True)
    split_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert cat.is_dir()
    return root


@pytest.fixture
def visa_root(tmp_path):
    return make_fake_visa(tmp_path / "visa")


def test_visa_root_is_recognised_by_its_split_csv(visa_root, tmp_path):
    assert is_visa_root(visa_root) is True
    assert visa_categories(visa_root) == [CATEGORY]
    assert is_visa_root(tmp_path / "elsewhere") is False


def test_index_follows_the_published_split(visa_root):
    index = build_index(visa_root, CATEGORY)
    assert len(index.train_good) == 6
    assert sum(1 for s in index.test if s.label == 0) == 3
    assert sum(1 for s in index.test if s.label == 1) == 3
    # VisA has no defect taxonomy: every anomaly is just "anomaly"
    assert index.defect_types == ["anomaly"]
    defective = [s for s in index.test if s.label == 1]
    assert all(s.mask is not None and s.mask.is_file() for s in defective)
    # train images must not leak into the test list
    train_names = {s.path.name for s in index.train_good}
    assert train_names.isdisjoint({s.path.name for s in index.test})


def test_integrity_check_passes_on_a_well_formed_visa_tree(visa_root):
    report = check_integrity(visa_root, [CATEGORY])
    assert report["errors"] == []
    assert report["categories"][CATEGORY]["n_train_duplicates"] == 0
    assert report["categories"][CATEGORY]["n_train_test_overlap"] == 0
    assert report["categories"][CATEGORY]["n_missing_masks"] == 0


def test_integrity_check_flags_an_anomaly_without_a_mask(tmp_path):
    root = make_fake_visa(tmp_path / "visa")
    csv_path = root / "split_csv" / "1cls.csv"
    text = csv_path.read_text(encoding="utf-8")
    # drop the mask path of the first anomalous test row
    lines = [ln for ln in text.splitlines()]
    out = []
    dropped = False
    for ln in lines:
        if not dropped and ",test,anomaly," in ln:
            out.append(ln.rsplit(",", 1)[0] + ",")
            dropped = True
        else:
            out.append(ln)
    csv_path.write_text("\n".join(out) + "\n", encoding="utf-8")

    report = check_integrity(root, [CATEGORY])
    assert any("no mask" in msg for msg in report["errors"])


def test_a_root_without_the_split_csv_is_not_treated_as_visa(tmp_path):
    root = make_fake_visa(tmp_path / "visa")
    (root / "split_csv" / "1cls.csv").unlink()
    assert is_visa_root(root) is False
    # falls back to the MVTec reader, which finds no train/good and does not raise
    index = build_index(root, CATEGORY)
    assert index.train_good == [] and index.test == []


def test_index_accepts_the_shipped_csv_header(tmp_path):
    """The real archive ships `object,split,label,image,mask`, not `category,image_path`.

    This is a regression test: the first version read the columns by name using
    anomalib's field names, so the synthetic fixture (which used those names) passed
    while the real dataset indexed zero rows.
    """
    root = tmp_path / "visa"
    rel_train = f"{CATEGORY}/Data/Images/Normal/t000.JPG"
    rel_anom = f"{CATEGORY}/Data/Images/Anomaly/a000.JPG"
    rel_mask = f"{CATEGORY}/Data/Masks/Anomaly/a000.png"
    _img(root / rel_train, 1)
    _img(root / rel_anom, 2)
    _mask(root / rel_mask)
    split_csv = root / "split_csv" / "1cls.csv"
    split_csv.parent.mkdir(parents=True, exist_ok=True)
    split_csv.write_text(
        "object,split,label,image,mask\n"
        f"{CATEGORY},train,normal,{rel_train},\n"
        f"{CATEGORY},test,normal,{rel_train},\n"
        f"{CATEGORY},test,anomaly,{rel_anom},{rel_mask}\n",
        encoding="utf-8",
    )

    assert visa_categories(root) == [CATEGORY]
    index = build_index(root, CATEGORY)
    assert len(index.train_good) == 1
    assert sum(1 for s in index.test if s.label == 1) == 1
    defective = [s for s in index.test if s.label == 1][0]
    assert defective.mask is not None and defective.mask.is_file()


def test_headered_csv_with_an_unknown_column_is_rejected(tmp_path):
    root = tmp_path / "visa"
    split_csv = root / "split_csv" / "1cls.csv"
    split_csv.parent.mkdir(parents=True, exist_ok=True)
    split_csv.write_text("thing,split,label,pic,msk\n", encoding="utf-8")
    (root / CATEGORY).mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="no column for"):
        build_index(root, CATEGORY)


def test_eval_runs_end_to_end_on_the_visa_layout(visa_root, tmp_path):
    cfg = load(
        None,
        overrides={
            "data.root": str(visa_root),
            "data.categories": [CATEGORY],
            "data.image_size": 64,
            "model.backbone": "resnet18",
            "model.pretrained": False,
            "model.batch_size": 2,
            "eval.methods": ["meanfeat"],
            "eval.shots": ["all"],
            "eval.seeds": [0],
            "eval.device": "cpu",
            "eval.pixel_smooth_sigma": 0.0,
        },
    )
    rows = run_sweep(cfg, out_csv=tmp_path / "runs.csv", verbose=False)
    assert len(rows) == 1
    row = rows[0]
    assert row["category"] == CATEGORY
    assert row["n_train_used"] == 6
    assert row["n_test"] == 6 and row["n_test_defect"] == 3
    assert 0.0 <= row["image_auroc"] <= 1.0
    assert (tmp_path / "runs.csv").is_file()
