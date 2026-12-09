"""Tests for the split logic: no leakage, every defect type on both sides, repeatable."""

import tarfile
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from defectlens.data.mvtec import _target_path, prepare_mvtec_subset
from defectlens.data.splits import (
    check_splits,
    list_mvtec_images,
    load_splits,
    make_splits,
    save_splits,
    split_summary,
)


def _png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4)).save(path)


@pytest.fixture()
def fake_mvtec(tmp_path: Path) -> Path:
    """A tiny MVTec-shaped folder: 2 categories, good train images, test groups of different sizes."""
    layout = {
        "bottle": {"train/good": 10, "test/good": 5, "test/crack": 4, "test/hole": 1},
        "carpet": {"train/good": 8, "test/good": 6, "test/color": 7},
    }
    for cat, groups in layout.items():
        for group, n in groups.items():
            source, label = group.split("/")
            for i in range(n):
                _png(tmp_path / cat / source / label / f"{i:03d}.png")
                if source == "test" and label != "good":
                    _png(tmp_path / cat / "ground_truth" / label / f"{i:03d}_mask.png")
    return tmp_path


def test_listing_finds_images_and_masks(fake_mvtec):
    df = list_mvtec_images(fake_mvtec, ["bottle", "carpet"])
    assert len(df) == 10 + 5 + 4 + 1 + 8 + 6 + 7
    defects = df[(df.source == "test") & (df.label != "good")]
    assert (defects.mask_rel_path != "").all()
    assert (df[df.label == "good"].mask_rel_path == "").all()


def test_split_rules_hold(fake_mvtec):
    df = make_splits(list_mvtec_images(fake_mvtec, ["bottle", "carpet"]), val_fraction=0.5, seed=42)
    check_splits(df)  # raises on any violation
    assert set(df[df.source == "train"].split) == {"train"}
    # Groups with >= 2 images appear in both val and test.
    for (_, label), g in df[df.source == "test"].groupby(["category", "label"]):
        if len(g) >= 2:
            assert set(g.split) == {"val", "test"}, label


def test_no_image_in_two_splits(fake_mvtec):
    df = make_splits(list_mvtec_images(fake_mvtec, ["bottle", "carpet"]))
    assert not df.duplicated(["category", "rel_path"]).any()
    val = set(zip(df[df.split == "val"].category, df[df.split == "val"].rel_path, strict=True))
    test = set(zip(df[df.split == "test"].category, df[df.split == "test"].rel_path, strict=True))
    assert val.isdisjoint(test)


def test_split_is_repeatable_and_seed_dependent(fake_mvtec):
    images = list_mvtec_images(fake_mvtec, ["bottle", "carpet"])
    a = make_splits(images, seed=42)
    b = make_splits(images.sample(frac=1, random_state=0), seed=42)  # input order must not matter
    c = make_splits(images, seed=7)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    assert not a.split.equals(c.split)


def test_check_splits_catches_leakage(fake_mvtec):
    df = make_splits(list_mvtec_images(fake_mvtec, ["bottle", "carpet"]))
    leaked = pd.concat([df, df[df.split == "val"].head(1).assign(split="test")])
    with pytest.raises(ValueError):
        check_splits(leaked)
    bad_train = df.copy()
    bad_train.loc[bad_train[bad_train.label == "crack"].index[0], "split"] = "train"
    with pytest.raises(ValueError):
        check_splits(bad_train)


def test_save_load_roundtrip(fake_mvtec, tmp_path):
    df = make_splits(list_mvtec_images(fake_mvtec, ["bottle", "carpet"]))
    path = save_splits(df, tmp_path / "splits.csv")
    pd.testing.assert_frame_equal(load_splits(path), df.reset_index(drop=True))
    summary = split_summary(df)
    assert summary.loc[("bottle", "crack"), "val"] + summary.loc[("bottle", "crack"), "test"] == 4


@pytest.mark.parametrize(
    ("member", "expected"),
    [
        ("bottle/train/good/000.png", "bottle/train/good/000.png"),
        ("mvtec_anomaly_detection/bottle/test/crack/001.png", "bottle/test/crack/001.png"),
        ("cable/train/good/000.png", None),
        ("license.txt", "license.txt"),
    ],
)
def test_archive_member_filter(member, expected):
    assert _target_path(member, {"bottle", "carpet"}) == expected


def test_export_roundtrip(tmp_path, capsys):
    from defectlens.utils.export import decode_block, export_files, extract_block

    src = tmp_path / "a.csv"
    src.write_text("x,y\n1,2\n")
    export_files([(src, "data/splits/a.csv")])
    data = decode_block(capsys.readouterr().out)
    out_root = tmp_path / "repo"
    assert extract_block(data, out_root) == ["data/splits/a.csv"]
    assert (out_root / "data/splits/a.csv").read_text() == "x,y\n1,2\n"


def test_prepare_from_per_category_archives(fake_mvtec, tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for cat in ("bottle", "carpet"):
        with tarfile.open(raw / f"{cat}.tar.xz", "w:xz") as tar:
            tar.add(fake_mvtec / cat, arcname=cat)
    out = tmp_path / "data"
    prints = prepare_mvtec_subset(["bottle", "carpet"], out, raw)
    assert set(prints) == {"bottle.tar.xz", "carpet.tar.xz"}
    assert len(list_mvtec_images(out, ["bottle", "carpet"])) == len(
        list_mvtec_images(fake_mvtec, ["bottle", "carpet"])
    )
    assert prepare_mvtec_subset(["bottle"], out, raw) == {}  # already extracted: nothing to do


def test_prepare_explains_missing_archive(tmp_path):
    with pytest.raises(FileNotFoundError, match="fill in the form"):
        prepare_mvtec_subset(["screw"], tmp_path / "data", tmp_path / "raw")
