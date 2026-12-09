"""Build, save and check the train / validation / test split.

Why a custom split?
- MVTec's own ``train`` folder holds only good images, so it is our training set as is.
- MVTec's ``test`` folder is the only place with defective images. We need some of
  them to *tune* (choose the decision threshold, compare hyperparameters) and the rest
  to *report* final numbers. Using the same images for both would make the results look
  better than they really are (data leakage).
- So each (category, defect type) group of the test folder is shuffled with a fixed
  seed and split in half: one half becomes **validation**, the other the held-out
  **test** split. Splitting per group (stratifying) keeps every defect type represented
  on both sides, which a plain random split cannot guarantee for small groups.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["category", "source", "label", "rel_path", "mask_rel_path", "split"]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def list_mvtec_images(root: Path, categories: Iterable[str]) -> pd.DataFrame:
    """List every image of the given categories.

    Returns one row per image with ``source`` (MVTec folder: train/test), ``label``
    ("good" or the defect type), ``rel_path`` (relative to the category folder, e.g.
    ``test/crack/000.png``) and ``mask_rel_path`` (ground-truth mask, defects only).
    """
    rows = []
    for category in categories:
        cat_dir = Path(root) / category
        for source in ("train", "test"):
            for label_dir in sorted(p for p in (cat_dir / source).iterdir() if p.is_dir()):
                for img in sorted(label_dir.iterdir()):
                    if img.suffix.lower() not in IMAGE_SUFFIXES:
                        continue
                    mask = ""
                    if source == "test" and label_dir.name != "good":
                        mask_path = cat_dir / "ground_truth" / label_dir.name / f"{img.stem}_mask.png"
                        mask = str(mask_path.relative_to(cat_dir)) if mask_path.exists() else ""
                    rows.append(
                        {
                            "category": category,
                            "source": source,
                            "label": label_dir.name,
                            "rel_path": f"{source}/{label_dir.name}/{img.name}",
                            "mask_rel_path": mask,
                        }
                    )
    if not rows:
        raise FileNotFoundError(f"No images found under {root} for {list(categories)}")
    return pd.DataFrame(rows)


def _group_rng(seed: int, key: str) -> np.random.Generator:
    """A random generator per group, so one group's shuffle never depends on another's."""
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def make_splits(images: pd.DataFrame, val_fraction: float = 0.5, seed: int = 42) -> pd.DataFrame:
    """Assign each image to ``train``, ``val`` or ``test``.

    MVTec train images → ``train``. Each (category, label) group of MVTec test images is
    shuffled with ``seed`` and split: ``floor(n * val_fraction)`` → ``val``, the rest → ``test``
    (so with an odd group size the held-out test side gets the extra image).
    Groups with 2+ images always keep at least one image on each side.
    """
    df = images.sort_values(["category", "source", "label", "rel_path"]).reset_index(drop=True)
    df["split"] = ""
    df.loc[df.source == "train", "split"] = "train"

    for (category, label), group in df[df.source == "test"].groupby(["category", "label"], sort=True):
        idx = group.index.to_numpy().copy()
        _group_rng(seed, f"{category}/{label}").shuffle(idx)
        n = len(idx)
        n_val = int(n * val_fraction)  # floor; Python's round() would round half to even
        if n >= 2:
            n_val = min(max(n_val, 1), n - 1)
        df.loc[idx[:n_val], "split"] = "val"
        df.loc[idx[n_val:], "split"] = "test"
    return df[COLUMNS]


def check_splits(df: pd.DataFrame) -> None:
    """Raise if the split breaks any of our rules (no leakage, nothing missing)."""
    if (df.split == "").any() or not set(df.split) <= {"train", "val", "test"}:
        raise ValueError("Every image must be in exactly one of train / val / test.")
    dup = df.duplicated(["category", "rel_path"])
    if dup.any():
        raise ValueError(f"Images listed twice: {df[dup].rel_path.tolist()[:5]}")
    if (df[df.split == "train"].label != "good").any():
        raise ValueError("Training split must contain only good images.")
    if (df[df.split == "train"].source != "train").any() or (df[df.split != "train"].source != "test").any():
        raise ValueError("Train must come from MVTec train; val/test from MVTec test.")
    for (category, label), group in df[df.source == "test"].groupby(["category", "label"]):
        if len(group) >= 2 and set(group.split) != {"val", "test"}:
            raise ValueError(f"{category}/{label} is not represented in both val and test.")


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Image counts per category, label and split (a table for the notebook and data card)."""
    return (
        df.pivot_table(index=["category", "label"], columns="split", values="rel_path", aggfunc="count")
        .reindex(columns=["train", "val", "test"])
        .fillna(0)
        .astype(int)
    )


def save_splits(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_splits(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    check_splits(df)
    return df
