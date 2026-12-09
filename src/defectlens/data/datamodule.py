"""anomalib data module that follows our saved split instead of anomalib's default.

anomalib's ``MVTecAD`` normally builds validation as a *copy of the test set*
(``val_split_mode="same_as_test"``). That would let the decision threshold be tuned on
the very images we report on. ``SplitMVTecAD`` keeps everything else from anomalib
(download layout, masks, batching, transforms) but replaces only that step, so
validation and test contain exactly the images listed in ``data/splits/splits.csv``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
from anomalib.data import MVTecAD


def _key(image_path: str) -> str:
    """``.../<category>/test/<label>/<file>`` → ``test/<label>/<file>`` (same format as the CSV)."""
    return "/".join(Path(image_path).parts[-3:])


class SplitMVTecAD(MVTecAD):
    """MVTecAD whose val/test subsets come from our split file.

    Args:
        splits: The split table (``load_splits(...)``) or a path to the CSV.
        eval_set: ``"test"`` (default) for the held-out test half, or ``"full_test"`` for
            the whole MVTec test folder. ``full_test`` is only for comparing AUROC with
            published papers (which use the full folder); never use it to pick thresholds.
        **kwargs: Passed to anomalib's ``MVTecAD`` (root, category, batch sizes, ...).
    """

    def __init__(self, splits: pd.DataFrame | str | Path, eval_set: str = "test", **kwargs) -> None:
        if eval_set not in {"test", "full_test"}:
            raise ValueError("eval_set must be 'test' or 'full_test'")
        kwargs.setdefault("val_split_mode", "from_test")  # placeholder; overridden below
        super().__init__(**kwargs)
        table = pd.read_csv(splits, keep_default_na=False) if isinstance(splits, (str, Path)) else splits
        table = table[table.category == self.category]
        self._val_keys = set(table[table.split == "val"].rel_path)
        self._test_keys = set(table[table.split == "test"].rel_path)
        self.eval_set = eval_set

    def _create_val_split(self) -> None:
        full_test = self.test_data  # after _create_test_split: all MVTec test images (good + defective)
        keys = full_test.samples.image_path.map(_key)

        val = copy.deepcopy(full_test)
        val.samples = full_test.samples[keys.isin(self._val_keys)].reset_index(drop=True)
        self.val_data = val

        if self.eval_set == "test":
            test = copy.deepcopy(full_test)
            test.samples = full_test.samples[keys.isin(self._test_keys)].reset_index(drop=True)
            self.test_data = test

        n_val, n_test = len(self.val_data.samples), len(self.test_data.samples)
        if n_val != len(self._val_keys) or (self.eval_set == "test" and n_test != len(self._test_keys)):
            raise RuntimeError(
                f"Split mismatch for {self.category}: matched {n_val}/{len(self._val_keys)} val and "
                f"{n_test}/{len(self._test_keys)} test images. Is the split file from the same dataset?"
            )
