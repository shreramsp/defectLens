"""Project-wide constants.

Kept in one place so notebooks, the app, the cloud pipeline and tests all agree on
the same categories, seed and file locations.
"""

from __future__ import annotations

# Two textures + two objects: a mix of easy (bottle) and known-hard (screw, grid) cases.
CATEGORIES: tuple[str, ...] = ("carpet", "grid", "bottle", "screw")

# One seed for every random choice (splits, sampling, training) so runs are repeatable.
SEED: int = 42

# Fraction of each MVTec test group (per category and defect type) that goes to validation.
# The rest becomes the held-out test split, scored once at the very end.
VAL_FRACTION: float = 0.5

# Official MVTec AD page. MVTec asks users to fill in a form there before downloading, so
# the per-category archives are downloaded once in a browser and uploaded to Google Drive.
MVTEC_PAGE = "https://www.mvtec.com/company/research/datasets/mvtec-ad"

# Where the committed split file lives inside the repo.
SPLITS_CSV = "data/splits/splits.csv"

# Persistent storage on Google Drive (survives Colab disconnects).
DRIVE_ROOT = "/content/drive/MyDrive/defectlens"
RAW_DIR = DRIVE_ROOT + "/raw"  # bottle.tar.xz, carpet.tar.xz, grid.tar.xz, screw.tar.xz go here
