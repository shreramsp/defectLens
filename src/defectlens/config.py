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

# SHA-256 of the per-category MVTec archives, as recorded when notebook 01 ran on Colab.
# The Databricks job checks its copy against these before training (data versioning).
ARCHIVE_SHA256 = {
    "bottle.tar.xz": "726512129cb3b1f47d4f6cd7c7fc9170db7fc209132249c788fec06029cb5dc3",
    "carpet.tar.xz": "d9dd5064515a20bd75cf24d223c570579141abd72388beef892780b74dbaa85d",
    "grid.tar.xz": "d94a9a651cbfaee22c94d06cf8fa8204a590c872362de0489eb34f1645328de8",
    "screw.tar.xz": "0a27a365a21e472d19b9fb48cb8e4002b49fabe083bff7f4c16fa57d78154f10",
}
