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

# Official MVTec AD archive (all 15 categories, ~5 GB) and its SHA-256, as used by anomalib 2.9.0.
MVTEC_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz"
MVTEC_SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"

# Where the committed split file lives inside the repo.
SPLITS_CSV = "data/splits/splits.csv"

# Persistent storage on Google Drive (survives Colab disconnects).
DRIVE_ROOT = "/content/drive/MyDrive/defectlens"
