# Databricks notebook source
# MAGIC %md
# MAGIC # DefectLens cloud pipeline · task 1 — prepare and validate data
# MAGIC
# MAGIC **What this task does**
# MAGIC 1. Creates the Unity Catalog schema and volume the pipeline uses (no-op if they exist).
# MAGIC 2. Extracts one MVTec AD category from the archive uploaded to the volume (`raw/<category>.tar.xz`).
# MAGIC 3. Rebuilds the train / validation / test split with the **same code and seed** as on Colab and checks it is
# MAGIC    identical to the split file in GitHub (`data/splits/splits.csv`). This is our data-versioning check:
# MAGIC    if the data or the split code changed, the pipeline stops here instead of training on different data.
# MAGIC 4. Runs basic data validation (image counts, readable files, masks for every defective image).
# MAGIC
# MAGIC The next tasks read the outputs from the volume, so each task can run on fresh serverless compute.

# COMMAND ----------

# Install our package. Prefer the copy in this Git folder (no internet needed beyond PyPI);
# fall back to GitHub if the notebook isn't running from a Git folder of the repository.
import os
import subprocess
import sys
from pathlib import Path

def pip(*args):
    return subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args]).returncode == 0

REPO_ROOT = Path(os.getcwd()).parents[1]   # notebooks run with their own folder as the working directory
if not os.environ.get("DEFECTLENS_SIMULATE"):   # the local simulator already has everything installed
    local = (REPO_ROOT / "pyproject.toml").exists() and pip(f"{REPO_ROOT}")
    assert local or pip("defectlens @ git+https://github.com/shreramsp/defectLens.git"), "Could not install defectlens"
    print("Installed defectlens from", "this Git folder" if local else "GitHub")

# COMMAND ----------

if not os.environ.get("DEFECTLENS_SIMULATE"):
    dbutils.library.restartPython()   # load the newly installed packages

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "defectlens")
dbutils.widgets.text("category", "bottle")
CATALOG, SCHEMA, CATEGORY = (dbutils.widgets.get(k) for k in ("catalog", "schema", "category"))
VOL = f"/Volumes/{CATALOG}/{SCHEMA}/data"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.data")
print("Volume:", VOL)

# COMMAND ----------

import io
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image

from defectlens import config
from defectlens.data.mvtec import prepare_mvtec_subset, sha256_of
from defectlens.data.splits import check_splits, list_mvtec_images, make_splits, split_summary

raw, data_root = Path(VOL) / "raw", Path(VOL) / "mvtec"
if not (raw / f"{CATEGORY}.tar.xz").exists():
    raise FileNotFoundError(f"Upload {CATEGORY}.tar.xz to {raw}/ first (see pipelines/databricks/README.md).")
# Data versioning: the archive must be byte-identical to the one notebook 01 used on Colab.
actual, expected = sha256_of(raw / f"{CATEGORY}.tar.xz"), config.ARCHIVE_SHA256[f"{CATEGORY}.tar.xz"]
assert actual == expected, f"Archive checksum {actual} differs from the one recorded on Colab ({expected}). Stopping."
print("Archive SHA-256 matches the Colab run:", actual)
prepare_mvtec_subset([CATEGORY], data_root, raw)

# COMMAND ----------

# Rebuild the split exactly as notebook 01 did, then compare with the committed split file.
splits = make_splits(list_mvtec_images(data_root, [CATEGORY]), config.VAL_FRACTION, config.SEED)
check_splits(splits)
import os
local_csv = Path(os.getcwd()).parents[1] / "data" / "splits" / "splits.csv"   # this Git folder's committed copy
if local_csv.exists():
    committed = pd.read_csv(local_csv)
else:
    url = "https://raw.githubusercontent.com/shreramsp/defectLens/main/data/splits/splits.csv"
    committed = pd.read_csv(io.BytesIO(urllib.request.urlopen(url, timeout=60).read()))
committed = committed[committed.category == CATEGORY]
key = ["category", "source", "label", "rel_path", "split"]
same = splits[key].sort_values(key).reset_index(drop=True).equals(committed[key].sort_values(key).reset_index(drop=True))
assert same, "Split differs from the committed splits.csv: the data or the split code changed. Stopping."
print("Split matches the committed splits.csv exactly.")
display(split_summary(splits))

# COMMAND ----------

# Data validation: every file opens, has the expected size, and every defective test image has a mask.
problems = []
for r in splits.itertuples():
    try:
        with Image.open(data_root / CATEGORY / r.rel_path) as im:
            if min(im.size) < 256:
                problems.append(f"too small: {r.rel_path} {im.size}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"unreadable: {r.rel_path} ({e})")
    if r.label == 1 and not (isinstance(r.mask_rel_path, str) and (data_root / CATEGORY / r.mask_rel_path).exists()):
        problems.append(f"missing mask: {r.rel_path}")
assert not problems, "\n".join(problems[:20])

out = Path(VOL) / "splits"
out.mkdir(parents=True, exist_ok=True)
splits.to_csv(out / f"{CATEGORY}.csv", index=False)
counts = splits.groupby("split").size().to_dict()
print("Validated", len(splits), "images:", counts)
dbutils.jobs.taskValues.set("n_images", int(len(splits)))
dbutils.jobs.taskValues.set("archive_sha256", actual)
