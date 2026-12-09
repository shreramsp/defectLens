# Databricks notebook source
# MAGIC %md
# MAGIC # DefectLens cloud pipeline · task 3 — quality gate and model registry
# MAGIC
# MAGIC 1. **Quality gate:** the new model is registered only if its test metrics clear fixed minimums (image AUROC
# MAGIC    and pixel AUROC). A broken run can never reach the registry.
# MAGIC 2. **Register** the model in **Unity Catalog** as an MLflow `pyfunc` (`defectlens.models.pyfunc.DetectorModel`),
# MAGIC    with the model package as its artifact, a signature and an input example.
# MAGIC 3. **Champion / challenger:** the new version becomes `@champion` only if it is at least as good as the
# MAGIC    current champion on test image AUROC; otherwise it is tagged `@challenger` for a human to review.
# MAGIC 4. **Smoke test:** loads `models:/…@champion` back from the registry and scores two images, proving the
# MAGIC    registered artifact actually works.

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
    # CPU-only PyTorch (small download); fall back to PyPI if the PyTorch index is blocked.
    if not pip("torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"):
        assert pip("torch", "torchvision"), "Could not install PyTorch"
    local = (REPO_ROOT / "pyproject.toml").exists() and pip(f"{REPO_ROOT}[train]")
    assert local or pip("defectlens[train] @ git+https://github.com/shreramsp/defectLens.git"), "Could not install defectlens"
    # TensorBoard's files are compiled with a newer protobuf than the serverless image ships (6.33.5),
    # which fails with "VersionError: Detected incompatible Protobuf Gencode/Runtime versions".
    assert pip("--upgrade", "protobuf>=6.33.6,<7"), "Could not upgrade protobuf"
    print("Installed defectlens from", "this Git folder" if local else "GitHub")

# COMMAND ----------

if not os.environ.get("DEFECTLENS_SIMULATE"):
    dbutils.library.restartPython()   # load the newly installed packages

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "defectlens")
dbutils.widgets.text("category", "bottle")
dbutils.widgets.text("min_image_auroc", "0.90")
dbutils.widgets.text("min_pixel_auroc", "0.90")
CATALOG, SCHEMA, CATEGORY = (dbutils.widgets.get(k) for k in ("catalog", "schema", "category"))
VOL = f"/Volumes/{CATALOG}/{SCHEMA}/data"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.patchcore_{CATEGORY}"

# COMMAND ----------

import json
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from defectlens.models.pyfunc import DetectorModel, encode_image

pkg = Path(VOL) / "packages" / "patchcore" / CATEGORY
summary = json.loads((pkg / "summary.json").read_text())
test = summary["test"]
gate = {"image_auroc": float(dbutils.widgets.get("min_image_auroc")),
        "pixel_auroc": float(dbutils.widgets.get("min_pixel_auroc"))}
failed = {k: (test[k], m) for k, m in gate.items() if test[k] < m}
if failed:
    raise RuntimeError(f"Quality gate failed (value, minimum): {failed}. Model not registered.")
print("Quality gate passed:", {k: round(test[k], 4) for k in gate})

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
splits = pd.read_csv(Path(VOL) / "splits" / f"{CATEGORY}.csv")
example_paths = splits[splits.split == "test"].groupby("label").head(1).rel_path
example = pd.DataFrame({"image_b64": [encode_image(Path(VOL) / "mvtec" / CATEGORY / p) for p in example_paths]})

with mlflow.start_run(run_id=summary["mlflow_run_id"]):
    info = mlflow.pyfunc.log_model(
        name="detector",
        python_model=DetectorModel(),
        artifacts={"package": str(pkg)},
        input_example=example.head(1),
        pip_requirements=["torch", "torchvision", "anomalib==2.9.0",
                          "defectlens @ git+https://github.com/shreramsp/defectLens.git"],
        registered_model_name=MODEL_NAME,
    )
version = info.registered_model_version
print(f"Registered {MODEL_NAME} version {version}")

# COMMAND ----------

client = MlflowClient()
client.update_model_version(MODEL_NAME, version, description=(
    f"PatchCore ({summary['params']}) trained by the DefectLens Databricks job on MVTec AD '{CATEGORY}'. "
    f"Test image AUROC {test['image_auroc']:.3f}, pixel AUROC {test['pixel_auroc']:.3f}, AUPRO {test['aupro']:.3f}. "
    "Threshold chosen on validation. Data: MVTec AD, CC BY-NC-SA 4.0 (non-commercial)."))
for k in ("image_auroc", "pixel_auroc", "aupro", "f1"):
    client.set_model_version_tag(MODEL_NAME, version, f"test_{k}", f"{test[k]:.4f}")

try:
    champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champ_auroc = float(client.get_model_version(MODEL_NAME, champ.version).tags.get("test_image_auroc", 0))
except Exception:  # noqa: BLE001  (no champion yet)
    champ, champ_auroc = None, -1.0
alias = "champion" if test["image_auroc"] >= champ_auroc else "challenger"
client.set_registered_model_alias(MODEL_NAME, alias, version)
print(f"Version {version} → @{alias} (current champion AUROC: {champ_auroc if champ else 'none'})")

# COMMAND ----------

# Smoke test: load the champion back from the registry and score one good and one defective image.
model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
pred = model.predict(example)
pred.insert(0, "image", list(example_paths))
display(pred)
