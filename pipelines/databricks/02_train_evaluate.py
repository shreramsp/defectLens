# Databricks notebook source
# MAGIC %md
# MAGIC # DefectLens cloud pipeline · task 2 — train and evaluate
# MAGIC
# MAGIC Trains **PatchCore** on one category on serverless **CPU** with exactly the same code as the Colab notebooks
# MAGIC (`defectlens.models.train.run_experiment`), then evaluates it:
# MAGIC - the decision threshold is chosen on the **validation** split (F1-max);
# MAGIC - the **test** split is scored once, for the final numbers.
# MAGIC
# MAGIC Everything is logged to the workspace's managed **MLflow** (experiment `/Shared/defectlens-cloud`):
# MAGIC parameters, validation and test metrics, timing, model size and latency. The model package is copied to the
# MAGIC volume for task 3.
# MAGIC
# MAGIC **Why PatchCore and why these settings on the cloud:** PatchCore has no training loop (it stores features of
# MAGIC good images), so it trains in minutes on CPU, while EfficientAD needs thousands of GPU steps. The 1% coreset
# MAGIC keeps the memory bank small and the greedy coreset search fast on CPU; in our Colab sweep it lost little
# MAGIC accuracy compared with 10%.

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
dbutils.widgets.text("backbone", "wide_resnet50_2")
dbutils.widgets.text("coreset_sampling_ratio", "0.01")
CATALOG, SCHEMA, CATEGORY = (dbutils.widgets.get(k) for k in ("catalog", "schema", "category"))
PARAMS = {"backbone": dbutils.widgets.get("backbone"),
          "coreset_sampling_ratio": float(dbutils.widgets.get("coreset_sampling_ratio"))}
VOL = f"/Volumes/{CATALOG}/{SCHEMA}/data"

# COMMAND ----------

import json
import os
import shutil
from pathlib import Path

import pandas as pd

os.environ["DEFECTLENS_EXPERIMENT_PREFIX"] = "/Shared/"   # Databricks experiments live at workspace paths
from defectlens.models.infer import write_package
from defectlens.models.train import run_experiment

splits = pd.read_csv(Path(VOL) / "splits" / f"{CATEGORY}.csv")
work = Path("/tmp/defectlens")                              # fast local disk for training scratch files
summary = run_experiment(
    "patchcore", CATEGORY, PARAMS, splits,
    data_root=Path(VOL) / "mvtec", out_root=work / "runs", tb_root=work / "tensorboard",
    stage="cloud", num_workers=0, trainer_kwargs={"accelerator": "cpu"},
)

# COMMAND ----------

# Keep the results: model package + summary + TensorBoard logs on the volume, summary also as an MLflow artifact.
pkg = write_package(summary, work / "runs" / summary["run_id"] / "model.ckpt", Path(VOL) / "packages")
(pkg / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
shutil.copytree(work / "tensorboard", Path(VOL) / "tensorboard", dirs_exist_ok=True)
import mlflow
mlflow.log_dict(summary, "summary.json", run_id=summary["mlflow_run_id"])

t, v = summary["test"], summary["val"]
print(f"val  image AUROC {v['image_auroc']:.3f} | pixel AUROC {v['pixel_auroc']:.3f} | AUPRO {v['aupro']:.3f}")
print(f"test image AUROC {t['image_auroc']:.3f} | pixel AUROC {t['pixel_auroc']:.3f} | AUPRO {t['aupro']:.3f} "
      f"| F1 {t['f1']:.3f} | fit {summary['fit_seconds'] / 60:.1f} min | {summary['latency_ms_cpu']:.0f} ms/image on CPU")
dbutils.jobs.taskValues.set("package_dir", str(pkg))
dbutils.jobs.taskValues.set("mlflow_run_id", summary["mlflow_run_id"])
dbutils.jobs.taskValues.set("test_image_auroc", float(t["image_auroc"]))
dbutils.jobs.taskValues.set("test_pixel_auroc", float(t["pixel_auroc"]))
