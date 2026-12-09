"""Run the Databricks pipeline notebooks on this laptop, before running them in the cloud.

Stand-ins replace the Databricks runtime: ``dbutils`` (widgets, task values), ``spark.sql``
(no-op) and a local sqlite MLflow registry instead of Unity Catalog. Volumes map to a
local folder. Needs the MVTec ``<category>.tar.xz`` archive.

Usage:
    python scripts/simulate_databricks.py --archive-dir ~/Downloads --work /tmp/dbsim
"""

from __future__ import annotations

import argparse
import os
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASKS = ["01_prepare_data.py", "02_train_evaluate.py", "03_register.py"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive-dir", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    args = ap.parse_args()

    vol_root = args.work / "Volumes"
    raw = vol_root / "workspace/defectlens/data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    link = raw / f"{args.category}.tar.xz"
    if not link.exists():
        link.symlink_to((args.archive_dir / f"{args.category}.tar.xz").expanduser().resolve())
    os.environ["DEFECTLENS_SIMULATE"] = "1"  # skip pip installs and Python restarts
    os.chdir(REPO / "pipelines" / "databricks")  # same working directory as on Databricks
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{args.work / 'mlflow.db'}"

    import matplotlib

    matplotlib.use("Agg")
    import mlflow

    mlflow.set_registry_uri = lambda uri: None  # the local sqlite registry stands in for Unity Catalog

    widgets: dict[str, str] = {"category": args.category}
    dbutils = types.SimpleNamespace(
        widgets=types.SimpleNamespace(text=lambda k, d: widgets.setdefault(k, d), get=lambda k: widgets[k]),
        jobs=types.SimpleNamespace(taskValues=types.SimpleNamespace(set=lambda k, v: print(f"[task value] {k} = {v}"))),
        library=types.SimpleNamespace(restartPython=lambda: None),
    )
    spark = types.SimpleNamespace(sql=lambda q: print("[sql]", q))

    for name in args.tasks:
        src = (REPO / "pipelines/databricks" / name).read_text()
        src = "\n".join(line for line in src.splitlines() if not line.startswith("# MAGIC"))  # drop markdown
        src = src.replace('f"/Volumes/', f'f"{vol_root}/').replace('"/tmp/defectlens"', f'"{args.work / "tmp"}"')
        src = src.replace('f"{CATALOG}.{SCHEMA}.patchcore_{CATEGORY}"', 'f"{SCHEMA}-patchcore_{CATEGORY}"')
        exec(compile(src, name, "exec"), {"dbutils": dbutils, "spark": spark, "display": print, "__name__": "__main__"})
        print(f"=== {name} OK")


if __name__ == "__main__":
    main()
