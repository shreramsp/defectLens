"""Finish final training runs on an Apple-silicon Mac (MPS GPU) when Colab's free GPU is unavailable.

Uses exactly the same code and settings as notebook 02. The run ids match the ones Colab
would create (the params, including the Colab imagenette path, are kept unchanged, and only the
folder that EfficientAD actually reads is swapped for a local one), so the result folders can be
copied into Drive's ``runs/`` folder and notebooks 02/03 treat them like any other finished run.

MLflow: the script waits for ``<out>/mlflow.db.ready`` (made after copying Drive's
``mlflow/mlflow.db`` to ``<out>/mlflow.db``) before logging, so all runs share one history.

Usage:
    python scripts/train_local_mps.py --categories grid bottle --out datasets/mac_runs
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COLAB_IMAGENETTE = "/content/datasets/imagenette"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--wait-minutes", type=float, default=90)
    args = ap.parse_args()
    out = args.out.resolve()
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{out / 'mlflow.db'}"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    import matplotlib

    matplotlib.use("Agg")
    import mlflow

    from defectlens.data.splits import load_splits
    from defectlens.models import train

    original_build = train.build_model

    def build_model(model_name, params):  # same params (same run id); local copy of the penalty images
        local = dict(params)
        if local.get("imagenet_dir") == COLAB_IMAGENETTE:
            local["imagenet_dir"] = str(REPO / "datasets" / "imagenette")
        return original_build(model_name, local)

    train.build_model = build_model

    original_set_experiment = mlflow.set_experiment

    def set_experiment(name):  # log into Drive's MLflow history once it has been copied here
        marker, t0 = out / "mlflow.db.ready", time.time()
        while not marker.exists() and time.time() - t0 < args.wait_minutes * 60:
            time.sleep(10)
        print("MLflow store:", "Drive copy" if marker.exists() else "new local file")
        return original_set_experiment(name)

    mlflow.set_experiment = set_experiment

    splits = load_splits(REPO / "data" / "splits" / "splits.csv")
    params = {"model_size": "small", "imagenet_dir": COLAB_IMAGENETTE}
    for cat in args.categories:
        print(f"\n=== Final (Mac MPS): efficientad on {cat} ===", flush=True)
        s = train.run_experiment(
            "efficientad", cat, params, splits, REPO / "datasets" / "MVTecAD", out / "runs", out / "tensorboard",
            max_steps=args.steps, stage="final", num_workers=0, trainer_kwargs={"accelerator": "mps"},
        )
        s["device"] = "Apple M4 GPU (MPS), Colab GPU quota exhausted"
        (out / "runs" / s["run_id"] / "summary.json").write_text(json.dumps(s, indent=2, default=str))


if __name__ == "__main__":
    main()
