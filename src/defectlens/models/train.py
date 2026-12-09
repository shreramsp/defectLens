"""Train one detector on one category, then save everything later steps need.

One call to ``run_experiment`` = one tracked experiment:
1. build the model (PatchCore or EfficientAD) and our split-aware data module;
2. train with anomalib's ``Engine`` (TensorBoard logs the training curves);
3. re-run validation on the final weights, so EfficientAD's map calibration and the
   score normalization come from the *final* model and from validation images only;
4. predict on validation and test, save scores + heatmaps + masks to a ``.npz`` file;
5. pick the F1-best threshold on **validation** and apply it unchanged to **test**;
6. measure model size and per-image latency (GPU and CPU);
7. save the checkpoint and a ``summary.json``, and log everything to MLflow.

Results are written to a per-run folder (on Google Drive in the notebooks). If that
folder already has a ``summary.json``, the run is skipped, so a notebook interrupted by a
Colab disconnect can simply be re-run and continues where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from defectlens import config
from defectlens.data.datamodule import SplitMVTecAD
from defectlens.eval.metrics import best_f1_threshold, summarize

MODEL_NAMES = ("patchcore", "efficientad")


def run_id(model_name: str, category: str, params: dict[str, Any], max_steps: int | None) -> str:
    """Stable, readable id: same settings → same id (used for resuming and comparing)."""
    blob = json.dumps({"p": params, "s": max_steps}, sort_keys=True)
    return f"{model_name}-{category}-{hashlib.sha1(blob.encode()).hexdigest()[:8]}"


def build_model(model_name: str, params: dict[str, Any]):
    """Create the anomalib model. Visualizer off (we draw our own figures, faster runs)."""
    from anomalib.metrics import AUPRO, AUROC, Evaluator, F1Score

    # anomalib's own test metrics, kept as an independent cross-check of ours.
    evaluator = Evaluator(
        test_metrics=[
            AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
            F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
            AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
            AUPRO(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False),
        ]
    )
    if model_name == "patchcore":
        from anomalib.models import Patchcore

        return Patchcore(
            backbone=params.get("backbone", "wide_resnet50_2"),
            layers=tuple(params.get("layers", ("layer2", "layer3"))),
            coreset_sampling_ratio=params.get("coreset_sampling_ratio", 0.1),
            num_neighbors=params.get("num_neighbors", 9),
            evaluator=evaluator,
            visualizer=False,
        )
    if model_name == "efficientad":
        from anomalib.models import EfficientAd

        return EfficientAd(
            # "small" or "medium" (anomalib's names for the paper's EfficientAD-S / -M)
            model_size={"s": "small", "m": "medium"}.get(params.get("model_size", "small"), params.get("model_size")),
            lr=params.get("lr", 1e-4),
            weight_decay=params.get("weight_decay", 1e-5),
            imagenet_dir=params.get("imagenet_dir", "./datasets/imagenette"),
            evaluator=evaluator,
            visualizer=False,
        )
    raise ValueError(f"Unknown model {model_name!r}; choose from {MODEL_NAMES}")


def build_datamodule(
    model_name: str, category: str, splits: pd.DataFrame, data_root: Path, num_workers: int = 2
) -> SplitMVTecAD:
    # EfficientAD trains one image at a time (as in its paper; anomalib enforces this).
    train_bs = 1 if model_name == "efficientad" else 32
    return SplitMVTecAD(
        splits=splits,
        root=data_root,
        category=category,
        train_batch_size=train_bs,
        eval_batch_size=16,
        num_workers=num_workers,
        seed=config.SEED,
    )


def predict_arrays(engine, model, dataloader) -> dict[str, np.ndarray]:
    """Run inference and collect image scores, heatmaps and masks as NumPy arrays."""
    batches = engine.predict(model=model, dataloaders=dataloader, return_predictions=True)
    paths, labels, defect_types, scores, maps, masks = [], [], [], [], [], []
    for b in batches:
        amap = b.anomaly_map.detach().float().cpu()
        if amap.ndim == 4:
            amap = amap[:, 0]
        h, w = amap.shape[-2:]
        gt = b.gt_mask
        gt = torch.zeros((len(amap), h, w)) if gt is None else gt.detach().float().cpu()
        if gt.ndim == 4:
            gt = gt[:, 0]
        if gt.shape[-2:] != (h, w):
            gt = F.interpolate(gt[:, None], size=(h, w), mode="nearest")[:, 0]
        paths += [str(p) for p in b.image_path]
        defect_types += [Path(p).parent.name for p in b.image_path]
        labels.append(b.gt_label.detach().cpu().numpy().astype(np.int8))
        scores.append(b.pred_score.detach().float().cpu().numpy().reshape(-1))
        maps.append(amap.numpy().astype(np.float16))
        masks.append(gt.numpy() > 0.5)
    return {
        "paths": np.array(paths),
        "defect_type": np.array(defect_types),
        "gt_label": np.concatenate(labels),
        "score": np.concatenate(scores).astype(np.float32),
        "maps": np.concatenate(maps),
        "masks": np.concatenate(masks),
    }


def model_size_mb(model) -> dict[str, float]:
    """Parameters + buffers (PatchCore's memory bank is a buffer) in MB, and parameter count."""
    inner = model.model
    n_bytes = sum(t.numel() * t.element_size() for t in [*inner.parameters(), *inner.buffers()])
    return {
        "size_mb": n_bytes / 1e6,
        "n_params_m": sum(p.numel() for p in inner.parameters()) / 1e6,
    }


@torch.no_grad()
def measure_latency(model, device: str, n: int = 20, warmup: int = 3, size: int = 256) -> float:
    """Median milliseconds per single image (pre-processing + model + post-processing)."""
    model = model.to(device).eval()
    x = torch.rand(1, 3, size, size, device=device)
    times = []
    for i in range(warmup + n):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def _plain_callbacks() -> list:
    """Plain-text progress bar and model summary.

    Lightning picks its "rich" progress bar whenever the ``rich`` library is installed. In
    Jupyter through the VS Code Colab extension, that bar's output loops back into itself
    and crashes with ``RecursionError``. A TQDM bar that updates every 50 steps is safe
    everywhere and keeps notebook outputs small.
    """
    from lightning.pytorch.callbacks import ModelSummary, TQDMProgressBar

    return [TQDMProgressBar(refresh_rate=50), ModelSummary(max_depth=1)]


def run_experiment(
    model_name: str,
    category: str,
    params: dict[str, Any],
    splits: pd.DataFrame,
    data_root: Path,
    out_root: Path,
    tb_root: Path,
    max_steps: int | None = None,
    stage: str = "final",
    cpu_latency_runs: int = 5,
    trainer_kwargs: dict[str, Any] | None = None,
    num_workers: int = 2,
    evaluate_test: bool = True,
) -> dict[str, Any]:
    """Train + evaluate one (model, category, settings) combination. See module docstring.

    ``evaluate_test=False`` (used for the tuning sweep) never touches the test split, so
    settings are chosen on validation only. If a finished sweep run is later requested
    with ``evaluate_test=True``, test predictions are added from its saved checkpoint
    instead of retraining.
    """
    import mlflow
    from anomalib.engine import Engine
    from anomalib.loggers import AnomalibTensorBoardLogger
    from lightning.pytorch import seed_everything

    rid = run_id(model_name, category, params, max_steps)
    run_dir = Path(out_root) / rid
    summary_file = run_dir / "summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text())
        if evaluate_test and "test" not in summary:
            return _add_test_split(summary, run_dir, splits, data_root, num_workers)
        print(f"[skip] {rid} already finished; loading its summary.")
        return summary
    run_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(config.SEED, workers=True)
    model = build_model(model_name, params)
    dm = build_datamodule(model_name, category, splits, data_root, num_workers=num_workers)
    tb_logger = AnomalibTensorBoardLogger(save_dir=str(tb_root), name=f"{model_name}/{category}", version=rid)

    kwargs = {"accelerator": "auto", "devices": 1, "enable_progress_bar": True}
    if max_steps is not None:
        kwargs["max_steps"] = max_steps
        kwargs["max_epochs"] = -1  # stop on steps, not epochs
    kwargs.update(trainer_kwargs or {})
    engine = Engine(
        logger=tb_logger, default_root_dir=str(run_dir / "lightning"), callbacks=_plain_callbacks(), **kwargs
    )

    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=dm)
    fit_s = time.perf_counter() - t0
    engine.validate(model=model, datamodule=dm)  # recalibrate on final weights (validation only)

    t0 = time.perf_counter()
    val = predict_arrays(engine, model, dm.val_dataloader())
    predict_s = time.perf_counter() - t0
    np.savez_compressed(run_dir / "pred_val.npz", **val)
    threshold = best_f1_threshold(val["gt_label"], val["score"])  # chosen on validation only
    val_metrics = summarize(val, threshold)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    latency = {"latency_ms_cpu": measure_latency(model, "cpu", n=cpu_latency_runs, warmup=1)}
    if device == "cuda":
        latency["latency_ms_gpu"] = measure_latency(model, "cuda")
    size = model_size_mb(model)

    ckpt = run_dir / "model.ckpt"
    engine.trainer.save_checkpoint(str(ckpt))
    shutil.rmtree(run_dir / "lightning", ignore_errors=True)  # duplicate checkpoints from Lightning

    summary = {
        "run_id": rid,
        "model": model_name,
        "category": category,
        "stage": stage,
        "params": params,
        "max_steps": max_steps,
        "fit_seconds": fit_s,
        "predict_seconds": predict_s,
        "threshold": threshold,
        "val": val_metrics,
        **latency,
        **size,
        "checkpoint_mb": ckpt.stat().st_size / 1e6,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }

    # Databricks needs workspace paths for experiment names (e.g. "/Shared/"); elsewhere the prefix is empty.
    mlflow.set_experiment(os.environ.get("DEFECTLENS_EXPERIMENT_PREFIX", "") + f"defectlens-{stage}")
    with mlflow.start_run(run_name=rid):
        mlflow.set_tags({"model": model_name, "category": category, "stage": stage})
        mlflow.log_params({**{f"p_{k}": v for k, v in params.items()}, "max_steps": max_steps, "seed": config.SEED})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, float)})
        mlflow.log_metrics({"fit_seconds": fit_s, **latency, **size, "checkpoint_mb": summary["checkpoint_mb"]})
        summary["mlflow_run_id"] = mlflow.active_run().info.run_id
    summary_file.write_text(json.dumps(summary, indent=2, default=str))
    print(
        f"[done] {rid}: val image AUROC {val_metrics['image_auroc']:.3f} | val AUPRO {val_metrics['aupro']:.3f} "
        f"| fit {fit_s / 60:.1f} min"
    )
    if evaluate_test:
        return _add_test_split(summary, run_dir, splits, data_root, num_workers, engine=engine, model=model)
    return summary


def load_trained_model(model_name: str, params: dict[str, Any], ckpt: Path):
    """Rebuild a model with the same settings and load its trained weights from ``ckpt``.

    Buffers whose size is only known after training (PatchCore's memory bank) are resized
    to the saved shape first; otherwise the standard loader would reject the checkpoint.
    """
    model = build_model(model_name, params)
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)["state_dict"]
    own = model.state_dict()
    for key, value in state.items():
        if key in own and own[key].shape != value.shape:
            module_path, _, name = key.rpartition(".")
            model.get_submodule(module_path)._buffers[name] = torch.empty_like(value)
    model.load_state_dict(state, strict=True)
    return model.eval()


def _add_test_split(summary, run_dir, splits, data_root, num_workers, engine=None, model=None) -> dict[str, Any]:
    """Score the held-out test split once, with the threshold already fixed on validation."""
    from anomalib.engine import Engine

    model_name, category = summary["model"], summary["category"]
    if model is None:
        model = load_trained_model(model_name, summary["params"], Path(run_dir) / "model.ckpt")
    engine = engine or Engine(
        accelerator="auto", devices=1, logger=False, default_root_dir=str(run_dir / "tmp"), callbacks=_plain_callbacks()
    )
    dm = build_datamodule(model_name, category, splits, data_root, num_workers=num_workers)
    dm.setup()
    test = predict_arrays(engine, model, dm.test_dataloader())
    np.savez_compressed(Path(run_dir) / "pred_test.npz", **test)
    test_metrics = summarize(test, summary["threshold"])
    anomalib_test = {k: float(v) for k, v in engine.test(model=model, datamodule=dm, verbose=False)[0].items()}
    shutil.rmtree(Path(run_dir) / "tmp", ignore_errors=True)
    summary.update(test=test_metrics, anomalib_test=anomalib_test)

    if summary.get("mlflow_run_id"):
        # Log to the existing run by id (works even if it belongs to another experiment, e.g. a reused sweep run).
        from mlflow.entities import Metric
        from mlflow.tracking import MlflowClient

        now = int(time.time() * 1000)
        metrics = {f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, float)}
        metrics |= {f"anomalib_test_{k}": v for k, v in anomalib_test.items()}
        client = MlflowClient()
        client.log_batch(summary["mlflow_run_id"], metrics=[Metric(k, float(v), now, 0) for k, v in metrics.items()])
        client.set_tag(summary["mlflow_run_id"], "test_evaluated", "true")
    (Path(run_dir) / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(
        f"[test] {summary['run_id']}: test image AUROC {test_metrics['image_auroc']:.3f} "
        f"| test AUPRO {test_metrics['aupro']:.3f}"
    )
    return summary
