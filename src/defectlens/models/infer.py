"""CPU/GPU inference for one image with a trained detector (used by the demo app and pipeline).

A *model package* is a folder ``<root>/<model>/<category>/`` containing ``model.ckpt`` and
``meta.json`` (settings, validation threshold, run id, headline metrics). Notebook 03 writes
these folders and publishes them to the Hugging Face Hub; the app downloads them.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from defectlens.models.train import load_trained_model


class Detector:
    def __init__(self, package_dir: Path | str, device: str = "cpu") -> None:
        package_dir = Path(package_dir)
        self.meta = json.loads((package_dir / "meta.json").read_text())
        self.model_name, self.category = self.meta["model"], self.meta["category"]
        self.threshold = float(self.meta["threshold"])
        self.device = device
        self.model = load_trained_model(self.model_name, self.meta["params"], package_dir / "model.ckpt").to(device)
        # Resize exactly as during evaluation. anomalib's datamodule resizes each image with the pre-processor's
        # Resize (antialiased) before batching; calling the model on a full-size image would instead use the
        # export-friendly resize inside forward() (no antialiasing) and shift scores by a few hundredths.
        from anomalib.data.transforms.utils import extract_transforms_by_type
        from torchvision.transforms.v2 import Resize

        resizes = extract_transforms_by_type(self.model.pre_processor.transform, Resize)
        self.resize = resizes[0] if resizes else None

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        """Score one image. Returns the normalized score, decision, heatmap (256×256) and latency."""
        img = image.convert("RGB")
        t0 = time.perf_counter()
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        if self.resize is not None:
            x = self.resize(x)
        out = self.model(x)  # pre-processing + model + post-processing (normalization)
        latency_ms = (time.perf_counter() - t0) * 1000
        score = float(out.pred_score.reshape(-1)[0])
        amap = out.anomaly_map.detach().float().cpu().numpy().reshape(out.anomaly_map.shape[-2:])
        return {
            "model": self.model_name,
            "category": self.category,
            "score": score,
            "threshold": self.threshold,
            "is_anomalous": bool(score >= self.threshold),
            "anomaly_map": np.clip(amap, 0, 1),
            "latency_ms": latency_ms,
        }


@lru_cache(maxsize=8)
def get_detector(package_dir: str, device: str = "cpu") -> Detector:
    """Load each model once and keep it in memory (the app switches between them)."""
    return Detector(package_dir, device)


def write_package(summary: dict, ckpt: Path, out_root: Path) -> Path:
    """Create ``<out_root>/<model>/<category>/`` with the checkpoint and its metadata."""
    import shutil

    dest = Path(out_root) / summary["model"] / summary["category"]
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt, dest / "model.ckpt")
    meta = {k: summary[k] for k in ("run_id", "model", "category", "params", "max_steps", "threshold")}
    meta["params"] = {k: v for k, v in meta["params"].items() if k != "imagenet_dir"}
    meta["val"] = summary["val"]
    meta["test"] = summary.get("test")
    meta["latency_ms_cpu"] = summary.get("latency_ms_cpu")
    meta["size_mb"] = summary.get("size_mb")
    (dest / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return dest
