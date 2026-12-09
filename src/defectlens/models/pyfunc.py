"""MLflow ``pyfunc`` wrapper so a trained detector can live in a model registry.

The registry (Databricks Unity Catalog in our cloud pipeline) stores the model package
folder (``model.ckpt`` + ``meta.json``) as an artifact. Anyone can then load the model
by name and alias (for example ``models:/workspace.defectlens.patchcore_bottle@champion``)
and score images without knowing anything about anomalib.

Input: a DataFrame with one column ``image_b64`` (base64-encoded PNG or JPEG bytes).
Output: a DataFrame with ``score``, ``threshold`` and ``is_anomalous`` per image.
"""

from __future__ import annotations

import base64
import io

import mlflow.pyfunc
import pandas as pd
from PIL import Image


def encode_image(path_or_image) -> str:
    """Base64 PNG for a file path or PIL image (helper for building the model input)."""
    img = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class DetectorModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        from defectlens.models.infer import Detector

        self.detector = Detector(context.artifacts["package"], device="cpu")

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        rows = []
        for b64 in model_input["image_b64"]:
            out = self.detector.predict(Image.open(io.BytesIO(base64.b64decode(b64))))
            rows.append({"score": out["score"], "threshold": out["threshold"], "is_anomalous": out["is_anomalous"]})
        return pd.DataFrame(rows)
