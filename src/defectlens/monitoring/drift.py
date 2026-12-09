"""Monitoring: detect when incoming images stop looking like the training images.

An anomaly detector assumes production photos are taken like the training photos (same
camera, lighting, framing). If the lighting changes, *every* image starts to look
"anomalous", and the false-alarm rate jumps for reasons unrelated to real defects. So the
demo logs simple, cheap statistics of every uploaded image and compares recent uploads
with the training images using the two-sample Kolmogorov–Smirnov test:

- **brightness**: mean pixel intensity (lighting changes);
- **contrast**: standard deviation of intensity (exposure/focus changes);
- **sharpness**: variance of a Laplacian filter response (blur, focus problems);
- **flag rate**: share of recent images flagged as defective, compared with the rate
  expected from validation; a sudden jump is the most direct symptom of drift.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage, stats

FEATURES = ("brightness", "contrast", "sharpness")


def image_stats(img: Image.Image, size: int = 256) -> dict[str, float]:
    g = np.asarray(img.convert("L").resize((size, size)), dtype=np.float32) / 255.0
    return {
        "brightness": float(g.mean()),
        "contrast": float(g.std()),
        "sharpness": float(ndimage.laplace(g).var()),
    }


def reference_stats(images: list[Image.Image]) -> dict[str, list[float]]:
    """Per-feature values over a reference set (the training images of one category)."""
    rows = [image_stats(im) for im in images]
    return {f: [r[f] for r in rows] for f in FEATURES}


def drift_report(recent: list[dict[str, float]], reference: dict[str, list[float]], alpha: float = 0.01) -> dict:
    """KS test per feature: is the recent distribution different from the reference?

    ``alpha`` is strict (1%) because the check runs repeatedly; with fewer than 10 recent
    images the test has too little power, so it is reported as "not enough data".
    """
    if len(recent) < 10:
        return {"status": "not enough data", "n_recent": len(recent), "features": {}}
    out, drifted = {}, False
    for f in FEATURES:
        res = stats.ks_2samp([r[f] for r in recent], reference[f])
        out[f] = {"ks_stat": float(res.statistic), "p_value": float(res.pvalue), "drift": bool(res.pvalue < alpha)}
        drifted |= out[f]["drift"]
    return {"status": "drift detected" if drifted else "no drift", "n_recent": len(recent), "features": out}


def flag_rate_alert(recent_flags: list[bool], expected_rate: float, tolerance: float = 0.25) -> dict:
    """Alert if the recent share of flagged images is far from what validation predicts."""
    if not recent_flags:
        return {"status": "no data"}
    rate = float(np.mean(recent_flags))
    alert = abs(rate - expected_rate) > tolerance
    return {"status": "alert" if alert else "ok", "recent_rate": rate, "expected_rate": expected_rate}
