"""Tests for the drift checks."""

import numpy as np
from PIL import Image

from defectlens.monitoring.drift import drift_report, flag_rate_alert, image_stats, reference_stats


def _img(level: float, noise: float, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.clip(level + rng.normal(0, noise, (64, 64)), 0, 1)
    return Image.fromarray(np.uint8(a * 255))


def test_image_stats_track_brightness():
    assert image_stats(_img(0.8, 0.05, 0))["brightness"] > image_stats(_img(0.2, 0.05, 0))["brightness"]


def test_no_drift_on_same_distribution_and_drift_on_darker_images():
    ref = reference_stats([_img(0.5 + 0.02 * np.sin(i), 0.1, i) for i in range(60)])
    same = [image_stats(_img(0.5 + 0.02 * np.cos(i), 0.1, 100 + i)) for i in range(30)]
    dark = [image_stats(_img(0.25, 0.1, 200 + i)) for i in range(30)]
    assert drift_report(same, ref)["features"]["brightness"]["drift"] is False
    report = drift_report(dark, ref)
    assert report["status"] == "drift detected" and report["features"]["brightness"]["drift"]


def test_small_samples_and_flag_rate():
    assert drift_report([{"brightness": 0.5, "contrast": 0.1, "sharpness": 0.01}], {})["status"] == "not enough data"
    assert flag_rate_alert([True] * 9 + [False], expected_rate=0.3)["status"] == "alert"
    assert flag_rate_alert([True, False, False, False], expected_rate=0.3)["status"] == "ok"
