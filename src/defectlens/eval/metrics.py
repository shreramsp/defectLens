"""Evaluation metrics computed from saved predictions (scores, anomaly maps, masks).

We compute the metrics ourselves from the saved prediction files instead of relying only
on anomalib's built-in numbers. That keeps the threshold choice fully under our control
(fitted on validation, applied unchanged to test) and lets us cross-check anomalib.

Metrics
- **Image AUROC**: how well the image score separates good from defective images, over
  all possible thresholds. 1.0 = perfect, 0.5 = coin flip.
- **Pixel AUROC**: the same idea per pixel, judging the heatmap against the masks.
- **AUPRO**: area under the per-region-overlap curve up to 30% false-positive rate.
  Every defect *region* counts equally, so small defects matter as much as big ones
  (pixel AUROC is dominated by large defects). Normalized to 0–1.
- **F1 / precision / recall** at a fixed threshold: what an operator would actually see.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray, max_pixels: int = 4_000_000, seed: int = 0) -> float:
    """Pixel-level AUROC over all images (randomly subsampled above ``max_pixels`` for speed)."""
    y = masks.reshape(-1).astype(bool)
    s = maps.reshape(-1).astype(np.float32)
    if y.size > max_pixels:
        idx = np.random.default_rng(seed).choice(y.size, max_pixels, replace=False)
        y, s = y[idx], s[idx]
    if y.all() or not y.any():
        return float("nan")
    return float(roc_auc_score(y, s))


def aupro(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3, n_thresholds: int = 200) -> float:
    """Area under the PRO curve up to ``fpr_limit``, normalized to [0, 1].

    PRO (per-region overlap) at a threshold = the average, over all ground-truth defect
    regions (connected components), of the fraction of that region's pixels above the
    threshold. FPR = fraction of good pixels above the threshold.
    """
    masks = masks.astype(bool)
    maps = maps.astype(np.float32)
    if not masks.any():
        return float("nan")
    # Label each connected defect region with a unique id across the whole set.
    regions = np.zeros(masks.shape, dtype=np.int32)
    next_id = 0
    for i in range(len(masks)):
        lab, n = ndimage.label(masks[i])
        regions[i][lab > 0] = lab[lab > 0] + next_id
        next_id += n
    region_sizes = np.bincount(regions.ravel(), minlength=next_id + 1)[1:]

    normal_scores = maps[~masks]
    # Thresholds spaced over the range where the FPR goes from 0 to fpr_limit.
    hi = normal_scores.max()
    lo = np.quantile(normal_scores, 1 - fpr_limit)
    thresholds = np.linspace(hi, lo, n_thresholds)
    defect_scores, defect_regions = maps[masks], regions[masks]

    fprs, pros = [], []
    for t in thresholds:
        fprs.append((normal_scores >= t).mean())
        hit = np.bincount(defect_regions[defect_scores >= t], minlength=next_id + 1)[1:]
        pros.append((hit / region_sizes).mean())
    fprs, pros = np.array(fprs), np.array(pros)
    # Close the curve exactly at fpr_limit and integrate with the trapezoid rule.
    keep = fprs <= fpr_limit
    last_pro = pros[keep][-1] if keep.any() else 0.0
    fprs = np.concatenate([[0.0], fprs[keep], [fpr_limit]])
    pros = np.concatenate([[0.0], pros[keep], [last_pro]])
    return float(np.trapezoid(pros, fprs) / fpr_limit)


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Score threshold that maximizes F1 (used on the validation split only)."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def classification_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    return {
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "accuracy": float((pred == labels).mean()),
    }


def bootstrap_ci(
    labels: np.ndarray, scores: np.ndarray, metric, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """95% confidence interval of ``metric(labels, scores)`` by resampling images with replacement."""
    rng = np.random.default_rng(seed)
    vals = []
    n = len(labels)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if labels[idx].min() == labels[idx].max():
            continue  # need both classes
        vals.append(metric(labels[idx], scores[idx]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def summarize(pred: dict, threshold: float | None = None) -> dict[str, float]:
    """All headline metrics for one prediction set (a dict loaded from a predictions .npz)."""
    labels, scores = pred["gt_label"].astype(int), pred["score"].astype(np.float32)
    out = {
        "n_images": int(len(labels)),
        "n_defective": int(labels.sum()),
        "image_auroc": image_auroc(labels, scores),
        "pixel_auroc": pixel_auroc(pred["masks"], pred["maps"]),
        "aupro": aupro(pred["masks"], pred["maps"]),
    }
    if threshold is not None:
        out.update({f"{k}": v for k, v in classification_at(labels, scores, threshold).items()})
        out["threshold"] = float(threshold)
    return out
