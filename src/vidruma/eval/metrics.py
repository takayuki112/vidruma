"""Segmentation metrics from an accumulated confusion matrix."""

from __future__ import annotations

import numpy as np


class ConfusionMatrix:
    """Accumulates a (n x n) confusion matrix; ``ignore_index`` pixels in the target are skipped."""

    def __init__(self, num_classes: int, ignore_index: int | None = 0):
        self.n = num_classes
        self.ignore = ignore_index
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, target: np.ndarray, pred: np.ndarray) -> None:
        t = target.ravel().astype(np.int64)
        p = pred.ravel().astype(np.int64)
        keep = (t >= 0) & (t < self.n)
        if self.ignore is not None:
            keep &= t != self.ignore
        self.mat += np.bincount(self.n * t[keep] + p[keep], minlength=self.n**2).reshape(self.n, self.n)

    def iou(self) -> np.ndarray:
        """Per-class IoU; NaN for classes absent from both target and prediction."""
        tp = np.diag(self.mat).astype(np.float64)
        denom = self.mat.sum(0) + self.mat.sum(1) - tp
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(denom > 0, tp / denom, np.nan)

    def miou(self, classes: list[int] | None = None) -> float:
        iou = self.iou()
        if classes is None:
            classes = [c for c in range(self.n) if c != self.ignore]
        return float(np.nanmean(iou[classes]))

    def pixel_accuracy(self) -> float:
        return float(np.diag(self.mat).sum() / max(1, self.mat.sum()))
