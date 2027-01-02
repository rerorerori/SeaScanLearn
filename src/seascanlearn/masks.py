"""Averages that ignore empty pixels."""
import numpy as np


def masked_mean(features, weight):
    """features (n, c, h, w), weight (n, h, w): mean per channel over weighted pixels. Raises if a sample is empty."""
    f, w = np.asarray(features, float), np.asarray(weight, float)
    if f.ndim != 4 or w.ndim != 3 or f.shape[0] != w.shape[0] or f.shape[2:] != w.shape[1:]:
        raise ValueError(f"shapes do not fit: {f.shape} and {w.shape}, expected (n, c, h, w) and (n, h, w)")
    if not (np.isfinite(w) & (w >= 0)).all():
        raise ValueError("weights must be finite and not negative")
    if not np.isfinite(np.where(w[:, None] > 0, f, 0.0)).all():
        raise ValueError("a pixel with weight holds NaN or infinity")
    s = w.sum((1, 2))
    if (s <= 0).any():
        raise ValueError(f"samples without any valid pixel: {np.flatnonzero(s <= 0).tolist()}")
    return (np.where(w[:, None] > 0, f, 0.0) * w[:, None]).sum((2, 3)) / s[:, None]
