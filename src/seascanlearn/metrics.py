"""Scores. Ties are handled explicitly; undefined scores are NaN, never 0 or 0.5."""
import numpy as np


def _classes(values, classes: int, n: int | None = None) -> np.ndarray:
    """Class indices as integers. Refuses -1 (left out), fractions and another number of samples."""
    v = np.asarray(values)
    if v.ndim != 1 or not len(v) or n not in (None, len(v)):
        raise ValueError(f"expected one class index for each of {n or 'at least 1'} samples, got shape {v.shape}")
    if not np.isin(v, np.arange(classes)).all():
        raise ValueError(f"class indices must be whole numbers from 0 to {classes - 1}; leave unlabelled samples out first")
    return v.astype(int)


def _binary(positive, score):
    y, s = np.asarray(positive), np.asarray(score, float)
    if y.ndim != 1 or y.shape != s.shape:
        raise ValueError(f"shapes do not fit: {y.shape} and {s.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1; leave unlabelled samples out first")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN, which cannot be ranked")
    return y.astype(bool), s


def confusion(truth, guess, classes: int) -> np.ndarray:
    truth = _classes(truth, classes)
    guess = _classes(guess, classes, len(truth))
    return np.bincount(truth * classes + guess, minlength=classes**2).reshape(classes, classes)


def macro_f1(cm) -> float:
    """Mean F1 over the classes that occur in truth or guess."""
    cm = np.asarray(cm, float)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or not (np.isfinite(cm) & (cm >= 0)).all():
        raise ValueError("the confusion matrix must be square, finite and not negative")
    size = cm.sum(0) + cm.sum(1)
    if not size.sum() > 0:
        raise ValueError("the confusion matrix is empty")
    return float((2 * np.diag(cm)[size > 0] / size[size > 0]).mean())


def auroc(positive, score) -> float:
    y, s = _binary(positive, score)
    if y.all() or not y.any():
        return float("nan")
    _, inv, n = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(n) - (n - 1) / 2)[inv]
    p = y.sum()
    return float((rank[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p)))


def average_precision(positive, score) -> float:
    y, s = _binary(positive, score)
    if not y.any():
        return float("nan")
    o = np.argsort(-s, kind="stable")
    y, s = y[o], s[o]
    last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]      # equal scores enter together
    tp = np.cumsum(y)[last]
    return float((np.diff(np.r_[0, tp]) * tp / (last + 1)).sum() / y.sum())


def nll(truth, prob, floor=1e-6) -> float:
    p = np.asarray(prob, float)
    if p.ndim != 2 or not (np.isfinite(p) & (p >= 0)).all() or not np.allclose(p.sum(1), 1, atol=1e-3):
        raise ValueError("prob must be (samples, classes) with probabilities that add up to 1")
    truth = _classes(truth, p.shape[1], len(p))
    p = np.clip(p, floor, 1)
    p /= p.sum(1, keepdims=True)
    return float(-np.log(p[np.arange(len(p)), truth]).mean())
