"""Scores. Ties are handled explicitly; undefined scores are NaN, never 0 or 0.5."""
import numpy as np


def confusion(truth, guess, classes: int) -> np.ndarray:
    truth, guess = np.asarray(truth, int), np.asarray(guess, int)
    if min(truth.min(), guess.min()) < 0 or max(truth.max(), guess.max()) >= classes:
        raise ValueError("a class index is outside the range")
    return np.bincount(truth * classes + guess, minlength=classes**2).reshape(classes, classes)


def macro_f1(cm) -> float:
    """Mean F1 over the classes that occur in truth or guess."""
    cm = np.asarray(cm, float)
    size = cm.sum(0) + cm.sum(1)
    return float((2 * np.diag(cm)[size > 0] / size[size > 0]).mean())


def auroc(positive, score) -> float:
    y, s = np.asarray(positive, bool), np.asarray(score, float)
    if y.all() or not y.any():
        return float("nan")
    _, inv, n = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(n) - (n - 1) / 2)[inv]
    p = y.sum()
    return float((rank[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p)))


def average_precision(positive, score) -> float:
    y, s = np.asarray(positive, bool), np.asarray(score, float)
    if not y.any():
        return float("nan")
    o = np.argsort(-s, kind="stable")
    y, s = y[o], s[o]
    last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]      # equal scores enter together
    tp = np.cumsum(y)[last]
    return float((np.diff(np.r_[0, tp]) * tp / (last + 1)).sum() / y.sum())


def nll(truth, prob, floor=1e-6) -> float:
    p = np.clip(np.asarray(prob, float), floor, 1)
    p /= p.sum(1, keepdims=True)
    return float(-np.log(p[np.arange(len(p)), np.asarray(truth, int)]).mean())
