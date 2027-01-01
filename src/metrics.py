"""Evaluation metrics (pure numpy, no sklearn needed)."""
from __future__ import annotations

import numpy as np


def dice(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    p, g = pred > 0, gt > 0
    if not p.any() and not g.any():
        return 1.0
    return float(2 * (p & g).sum() / (p.sum() + g.sum() + eps))


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auc(y, score) -> float:
    """ROC AUC via the Mann-Whitney U statistic."""
    y, score = np.asarray(y).astype(bool), np.asarray(score, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_points(y, score):
    y, score = np.asarray(y).astype(bool), np.asarray(score, float)
    thr = np.unique(score)[::-1]
    tpr = np.array([(score[y] >= t).mean() for t in thr])
    fpr = np.array([(score[~y] >= t).mean() for t in thr])
    return np.r_[0, fpr], np.r_[0, tpr], np.r_[np.inf, thr]


def youden_threshold(y, score) -> float:
    fpr, tpr, thr = roc_points(y, score)
    k = int(np.argmax(tpr - fpr))
    return float(thr[k])


def sens_spec(y, pred) -> tuple[float, float]:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fn = (pred & y).sum(), (~pred & y).sum()
    tn, fp = (~pred & ~y).sum(), (pred & ~y).sum()
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return float(sens), float(spec)


def bootstrap_auc_ci(y, score, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        a = auc(y[idx], score[idx])
        if not np.isnan(a):
            vals.append(a)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
