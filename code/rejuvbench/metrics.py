"""Expression-layer metrics adapted from Shift NBT 2026 / Mejia arXiv:2506.22641.

Formulas (no fabricated numbers; pure functions):
  MSE(y, yhat) = mean_i (y_i - yhat_i)^2
  WMSE(y, yhat, w) = sum_i w_i (y_i - yhat_i)^2   with sum w = 1
  R2w_delta(y, yhat, mu_all, w):
      Delta = y - mu_all; Delta_hat = yhat - mu_all
      R2 = 1 - sum w (Delta - Delta_hat)^2 / sum w (Delta - mean_w(Delta))^2
  DRF(m_pos, m_neg, m_perfect, eps=1e-8) = (m_pos - m_neg) / (m_perfect - m_neg + eps)

For error metrics (lower better), m_perfect = 0.
For R2-like (higher better), m_perfect = 1.
"""
from __future__ import annotations

import numpy as np


def mse(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return float(np.mean((y - yhat) ** 2))


def wmse(y: np.ndarray, yhat: np.ndarray, w: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    w = np.asarray(w, dtype=float)
    if w.ndim != 1 or w.shape[0] != y.shape[0]:
        raise ValueError("w must be 1-d and match gene axis")
    s = w.sum()
    if s <= 0:
        raise ValueError("weights must sum to positive")
    w = w / s
    return float(np.sum(w * (y - yhat) ** 2))


def weighted_r2_delta(
    y: np.ndarray, yhat: np.ndarray, mu_all: np.ndarray, w: np.ndarray
) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mu_all = np.asarray(mu_all, dtype=float)
    w = np.asarray(w, dtype=float)
    s = w.sum()
    if s <= 0:
        raise ValueError("weights must sum to positive")
    w = w / s
    delta = y - mu_all
    delta_hat = yhat - mu_all
    delta_bar = float(np.sum(w * delta))
    num = float(np.sum(w * (delta - delta_hat) ** 2))
    den = float(np.sum(w * (delta - delta_bar) ** 2))
    if den <= 0:
        return float("nan")
    return 1.0 - num / den


def drf(m_pos: float, m_neg: float, m_perfect: float, eps: float = 1e-8) -> float:
    """Dynamic range fraction (Shift NBT 2026 Eq. 1)."""
    return float((m_pos - m_neg) / (m_perfect - m_neg + eps))


def deg_weights_from_t(t_scores: np.ndarray) -> np.ndarray:
    """Mejia et al. weight recipe: |t| → min-max → square → normalize."""
    t = np.abs(np.asarray(t_scores, dtype=float))
    tmin, tmax = float(t.min()), float(t.max())
    if tmax <= tmin:
        w = np.ones_like(t) / t.size
        return w
    w = (t - tmin) / (tmax - tmin)
    w = w ** 2
    s = w.sum()
    if s <= 0:
        return np.ones_like(t) / t.size
    return w / s


def pearson_delta(y: np.ndarray, yhat: np.ndarray, basal: np.ndarray) -> float:
    """Pearson correlation of predicted vs observed deltas from basal (gene axis)."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    basal = np.asarray(basal, dtype=float)
    d = y - basal
    dhat = yhat - basal
    if d.size < 2:
        return float("nan")
    d = d - d.mean()
    dhat = dhat - dhat.mean()
    den = float(np.sqrt(np.sum(d * d) * np.sum(dhat * dhat)))
    if den <= 0:
        return float("nan")
    return float(np.sum(d * dhat) / den)
