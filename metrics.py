"""Evaluation metrics for prediction intervals."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def coverage(y, lo, hi) -> float:
    """Fraction of true values that fall inside the interval."""
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lo, hi) -> float:
    return float(np.mean(hi - lo))


def interval_score(y, lo, hi, alpha) -> float:
    """Winkler / interval score (Gneiting & Raftery, 2007). Lower is better.

    Rewards narrow intervals and penalises misses in proportion to how far the
    true value lies outside, so it balances sharpness against coverage.
    """
    width = hi - lo
    below = (2 / alpha) * np.maximum(lo - y, 0)
    above = (2 / alpha) * np.maximum(y - hi, 0)
    return float(np.mean(width + below + above))


def width_error_correlation(y, lo, hi) -> float:
    """Spearman rank correlation between interval width and absolute error of
    the interval midpoint. Positive values mean the method's uncertainty is
    *informative*: wider intervals where errors are actually larger."""
    width = hi - lo
    if np.allclose(width, width[0]):
        return 0.0  # constant width carries no per-sample information
    err = np.abs(y - (lo + hi) / 2)
    return float(spearmanr(width, err).statistic)
