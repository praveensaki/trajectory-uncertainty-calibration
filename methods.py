"""Uncertainty estimation methods for one-dimensional regression targets.

Every method returns a *prediction interval* ``[lo, hi]`` for a requested
miscoverage level ``alpha`` (e.g. ``alpha = 0.1`` -> nominal 90 % interval).

Implemented methods
-------------------
1. ``EnsembleGaussian``   - bootstrap ensemble of neural networks; interval
                            = mean +/- z * ensemble std. Captures *epistemic*
                            (model) uncertainty only.
2. ``QuantileRegression`` - gradient-boosted quantile regressors for the lower
                            and upper quantile. Captures *aleatoric* (data)
                            uncertainty, but has no coverage guarantee.
3. ``SplitConformal``     - split conformal prediction on the absolute residual
                            of the ensemble mean. Finite-sample marginal coverage
                            guarantee under exchangeability; constant width.
4. ``ConformalizedQR``    - conformalized quantile regression (Romano et al.,
                            2019): adaptive width from method 2 + coverage
                            guarantee from conformal calibration.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1 - alpha) quantile of conformity scores."""
    # The k-th smallest score with k = ceil((n + 1)(1 - alpha)) guarantees
    # P(y in interval) >= 1 - alpha for exchangeable data.
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return float(np.sort(scores)[k - 1])


class EnsembleGaussian:
    name = "Ensemble (epistemic)"

    def __init__(self, n_members: int = 5, hidden=(64, 64), seed: int = 0):
        self.n_members = n_members
        self.hidden = hidden
        self.seed = seed
        self.members = []

    def fit(self, X, y, X_cal=None, y_cal=None, alphas=None):
        rng = np.random.default_rng(self.seed)
        self.members = []
        for m in range(self.n_members):
            idx = rng.integers(0, len(X), len(X))  # bootstrap resample
            model = make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=self.hidden, alpha=1e-3, learning_rate_init=1e-3,
                             max_iter=200, early_stopping=True, n_iter_no_change=10,
                             random_state=self.seed * 100 + m),
            )
            model.fit(X[idx], y[idx])
            self.members.append(model)
        return self

    def predict_members(self, X):
        return np.stack([m.predict(X) for m in self.members])

    def predict(self, X):
        p = self.predict_members(X)
        return p.mean(0), p.std(0, ddof=1)

    def predict_interval(self, X, alpha):
        mu, sd = self.predict(X)
        z = norm.ppf(1 - alpha / 2)
        return mu - z * sd, mu + z * sd


class QuantileRegression:
    name = "Quantile regression"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.models: dict[float, HistGradientBoostingRegressor] = {}

    def _fit_q(self, X, y, q):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300,
                                          learning_rate=0.05, max_leaf_nodes=31,
                                          random_state=self.seed)
        m.fit(X, y)
        self.models[round(q, 4)] = m

    def fit(self, X, y, X_cal=None, y_cal=None, alphas=(0.1,)):
        for a in alphas:
            for q in (a / 2, 1 - a / 2):
                if round(q, 4) not in self.models:
                    self._fit_q(X, y, q)
        return self

    def predict_interval(self, X, alpha):
        lo = self.models[round(alpha / 2, 4)].predict(X)
        hi = self.models[round(1 - alpha / 2, 4)].predict(X)
        return np.minimum(lo, hi), np.maximum(lo, hi)


class SplitConformal:
    name = "Split conformal"

    def __init__(self, base: EnsembleGaussian):
        self.base = base  # already-fitted point predictor (ensemble mean)
        self.scores = None

    def fit(self, X, y, X_cal, y_cal, alphas=None):
        mu, _ = self.base.predict(X_cal)
        self.scores = np.abs(y_cal - mu)
        return self

    def predict_interval(self, X, alpha):
        mu, _ = self.base.predict(X)
        q = conformal_quantile(self.scores, alpha)
        return mu - q, mu + q


class ConformalizedQR:
    name = "Conformalized QR"

    def __init__(self, base: QuantileRegression):
        self.base = base  # already-fitted quantile regressors
        self.X_cal = None
        self.y_cal = None

    def fit(self, X, y, X_cal, y_cal, alphas=None):
        self.X_cal, self.y_cal = X_cal, y_cal
        return self

    def predict_interval(self, X, alpha):
        lo_c, hi_c = self.base.predict_interval(self.X_cal, alpha)
        scores = np.maximum(lo_c - self.y_cal, self.y_cal - hi_c)
        q = conformal_quantile(scores, alpha)
        lo, hi = self.base.predict_interval(X, alpha)
        return lo - q, hi + q
