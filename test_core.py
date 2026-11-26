import numpy as np
import pytest

from tuc.dataset import FEATURE_NAMES, HORIZONS_S, make_dataset, split_by_episode
from tuc.methods import ConformalizedQR, QuantileRegression, SplitConformal, conformal_quantile
from tuc.metrics import coverage, interval_score, mean_width, width_error_correlation
from tuc.simulate import DOMAINS, simulate_episode


@pytest.mark.parametrize("domain", list(DOMAINS))
def test_simulator_is_physically_plausible(domain):
    ep = simulate_episode(DOMAINS[domain], np.random.default_rng(0))
    assert np.all(ep["v"] >= 0)                      # no negative speeds
    assert np.all(np.diff(ep["x"], axis=0) >= -1e-9)  # no reversing
    assert ep["gap"].min() > 0                         # no collisions


def test_sensor_noise_only_affects_observations():
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    clean = simulate_episode(DOMAINS["nominal"], rng_a)
    noisy = simulate_episode(DOMAINS["sensor_noise"], rng_b)
    np.testing.assert_allclose(clean["x"], noisy["x"])
    assert np.abs(noisy["obs_gap"] - noisy["gap"]).mean() > 0.5


def test_dataset_shapes_and_episode_split_has_no_leakage():
    X, Y, G = make_dataset("nominal", 5, seed=1)
    assert X.shape[1] == len(FEATURE_NAMES)
    assert Y.shape[1] == len(HORIZONS_S)
    tr, cal, te = split_by_episode(G, seed=0)
    assert set(G[tr]).isdisjoint(G[cal]) and set(G[tr]).isdisjoint(G[te]) and set(G[cal]).isdisjoint(G[te])
    assert len(tr) + len(cal) + len(te) == len(X)


def test_metrics_on_known_values():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    lo, hi = np.array([-1.0, 0.0, 2.5, 2.0]), np.array([1.0, 2.0, 3.0, 4.0])
    assert coverage(y, lo, hi) == 0.75
    assert mean_width(lo, hi) == pytest.approx(1.625)
    # one miss of 0.5 below the interval at alpha=0.1 -> penalty 2/0.1*0.5 = 10, averaged over 4
    assert interval_score(y, lo, hi, 0.1) == pytest.approx(1.625 + 10 / 4)
    assert width_error_correlation(y, lo, lo + 1.0) == 0.0  # constant width carries no information


def test_conformal_quantile_finite_sample_correction():
    scores = np.arange(1, 10, dtype=float)  # n = 9
    assert conformal_quantile(scores, 0.1) == 9.0  # ceil(10*0.9)/9 = 1 -> max
    assert conformal_quantile(scores, 0.5) == 5.0  # ceil(10*0.5)/9 -> 5th smallest
    assert conformal_quantile(scores, 0.01) == np.inf  # too few points for 99 %


class _ConstantMean:
    def predict(self, X):
        return np.zeros(len(X)), np.zeros(len(X))


@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_conformal_methods_reach_nominal_coverage_on_exchangeable_data(alpha):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6000, 2))
    y = X[:, 0] + rng.normal(scale=1 + np.abs(X[:, 1]), size=6000)  # heteroscedastic noise
    tr, cal, te = slice(0, 2000), slice(2000, 4000), slice(4000, 6000)

    sc = SplitConformal(_ConstantMean()).fit(X[tr], y[tr], X[cal], y[cal])
    qr = QuantileRegression().fit(X[tr], y[tr], alphas=(alpha,))
    cqr = ConformalizedQR(qr).fit(X[tr], y[tr], X[cal], y[cal])
    for m in (sc, cqr):
        lo, hi = m.predict_interval(X[te], alpha)
        assert coverage(y[te], lo, hi) == pytest.approx(1 - alpha, abs=0.03)
