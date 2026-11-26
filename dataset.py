"""Turn simulated episodes into a supervised trajectory-prediction dataset.

Each sample is one follower vehicle at one time instant ``t``:

* **Inputs**  - the last 2 s of *observed* ego speed, gap to the vehicle in front
  and relative speed, sampled every 0.5 s (15 features).
* **Targets** - the true longitudinal displacement of the ego vehicle at
  horizons of 1, 2 and 3 s, expressed as the *residual* with respect to a
  constant-velocity extrapolation (``x(t+h) - x(t) - v_obs(t) * h``).
  Predicting a residual keeps the learning problem well conditioned; adding
  ``v_obs(t) * h`` back gives the absolute displacement, and interval widths are
  identical in both representations.
"""

from __future__ import annotations

import numpy as np

from .simulate import DOMAINS, DT, simulate_episode

HISTORY_S = (-2.0, -1.5, -1.0, -0.5, 0.0)
HORIZONS_S = (1.0, 2.0, 3.0)
SAMPLE_STRIDE_S = 0.5

FEATURE_NAMES = (
    [f"v_ego_t{h:+.1f}" for h in HISTORY_S]
    + [f"gap_t{h:+.1f}" for h in HISTORY_S]
    + [f"dv_t{h:+.1f}" for h in HISTORY_S]
)


def episode_to_samples(ep: dict[str, np.ndarray]):
    hist = [int(round(h / DT)) for h in HISTORY_S]
    hor = [int(round(h / DT)) for h in HORIZONS_S]
    stride = int(round(SAMPLE_STRIDE_S / DT))
    n_steps, n_veh = ep["x"].shape

    X, Y = [], []
    for k in range(-hist[0], n_steps - hor[-1], stride):
        for j in range(1, n_veh):  # followers only
            v_ego = ep["obs_v"][[k + o for o in hist], j]
            gap = ep["obs_gap"][[k + o for o in hist], j - 1]
            dv = ep["obs_v"][[k + o for o in hist], j - 1] - v_ego
            X.append(np.concatenate([v_ego, gap, dv]))
            disp = np.array([ep["x"][k + h, j] - ep["x"][k, j] for h in hor])
            Y.append(disp - v_ego[-1] * np.array(HORIZONS_S))
    return np.asarray(X), np.asarray(Y)


def make_dataset(domain: str, n_episodes: int, seed: int):
    """Return ``X`` (n, 15), ``Y`` (n, 3) and ``groups`` (episode id per sample)."""
    rng = np.random.default_rng(seed)
    cfg = DOMAINS[domain]
    Xs, Ys, Gs = [], [], []
    for e in range(n_episodes):
        X, Y = episode_to_samples(simulate_episode(cfg, rng))
        Xs.append(X)
        Ys.append(Y)
        Gs.append(np.full(len(X), e))
    return np.vstack(Xs), np.vstack(Ys), np.concatenate(Gs)


def split_by_episode(groups: np.ndarray, fractions=(0.6, 0.2, 0.2), seed: int = 0):
    """Split sample indices into train / calibration / test by *episode*,
    so that no episode leaks between the splits."""
    rng = np.random.default_rng(seed)
    episodes = rng.permutation(np.unique(groups))
    n = len(episodes)
    n_tr = int(round(fractions[0] * n))
    n_cal = int(round(fractions[1] * n))
    ep_tr, ep_cal, ep_te = episodes[:n_tr], episodes[n_tr:n_tr + n_cal], episodes[n_tr + n_cal:]
    return (np.flatnonzero(np.isin(groups, ep_tr)),
            np.flatnonzero(np.isin(groups, ep_cal)),
            np.flatnonzero(np.isin(groups, ep_te)))
