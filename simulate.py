"""Stochastic highway car-following simulator.

A platoon of vehicles drives in a single lane. The lead vehicle follows a random
speed profile; every follower is driven by the Intelligent Driver Model (IDM)
with its own driver parameters plus a small random acceleration disturbance
(an Ornstein-Uhlenbeck process) that makes human-like driving non-deterministic.

Three operating conditions ("domains") are defined so that distribution shift
can be studied in a controlled way:

* ``nominal``         - free-flowing traffic, the training distribution.
* ``dense_stop_go``   - denser, stop-and-go traffic with stronger braking waves
                        and more aggressive / heterogeneous drivers
                        (shift in the traffic scene itself).
* ``sensor_noise``    - nominal traffic, but the gap and speed measurements the
                        predictor receives are corrupted by noise
                        (shift caused by perception uncertainty propagating to
                        the prediction).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DT = 0.1  # simulation step [s]


@dataclass(frozen=True)
class DomainConfig:
    name: str
    leader_mean_speed: tuple[float, float]  # range of mean leader speed [m/s]
    leader_speed_amp: tuple[float, float]  # range of leader speed oscillation [m/s]
    leader_period: tuple[float, float]  # range of oscillation period [s]
    time_headway: tuple[float, float]  # IDM desired time headway T [s]
    max_accel: tuple[float, float]  # IDM a [m/s^2]
    comfort_decel: tuple[float, float]  # IDM b [m/s^2]
    accel_noise_std: float  # OU disturbance std [m/s^2]
    initial_gap: tuple[float, float]  # initial spacing [m]
    obs_gap_noise_std: float = 0.0  # measurement noise on gap [m]
    obs_speed_noise_std: float = 0.0  # measurement noise on speeds [m/s]


DOMAINS: dict[str, DomainConfig] = {
    "nominal": DomainConfig(
        name="nominal",
        leader_mean_speed=(22.0, 28.0),
        leader_speed_amp=(1.0, 4.0),
        leader_period=(20.0, 40.0),
        time_headway=(1.3, 1.9),
        max_accel=(0.8, 1.4),
        comfort_decel=(1.5, 2.2),
        accel_noise_std=0.25,
        initial_gap=(35.0, 50.0),
    ),
    "dense_stop_go": DomainConfig(
        name="dense_stop_go",
        leader_mean_speed=(9.0, 15.0),
        leader_speed_amp=(5.0, 8.0),
        leader_period=(12.0, 25.0),
        time_headway=(0.8, 1.6),
        max_accel=(1.2, 2.2),
        comfort_decel=(2.0, 3.5),
        accel_noise_std=0.45,
        initial_gap=(12.0, 25.0),
    ),
    "sensor_noise": DomainConfig(
        name="sensor_noise",
        leader_mean_speed=(22.0, 28.0),
        leader_speed_amp=(1.0, 4.0),
        leader_period=(20.0, 40.0),
        time_headway=(1.3, 1.9),
        max_accel=(0.8, 1.4),
        comfort_decel=(1.5, 2.2),
        accel_noise_std=0.25,
        initial_gap=(35.0, 50.0),
        obs_gap_noise_std=2.0,
        obs_speed_noise_std=0.8,
    ),
}

VEHICLE_LENGTH = 12.0  # heavy-duty vehicle length [m]
MIN_GAP = 3.0  # IDM jam distance s0 [m]


def idm_acceleration(v, v_lead, gap, v0, T, a, b, s0=MIN_GAP, delta=4.0):
    """Intelligent Driver Model acceleration (vectorised)."""
    dv = v - v_lead
    s_star = s0 + np.maximum(0.0, v * T + v * dv / (2.0 * np.sqrt(a * b)))
    gap = np.maximum(gap, 0.1)
    return a * (1.0 - (v / v0) ** delta - (s_star / gap) ** 2)


def simulate_episode(cfg: DomainConfig, rng: np.random.Generator,
                     n_vehicles: int = 8, duration: float = 60.0) -> dict[str, np.ndarray]:
    """Simulate one platoon episode.

    Returns ground-truth arrays of shape (n_steps, n_vehicles) for position ``x``
    and speed ``v``, plus *observed* gap / speed arrays that include measurement
    noise for the ``sensor_noise`` domain.
    """
    n_steps = int(round(duration / DT)) + 1
    t = np.arange(n_steps) * DT

    # Lead vehicle speed profile: mean + sinusoid + a random braking event
    v_mean = rng.uniform(*cfg.leader_mean_speed)
    amp = rng.uniform(*cfg.leader_speed_amp)
    period = rng.uniform(*cfg.leader_period)
    phase = rng.uniform(0, 2 * np.pi)
    v_leader = v_mean + amp * np.sin(2 * np.pi * t / period + phase)
    brake_start = rng.uniform(10, duration - 15)
    brake_depth = rng.uniform(0.2, 0.5) * v_mean
    brake = brake_depth * np.exp(-0.5 * ((t - brake_start) / 2.5) ** 2)
    v_leader = np.clip(v_leader - brake, 0.0, None)

    # Driver parameters for followers
    n_f = n_vehicles - 1
    T = rng.uniform(*cfg.time_headway, size=n_f)
    a = rng.uniform(*cfg.max_accel, size=n_f)
    b = rng.uniform(*cfg.comfort_decel, size=n_f)
    v0 = rng.uniform(1.1, 1.3, size=n_f) * max(v_mean + amp, 15.0)

    x = np.zeros((n_steps, n_vehicles))
    v = np.zeros((n_steps, n_vehicles))
    gaps0 = rng.uniform(*cfg.initial_gap, size=n_f) + VEHICLE_LENGTH
    x[0, 0] = 0.0
    x[0, 1:] = -np.cumsum(gaps0)
    v[0, 0] = v_leader[0]
    v[0, 1:] = v_leader[0] * rng.uniform(0.95, 1.05, size=n_f)

    noise = np.zeros(n_f)
    theta = 0.5  # OU mean-reversion rate [1/s]
    for k in range(n_steps - 1):
        v[k, 0] = v_leader[k]
        gap = x[k, :-1] - x[k, 1:] - VEHICLE_LENGTH
        acc = idm_acceleration(v[k, 1:], v[k, :-1], gap, v0, T, a, b)
        noise += -theta * noise * DT + cfg.accel_noise_std * np.sqrt(2 * theta * DT) * rng.standard_normal(n_f)
        acc = np.clip(acc + noise, -8.0, 3.0)
        v[k + 1, 1:] = np.maximum(v[k, 1:] + acc * DT, 0.0)
        x[k + 1, 1:] = x[k, 1:] + v[k, 1:] * DT + 0.5 * acc * DT ** 2
        x[k + 1, 1:] = np.maximum(x[k + 1, 1:], x[k, 1:])  # no reversing
        x[k + 1, 0] = x[k, 0] + v_leader[k] * DT
    v[-1, 0] = v_leader[-1]

    gap_true = x[:, :-1] - x[:, 1:] - VEHICLE_LENGTH
    obs_gap = gap_true + cfg.obs_gap_noise_std * rng.standard_normal(gap_true.shape)
    obs_v = v + cfg.obs_speed_noise_std * rng.standard_normal(v.shape)

    return {"t": t, "x": x, "v": v, "gap": gap_true, "obs_gap": obs_gap, "obs_v": obs_v}
