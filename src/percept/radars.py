'''
sensors and radars simulation for emden
'''
import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

import worldconfig as cfg


@dataclass
class TrackEstimate:
    track_id: int
    pos: np.ndarray
    vel: np.ndarray
    range_m: float
    closing_speed_mps: float
    threat_score: float
    hits: int
    age_s: float
    acc: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    maneuver_prob: float = 0.0


def _singer_F_Q(dt: float, tau: float, jerk_std: float) -> Tuple[np.ndarray, np.ndarray]:
    """Builds exact 9x9 Singer state transition matrix F and white-noise jerk covariance Q."""
    decay = math.exp(-dt / tau)
    a_v = tau * (1.0 - decay)
    a_p = (tau * tau) * (decay + (dt / tau) - 1.0)

    F = np.eye(9, dtype=np.float64)
    for i in range(3):
        F[i, i + 3] = dt
        F[i, i + 6] = a_p
        F[i + 3, i + 6] = a_v
        F[i + 6, i + 6] = decay

    qj = jerk_std * jerk_std
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt3 * dt
    dt5 = dt4 * dt
    q_block = np.array(
        [
            [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
            [dt4 / 8.0,  dt3 / 3.0, dt2 / 2.0],
            [dt3 / 6.0,  dt2 / 2.0, dt],
        ],
        dtype=np.float64,
    ) * qj

    Q = np.zeros((9, 9), dtype=np.float64)
    for i in range(3):
        idx = [i, i + 3, i + 6]
        Q[np.ix_(idx, idx)] = q_block
    return F, Q


class _IMMTrack:
    """
    Defense-standard 2-Model Interacting Multiple Model (IMM) Kalman Filter:
      - Model 0: Low-noise Constant-Velocity cruise (tau=0.12s, jerk=0.35 m/s^3)
      - Model 1: High-G Maneuver Singer acceleration (tau=0.90s, jerk=9.5 m/s^3)
    """

    # Markov mode transition matrix: P(mode j at k | mode i at k-1)
    PI = np.array([[0.90, 0.10], [0.14, 0.86]], dtype=np.float64)
    MODEL_PARAMS = (
        (cfg.IMM_CV_TAU_S, cfg.IMM_CV_JERK_STD),
        (cfg.IMM_MANEUVER_TAU_S, cfg.IMM_MANEUVER_JERK_STD),
    )

    def __init__(self, track_id: int, init_pos: np.ndarray, sim_time: float, noise_std_m: float):
        self.track_id = track_id
        x_init = np.zeros(9, dtype=np.float64)
        x_init[:3] = init_pos
        P_init = np.diag([0.25, 0.25, 0.25, 10.0, 10.0, 4.0, 4.0, 4.0, 2.0]).astype(np.float64)

        self.x_m = [x_init.copy(), x_init.copy()]
        self.P_m = [P_init.copy(), P_init.copy()]
        self.mu = np.array([0.65, 0.35], dtype=np.float64)

        self.hits = 1
        self.last_meas_t = sim_time
        self.prev_meas_pos = init_pos.copy()
        self.prev_meas_t = sim_time

        self._H = np.zeros((3, 9), dtype=np.float64)
        self._H[:3, :3] = np.eye(3)
        self._R = (noise_std_m * noise_std_m) * np.eye(3, dtype=np.float64)
        self._I9 = np.eye(9, dtype=np.float64)

    def update(self, meas_pos: np.ndarray, sim_time: float) -> None:
        dt = max(sim_time - self.last_meas_t, 1e-4)

        # Two-point velocity bootstrap on 2nd radar hit for rapid track lock
        if self.hits == 1:
            v_init = np.clip((meas_pos - self.prev_meas_pos) / dt, -20.0, 20.0)
            for j in range(2):
                self.x_m[j][:3] = meas_pos
                self.x_m[j][3:6] = v_init
                self.x_m[j][6:9] = 0.0
            self.hits = 2
            self.last_meas_t = sim_time
            self.prev_meas_pos = meas_pos.copy()
            self.prev_meas_t = sim_time
            return

        # 1. IMM Interaction / Mixing step
        c_bar = self.mu @ self.PI
        c_bar = np.maximum(c_bar, 1e-9)

        x_mix = [np.zeros(9, dtype=np.float64), np.zeros(9, dtype=np.float64)]
        P_mix = [np.zeros((9, 9), dtype=np.float64), np.zeros((9, 9), dtype=np.float64)]

        for j in range(2):
            w0 = (self.PI[0, j] * self.mu[0]) / c_bar[j]
            w1 = (self.PI[1, j] * self.mu[1]) / c_bar[j]
            xm = w0 * self.x_m[0] + w1 * self.x_m[1]
            d0 = (self.x_m[0] - xm)[:, None]
            d1 = (self.x_m[1] - xm)[:, None]
            Pm = w0 * (self.P_m[0] + d0 @ d0.T) + w1 * (self.P_m[1] + d1 @ d1.T)
            x_mix[j] = xm
            P_mix[j] = Pm

        # 2. Mode-Matched Predict, Kalman Update & Gaussian Likelihood
        log_lik = np.zeros(2, dtype=np.float64)
        for j in range(2):
            tau_j, jerk_j = self.MODEL_PARAMS[j]
            F, Q = _singer_F_Q(dt, tau_j, jerk_j)

            xp = F @ x_mix[j]
            Pp = F @ P_mix[j] @ F.T + Q

            y = meas_pos - xp[:3]
            S = Pp[:3, :3] + self._R
            S_inv = np.linalg.inv(S)
            det_S = max(float(np.linalg.det(S)), 1e-12)
            nis = float(y @ S_inv @ y)
            log_lik[j] = -0.5 * (3.0 * math.log(2.0 * math.pi) + math.log(det_S) + nis)

            K = Pp[:, :3] @ S_inv
            xu = xp + K @ y
            I_KH = self._I9 - K @ self._H
            Pu = I_KH @ Pp @ I_KH.T + K @ self._R @ K.T

            # Bound estimated acceleration physically
            an = float(np.linalg.norm(xu[6:9]))
            if an > cfg.KF_MAX_ACCEL_MPS2:
                xu[6:9] *= cfg.KF_MAX_ACCEL_MPS2 / an

            self.x_m[j] = xu
            self.P_m[j] = 0.5 * (Pu + Pu.T)

        # 3. Bayesian Mode Probability Update (log-sum-exp stable)
        log_post = log_lik + np.log(c_bar)
        log_post -= float(np.max(log_post))
        post = np.exp(log_post)
        post /= max(float(np.sum(post)), 1e-12)
        post = np.clip(post, 0.03, 0.97)
        self.mu = post / float(np.sum(post))

        self.hits += 1
        self.last_meas_t = sim_time
        self.prev_meas_pos = meas_pos.copy()
        self.prev_meas_t = sim_time

    def estimate_at(self, sim_time: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Fast non-mutating inter-scan IMM state propagation to sim_time."""
        dt = max(0.0, sim_time - self.last_meas_t)
        if dt <= 1e-6:
            x_comb = self.mu[0] * self.x_m[0] + self.mu[1] * self.x_m[1]
        else:
            x_props = []
            for j in range(2):
                tau_j, _ = self.MODEL_PARAMS[j]
                decay = math.exp(-dt / tau_j)
                a_v = tau_j * (1.0 - decay)
                a_p = (tau_j * tau_j) * (decay + (dt / tau_j) - 1.0)
                xm = self.x_m[j]
                xp = np.empty(9, dtype=np.float64)
                xp[:3] = xm[:3] + xm[3:6] * dt + xm[6:9] * a_p
                xp[3:6] = xm[3:6] + xm[6:9] * a_v
                xp[6:9] = xm[6:9] * decay
                x_props.append(xp)
            x_comb = self.mu[0] * x_props[0] + self.mu[1] * x_props[1]

        pos = x_comb[:3].copy()
        vel = x_comb[3:6].copy()
        acc = x_comb[6:9].copy() if self.hits >= 4 else np.zeros(3, dtype=np.float64)
        return pos, vel, acc, float(self.mu[1])


class SearchRadar:
    """360 deg C-UAS search radar paired with a 2-Model IMM (CV + High-G Maneuver) tracker."""

    def __init__(self, seed: int = 42, noise_std_m: float = cfg.RADAR_POS_NOISE_STD_M):
        self.rng = np.random.default_rng(seed)
        self.noise_std_m = float(noise_std_m)
        self.update_period = 1.0 / cfg.RADAR_UPDATE_HZ
        self.last_scan_time = -1e9
        self._tracks: Dict[int, _IMMTrack] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self.last_scan_time = -1e9

    def _in_radar_volume(self, pos: np.ndarray) -> bool:
        rel = pos - cfg.RADOME_POS
        rng = float(np.linalg.norm(rel))
        if rng < 0.4 or rng > cfg.RADAR_MAX_RANGE_M:
            return False
        horiz = math.hypot(float(rel[0]), float(rel[1]))
        elev_deg = math.degrees(math.atan2(float(rel[2]), max(horiz, 1e-6)))
        return cfg.RADAR_MIN_ELEV_DEG <= elev_deg <= cfg.RADAR_MAX_ELEV_DEG

    def step(self, sim_time: float, true_positions: Dict[int, np.ndarray]) -> List[TrackEstimate]:
        if (sim_time - self.last_scan_time) >= self.update_period:
            self.last_scan_time = sim_time
            for did, tpos in true_positions.items():
                if not self._in_radar_volume(tpos):
                    continue
                if self.rng.random() < cfg.RADAR_MISS_PROB:
                    continue
                meas = tpos + self.rng.normal(0.0, self.noise_std_m, size=3)
                if did in self._tracks:
                    self._tracks[did].update(meas, sim_time)
                else:
                    self._tracks[did] = _IMMTrack(did, meas, sim_time, self.noise_std_m)

        stale = [
            tid for tid, tr in self._tracks.items()
            if (sim_time - tr.last_meas_t) > cfg.KF_TRACK_TIMEOUT_S
        ]
        for tid in stale:
            del self._tracks[tid]

        out: List[TrackEstimate] = []
        for tid, tr in self._tracks.items():
            if tr.hits < cfg.KF_CONFIRM_HITS:
                continue

            pos, vel, acc, man_prob = tr.estimate_at(sim_time)

            rel = pos - cfg.EMDEN_IMPACT_CENTER
            rng = float(np.linalg.norm(rel))
            unit_in = -rel / max(rng, 1e-6)
            closing = float(np.dot(vel, unit_in))

            tti_est = rng / max(closing, 1.5)
            threat = (28.0 / max(rng, 1.0)) + max(0.0, closing) * 1.55 + (16.0 / max(tti_est, 0.5))

            out.append(
                TrackEstimate(
                    track_id=tid,
                    pos=pos,
                    vel=vel,
                    acc=acc,
                    maneuver_prob=man_prob,
                    range_m=rng,
                    closing_speed_mps=closing,
                    threat_score=threat,
                    hits=tr.hits,
                    age_s=sim_time - tr.last_meas_t,
                )
            )

        out.sort(key=lambda t: t.threat_score, reverse=True)
        return out