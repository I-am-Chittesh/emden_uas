'''
sensors and radars simulation for emden
'''
import math
from dataclasses import dataclass, field
from typing import Dict, List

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


class _KalmanTrack9D:
    """9-state Singer Constant-Acceleration Kalman Filter [x, y, z, vx, vy, vz, ax, ay, az]."""

    def __init__(self, track_id: int, init_pos: np.ndarray, sim_time: float):
        self.track_id = track_id
        self.x = np.zeros(9, dtype=np.float64)
        self.x[:3] = init_pos
        self.P = np.diag([0.25, 0.25, 0.25, 8.0, 8.0, 3.5, 2.5, 2.5, 1.5]).astype(np.float64)

        self.hits = 1
        self.last_predict_t = sim_time
        self.last_meas_t = sim_time
        self.prev_meas_pos = init_pos.copy()
        self.prev_meas_t = sim_time

        self._H = np.zeros((3, 9), dtype=np.float64)
        self._H[:3, :3] = np.eye(3)
        self._R = (cfg.RADAR_POS_NOISE_STD_M ** 2) * np.eye(3, dtype=np.float64)
        self._I9 = np.eye(9, dtype=np.float64)

    def predict(self, sim_time: float) -> None:
        dt = sim_time - self.last_predict_t
        if dt <= 1e-6:
            return
        self.last_predict_t = sim_time

        tau = cfg.KF_ACC_TAU_S
        decay = math.exp(-dt / tau)
        a_v = tau * (1.0 - decay)
        a_p = (tau * tau) * (decay + (dt / tau) - 1.0)

        F = np.eye(9, dtype=np.float64)
        for i in range(3):
            F[i, i + 3] = dt
            F[i, i + 6] = a_p
            F[i + 3, i + 6] = a_v
            F[i + 6, i + 6] = decay

        qj = cfg.KF_JERK_STD ** 2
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

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, meas_pos: np.ndarray, sim_time: float) -> None:
        self.predict(sim_time)

        if self.hits == 1:
            dt_m = max(sim_time - self.prev_meas_t, 1e-3)
            v_init = np.clip((meas_pos - self.prev_meas_pos) / dt_m, -18.0, 18.0)
            self.x[:3] = meas_pos
            self.x[3:6] = v_init
            self.x[6:9] = 0.0
            self.hits = 2
            self.last_meas_t = sim_time
            self.prev_meas_pos = meas_pos.copy()
            self.prev_meas_t = sim_time
            return

        y = meas_pos - self.x[:3]
        S = self.P[:3, :3] + self._R
        K = self.P[:, :3] @ np.linalg.inv(S)

        self.x = self.x + K @ y
        I_KH = self._I9 - K @ self._H
        self.P = I_KH @ self.P @ I_KH.T + K @ self._R @ K.T

        a_norm = float(np.linalg.norm(self.x[6:9]))
        if a_norm > cfg.KF_MAX_ACCEL_MPS2:
            self.x[6:9] *= cfg.KF_MAX_ACCEL_MPS2 / a_norm

        self.hits += 1
        self.last_meas_t = sim_time
        self.prev_meas_pos = meas_pos.copy()
        self.prev_meas_t = sim_time


class SearchRadar:
    """360 deg C-UAS search radar paired with a smoothed 9-state Singer CA Kalman tracker."""

    def __init__(self, seed: int = 42, noise_std_m: float = cfg.RADAR_POS_NOISE_STD_M):
        self.rng = np.random.default_rng(seed)
        self.noise_std_m = float(noise_std_m)
        self.update_period = 1.0 / cfg.RADAR_UPDATE_HZ
        self.last_scan_time = -1e9
        self._tracks: Dict[int, _KalmanTrack9D] = {}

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
                    self._tracks[did] = _KalmanTrack9D(did, meas, sim_time)

        stale = [
            tid for tid, tr in self._tracks.items()
            if (sim_time - tr.last_meas_t) > cfg.KF_TRACK_TIMEOUT_S
        ]
        for tid in stale:
            del self._tracks[tid]

        out: List[TrackEstimate] = []
        for tid, tr in self._tracks.items():
            tr.predict(sim_time)
            if tr.hits < cfg.KF_CONFIRM_HITS:
                continue

            pos = tr.x[:3].copy()
            vel = tr.x[3:6].copy()

            # Smooth deadband on estimated acceleration: zero jitter on straight flights, clean curve lead on turns
            if tr.hits < 5:
                acc = np.zeros(3, dtype=np.float64)
            else:
                raw_acc = tr.x[6:9]
                a_mag = float(np.linalg.norm(raw_acc))
                if a_mag <= cfg.KF_ACC_DEADBAND_MPS2:
                    acc = np.zeros(3, dtype=np.float64)
                else:
                    scale = (a_mag - cfg.KF_ACC_DEADBAND_MPS2) / a_mag
                    acc = raw_acc * scale

            rel = pos - cfg.EMDEN_IMPACT_CENTER
            rng = float(np.linalg.norm(rel))
            unit_in = -rel / max(rng, 1e-6)
            closing = float(np.dot(vel, unit_in))

            tti_est = rng / max(closing, 1.5)
            threat = (28.0 / max(rng, 1.0)) + max(0.0, closing) * 1.45 + (14.0 / max(tti_est, 0.5))

            out.append(
                TrackEstimate(
                    track_id=tid,
                    pos=pos,
                    vel=vel,
                    acc=acc,
                    range_m=rng,
                    closing_speed_mps=closing,
                    threat_score=threat,
                    hits=tr.hits,
                    age_s=sim_time - tr.last_meas_t,
                )
            )

        out.sort(key=lambda t: t.threat_score, reverse=True)
        return out