'''
sensors and radars simulation for emden
'''
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

import worldconfig as cfg


@dataclass
class TrackEstimate:
    track_id: int
    pos: np.ndarray
    vel: np.ndarray
    range_m: float
    closing_speed: float
    threat_score: float
    hits: int
    age_s: float


class KalmanTrack3D:
    """6-state constant-velocity 3D Kalman Filter: [x, y, z, vx, vy, vz]."""

    def __init__(self, track_id: int, init_pos: np.ndarray, timestamp: float, pos_std: float):
        self.track_id = track_id
        self.x = np.zeros(6, dtype=np.float64)
        self.x[:3] = init_pos

        # High initial velocity uncertainty until second measurement arrives
        self.P = np.diag([
            pos_std**2, pos_std**2, pos_std**2,
            25.0, 25.0, 25.0,
        ]).astype(np.float64)

        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        self.hits = 1
        self.last_update_time = timestamp

    def predict(self, dt: float, accel_std: float) -> None:
        if dt <= 0.0:
            return

        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        q = accel_std**2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt

        Q = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            Q[i, i] = 0.25 * dt4 * q
            Q[i, i + 3] = 0.5 * dt3 * q
            Q[i + 3, i] = 0.5 * dt3 * q
            Q[i + 3, i + 3] = dt2 * q

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z_meas: np.ndarray, pos_std: float, timestamp: float) -> None:
        R = (pos_std**2) * np.eye(3, dtype=np.float64)
        y = z_meas - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y

        # Joseph form preserves symmetry and positive-definiteness
        I_KH = np.eye(6, dtype=np.float64) - (K @ self.H)
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        self.hits += 1
        self.last_update_time = timestamp


class SearchRadar:
    """360-degree noisy wide-area search radar with per-target Kalman tracking."""

    def __init__(self, seed: int = 42):
        self.origin = cfg.RADOME_POS.copy()
        self.max_range = cfg.RADAR_MAX_RANGE_M
        self.min_elev = math.radians(cfg.RADAR_MIN_ELEV_DEG)
        self.max_elev = math.radians(cfg.RADAR_MAX_ELEV_DEG)
        self.scan_period = 1.0 / cfg.RADAR_UPDATE_HZ
        self.noise_std = cfg.RADAR_POS_NOISE_STD_M
        self.miss_prob = cfg.RADAR_MISS_PROB
        self.accel_std = cfg.KF_PROCESS_ACCEL_STD
        self.timeout_s = cfg.KF_TRACK_TIMEOUT_S

        self.rng = np.random.default_rng(seed)
        self.tracks: Dict[int, KalmanTrack3D] = {}
        self._last_step_time: Optional[float] = None
        self._last_scan_time: float = -1e9

    def reset(self) -> None:
        self.tracks.clear()
        self._last_step_time = None
        self._last_scan_time = -1e9

    def _in_envelope(self, target_pos: np.ndarray) -> bool:
        rel = target_pos - self.origin
        dist = float(np.linalg.norm(rel))
        if dist < 0.5 or dist > self.max_range:
            return False
        horiz = math.hypot(rel[0], rel[1])
        elev = math.atan2(rel[2], max(horiz, 1e-6))
        return self.min_elev <= elev <= self.max_elev

    def step(
        self,
        sim_time: float,
        active_drones: Dict[int, np.ndarray],
    ) -> List[TrackEstimate]:
        """Advance radar tracks to sim_time and return confirmed targets ranked by threat."""
        if self._last_step_time is not None:
            dt = sim_time - self._last_step_time
            if dt > 0.0:
                for track in self.tracks.values():
                    track.predict(dt, self.accel_std)
        self._last_step_time = sim_time

        # Periodic radar measurement scan
        if (sim_time - self._last_scan_time) >= self.scan_period:
            self._last_scan_time = sim_time
            for drone_id, true_pos in active_drones.items():
                if not self._in_envelope(true_pos):
                    continue
                if self.rng.random() < self.miss_prob:
                    continue

                noisy_pos = true_pos + self.rng.normal(0.0, self.noise_std, size=3)
                if drone_id not in self.tracks:
                    self.tracks[drone_id] = KalmanTrack3D(
                        drone_id, noisy_pos, sim_time, self.noise_std
                    )
                else:
                    self.tracks[drone_id].update(noisy_pos, self.noise_std, sim_time)

        # Drop stale or neutralized tracks
        stale_ids = [
            tid for tid, tr in self.tracks.items()
            if (sim_time - tr.last_update_time) > self.timeout_s
            or tid not in active_drones
        ]
        for tid in stale_ids:
            del self.tracks[tid]

        # Build ranked threat list
        estimates: List[TrackEstimate] = []
        for tid, tr in self.tracks.items():
            if tr.hits < cfg.KF_CONFIRM_HITS:
                continue

            pos = tr.x[:3].copy()
            vel = tr.x[3:].copy()
            rel = pos - self.origin
            rng_m = float(np.linalg.norm(rel))
            closing = -float(np.dot(rel, vel)) / max(rng_m, 0.1)

            # Closer and faster-closing targets rank highest
            threat = (100.0 / max(rng_m, 1.0)) + 1.5 * max(0.0, closing)

            estimates.append(
                TrackEstimate(
                    track_id=tid,
                    pos=pos,
                    vel=vel,
                    range_m=rng_m,
                    closing_speed=closing,
                    threat_score=threat,
                    hits=tr.hits,
                    age_s=sim_time - tr.last_update_time,
                )
            )

        estimates.sort(key=lambda e: e.threat_score, reverse=True)
        return estimates

    @staticmethod
    def select_priority(tracks: List[TrackEstimate]) -> Optional[TrackEstimate]:
        return tracks[0] if tracks else None

    @staticmethod
    def select_dual_targets(
        tracks: List[TrackEstimate],
    ) -> Tuple[Optional[TrackEstimate], Optional[TrackEstimate]]:
        """Primary target for Wing 1, secondary (or same) target for Wing 2."""
        if not tracks:
            return None, None
        if len(tracks) == 1:
            return tracks[0], tracks[0]
        return tracks[0], tracks[1]