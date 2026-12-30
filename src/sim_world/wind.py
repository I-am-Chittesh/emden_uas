'''
wind vectors gen for the sim world
'''

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class WindPreset:
    name: str
    base_speed_mps: float
    gust_amp_mps: float


WIND_PRESETS: Tuple[WindPreset, ...] = (
    WindPreset("CALM", 0.0, 0.0),
    WindPreset("BREEZE", 12.0, 2.0),
    WindPreset("GALE", 20.0, 3.5),
    WindPreset("STORM", 28.0, 5.0),
)


class WindField:
    """3D atmospheric crosswind & dynamic gust generator for ballistic simulation."""

    def __init__(self, preset_idx: int = 2, bearing_deg: float = 90.0, gusts_enabled: bool = True):
        self.preset_idx = preset_idx % len(WIND_PRESETS)
        self.bearing_rad = math.radians(bearing_deg)
        self.gusts_enabled = gusts_enabled
        self._last_vec = np.zeros(3, dtype=np.float64)

    @property
    def preset(self) -> WindPreset:
        return WIND_PRESETS[self.preset_idx]

    def set_preset(self, idx: int) -> WindPreset:
        self.preset_idx = idx % len(WIND_PRESETS)
        return self.preset

    def cycle_preset(self) -> WindPreset:
        self.preset_idx = (self.preset_idx + 1) % len(WIND_PRESETS)
        return self.preset

    def rotate_bearing(self, delta_deg: float) -> float:
        self.bearing_rad = (self.bearing_rad + math.radians(delta_deg)) % (2.0 * math.pi)
        return math.degrees(self.bearing_rad)

    def get_wind(self, sim_time: float) -> np.ndarray:
        """Returns live 3D wind velocity vector (m/s) blowing toward bearing_rad."""
        p = self.preset
        if p.base_speed_mps <= 1e-6:
            self._last_vec = np.zeros(3, dtype=np.float64)
            return self._last_vec.copy()

        gust = 0.0
        dir_jitter = 0.0
        vert_gust = 0.0
        if self.gusts_enabled and p.gust_amp_mps > 0.0:
            gust = p.gust_amp_mps * (
                0.60 * math.sin(0.55 * sim_time)
                + 0.40 * math.sin(1.45 * sim_time + 1.1)
            )
            dir_jitter = math.radians(6.0) * math.sin(0.35 * sim_time + 0.4)
            vert_gust = 0.12 * p.gust_amp_mps * math.sin(0.85 * sim_time + 2.0)

        speed = max(0.0, p.base_speed_mps + gust)
        ang = self.bearing_rad + dir_jitter
        self._last_vec = np.array(
            [speed * math.cos(ang), speed * math.sin(ang), vert_gust],
            dtype=np.float64,
        )
        return self._last_vec.copy()

    def speed_mps(self) -> float:
        return float(np.linalg.norm(self._last_vec[:2]))

    def bearing_deg(self) -> float:
        if self.speed_mps() < 0.1:
            return math.degrees(self.bearing_rad) % 360.0
        return math.degrees(math.atan2(float(self._last_vec[1]), float(self._last_vec[0]))) % 360.0

    def label(self) -> str:
        return f"{self.preset.name} {self.speed_mps():4.1f}m/s @{self.bearing_deg():03.0f}d"