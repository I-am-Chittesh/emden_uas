'''
manual drone controller file
'''

import sys
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2

import worldconfig as cfg

if sys.platform == "win32":
    import ctypes
    _USER32 = ctypes.windll.user32
else:
    _USER32 = None

# Windows Virtual-Key codes for simultaneous zero-latency held-key polling
VK_W = 0x57
VK_A = 0x41
VK_S = 0x53
VK_D = 0x44
VK_SPACE = 0x20
VK_SHIFT = 0x10
VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28

SPAWN_TYPES: Tuple[str, ...] = ("WEAVE", "INBOUND", "ORBIT")


def is_key_down(vk_code: int) -> bool:
    """Returns True while the physical key is held down (Windows native, safe Linux fallback)."""
    if _USER32 is None:
        return False
    return bool(_USER32.GetAsyncKeyState(vk_code) & 0x8000)


@dataclass
class FPVInput:
    fwd: float       # [-1, +1] W / S
    strafe: float    # [-1, +1] A (left) / D (right)
    climb: float     # [-1, +1] UP / DOWN arrows
    yaw_rate: float  # [-1, +1] LEFT / RIGHT arrows
    boost: bool      # SHIFT


@dataclass
class RWSInput:
    yaw_cmd: float   # [-1, +1] LEFT (+CCW) / RIGHT (-CW)
    pitch_cmd: float # [-1, +1] UP (+elev) / DOWN (-elev)
    fast: bool       # SHIFT
    fire: bool       # SPACE held


@dataclass
class PPIClickEvent:
    kind: str        # "spawn" (left-click) or "designate" (right-click)
    world_x: float
    world_y: float


class ManualInputController:
    """Polls smooth simultaneous FPV/RWS controls and maps Radar PPI mouse clicks to world XY."""

    def __init__(self, ppi_x_offset: int, ppi_y_offset: int, ppi_size: int):
        self.ppi_x0 = int(ppi_x_offset)
        self.ppi_y0 = int(ppi_y_offset)
        self.ppi_size = int(ppi_size)
        self.spawn_type_idx = 0
        self._click_queue: List[PPIClickEvent] = []

    @property
    def spawn_type(self) -> str:
        return SPAWN_TYPES[self.spawn_type_idx]

    def cycle_spawn_type(self) -> str:
        self.spawn_type_idx = (self.spawn_type_idx + 1) % len(SPAWN_TYPES)
        return self.spawn_type

    def poll_fpv(self) -> FPVInput:
        """WASD = thrust/strafe, Arrow Keys = climb/dive + yaw, Shift = Boost."""
        fwd = (1.0 if is_key_down(VK_W) else 0.0) - (1.0 if is_key_down(VK_S) else 0.0)
        strafe = (1.0 if is_key_down(VK_A) else 0.0) - (1.0 if is_key_down(VK_D) else 0.0)
        climb = (1.0 if is_key_down(VK_UP) else 0.0) - (1.0 if is_key_down(VK_DOWN) else 0.0)
        yaw = (1.0 if is_key_down(VK_LEFT) else 0.0) - (1.0 if is_key_down(VK_RIGHT) else 0.0)
        boost = is_key_down(VK_SHIFT)
        return FPVInput(fwd=fwd, strafe=strafe, climb=climb, yaw_rate=yaw, boost=boost)

    def poll_rws(self) -> RWSInput:
        """Arrow Keys = manual turret slew, Shift = fast slew, Space = fire."""
        yaw = (1.0 if is_key_down(VK_LEFT) else 0.0) - (1.0 if is_key_down(VK_RIGHT) else 0.0)
        pitch = (1.0 if is_key_down(VK_UP) else 0.0) - (1.0 if is_key_down(VK_DOWN) else 0.0)
        fast = is_key_down(VK_SHIFT)
        fire = is_key_down(VK_SPACE)
        return RWSInput(yaw_cmd=yaw, pitch_cmd=pitch, fast=fast, fire=fire)

    def _px_to_world_xy(self, px: int, py: int) -> Optional[Tuple[float, float]]:
        lx = px - self.ppi_x0
        ly = py - self.ppi_y0
        if not (0 <= lx < self.ppi_size and 0 <= ly < self.ppi_size):
            return None

        c = self.ppi_size * 0.5
        max_r_px = (self.ppi_size * 0.5) - 22.0
        scale = max_r_px / cfg.ARENA_RADIUS_M
        wx = (lx - c) / scale
        wy = (c - ly) / scale

        # Clamp inside safe spawn annulus (outside 4m perimeter, inside arena radius)
        rng = math.hypot(wx, wy)
        if rng > cfg.ARENA_RADIUS_M + 2.0:
            return None
        return wx, wy

    def on_mouse(self, event: int, x: int, y: int, flags: int, param=None) -> None:
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            return
        wxy = self._px_to_world_xy(x, y)
        if wxy is None:
            return
        kind = "spawn" if event == cv2.EVENT_LBUTTONDOWN else "designate"
        self._click_queue.append(PPIClickEvent(kind=kind, world_x=wxy[0], world_y=wxy[1]))

    def pop_clicks(self) -> List[PPIClickEvent]:
        events = list(self._click_queue)
        self._click_queue.clear()
        return events