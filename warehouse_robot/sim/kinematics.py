"""Differential-drive kinematics with speed and acceleration limits."""
from __future__ import annotations

from dataclasses import dataclass
import math


def normalize_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class RobotState:
    """Ground-truth 2D pose and velocity of the differential-drive robot."""
    x: float
    y: float
    theta: float
    v: float = 0.0
    w: float = 0.0


class DifferentialDriveKinematics:
    """Enforces speed/acceleration limits and integrates 2D unicycle pose."""

    def __init__(
        self,
        max_linear_speed: float = 1.2,
        max_angular_speed: float = 2.0,
        max_linear_accel: float = 1.5,
        max_linear_decel: float = 2.0,
        max_angular_accel: float = 3.0,
    ) -> None:
        self.max_v = max_linear_speed
        self.max_w = max_angular_speed
        self.max_a = max_linear_accel
        self.max_d = max_linear_decel
        self.max_alpha = max_angular_accel

    def clamp_velocity(self, v_cmd: float, w_cmd: float) -> tuple[float, float]:
        v = max(-self.max_v, min(self.max_v, v_cmd))
        w = max(-self.max_w, min(self.max_w, w_cmd))
        return v, w

    def step(self, state: RobotState, v_target: float, w_target: float, dt: float) -> RobotState:
        """Advance state by dt with acceleration/deceleration limits."""
        v_t, w_t = self.clamp_velocity(v_target, w_target)

        # Linear acceleration / deceleration limit
        dv = v_t - state.v
        if abs(v_t) < abs(state.v) or (v_t * state.v < 0):
            max_dv = self.max_d * dt
        else:
            max_dv = self.max_a * dt
        if abs(dv) > max_dv:
            v_new = state.v + math.copysign(max_dv, dv)
        else:
            v_new = v_t

        # Angular acceleration limit
        dw = w_t - state.w
        max_dw = self.max_alpha * dt
        if abs(dw) > max_dw:
            w_new = state.w + math.copysign(max_dw, dw)
        else:
            w_new = w_t

        # Midpoint integration
        theta_mid = state.theta + 0.5 * w_new * dt
        x_new = state.x + v_new * math.cos(theta_mid) * dt
        y_new = state.y + v_new * math.sin(theta_mid) * dt
        theta_new = normalize_angle(state.theta + w_new * dt)

        return RobotState(x=x_new, y=y_new, theta=theta_new, v=v_new, w=w_new)
