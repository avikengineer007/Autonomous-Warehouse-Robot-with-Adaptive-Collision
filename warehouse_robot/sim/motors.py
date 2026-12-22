"""Simulated motor plant with first-order lag and left/right mismatch."""
from __future__ import annotations

from warehouse_robot.interfaces.hardware import MotorDriver


class SimulatedMotorDriver(MotorDriver):
    """First-order motor lag model with configurable left/right gain mismatch."""

    def __init__(
        self,
        time_constant: float = 0.08,
        left_gain: float = 1.0,
        right_gain: float = 0.96,
        max_wheel_speed: float = 25.0,
    ) -> None:
        self.tau = max(1e-4, time_constant)
        self.left_gain = left_gain
        self.right_gain = right_gain
        self.max_wheel_speed = max_wheel_speed
        self._cmd_l = 0.0
        self._cmd_r = 0.0
        self._vel_l = 0.0
        self._vel_r = 0.0

    def set_wheel_commands(self, left_cmd: float, right_cmd: float) -> None:
        self._cmd_l = max(-self.max_wheel_speed, min(self.max_wheel_speed, left_cmd))
        self._cmd_r = max(-self.max_wheel_speed, min(self.max_wheel_speed, right_cmd))

    def step(self, dt: float) -> tuple[float, float]:
        alpha = min(1.0, dt / self.tau)
        target_l = self._cmd_l * self.left_gain
        target_r = self._cmd_r * self.right_gain
        self._vel_l += alpha * (target_l - self._vel_l)
        self._vel_r += alpha * (target_r - self._vel_r)
        return self._vel_l, self._vel_r

    def get_wheel_velocities(self) -> tuple[float, float]:
        return self._vel_l, self._vel_r

    def stop(self) -> None:
        self._cmd_l = 0.0
        self._cmd_r = 0.0
