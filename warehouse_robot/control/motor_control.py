"""Per-wheel PID controller with anti-windup and differential-drive conversion."""
from __future__ import annotations

from warehouse_robot.interfaces.hardware import MotorDriver


class WheelPID:
    """Discrete PID controller with clamping anti-windup."""

    def __init__(
        self,
        kp: float = 0.6,
        ki: float = 2.0,
        kd: float = 0.01,
        integral_limit: float = 5.0,
        output_limit: float = 25.0,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.output_limit = output_limit
        self._integral = 0.0
        self._prev_error = 0.0

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = 0.0

    def update(self, target: float, measured: float, dt: float) -> float:
        if dt <= 0.0:
            return 0.0
        error = target - measured
        # Anti-windup: clamp integral
        self._integral = max(
            -self.integral_limit,
            min(self.integral_limit, self._integral + error * dt),
        )
        derivative = (error - self._prev_error) / dt
        self._prev_error = error

        # Feedforward + PID
        out = target + self.kp * error + self.ki * self._integral + self.kd * derivative
        return max(-self.output_limit, min(self.output_limit, out))


class MotorController:
    """Converts (v, w) commands to wheel speeds and runs per-wheel PID."""

    def __init__(
        self,
        driver: MotorDriver,
        wheel_base: float = 0.40,
        wheel_radius: float = 0.06,
        pid_params: dict | None = None,
    ) -> None:
        self.driver = driver
        self.wheel_base = wheel_base
        self.wheel_radius = wheel_radius
        params = pid_params or {}
        self.pid_left = WheelPID(**params)
        self.pid_right = WheelPID(**params)

    def twist_to_wheels(self, v: float, w: float) -> tuple[float, float]:
        """Convert linear (m/s) and angular (rad/s) velocity to (w_L, w_R) rad/s."""
        v_l = v - 0.5 * w * self.wheel_base
        v_r = v + 0.5 * w * self.wheel_base
        return v_l / self.wheel_radius, v_r / self.wheel_radius

    def wheels_to_twist(self, w_l: float, w_r: float) -> tuple[float, float]:
        """Convert wheel angular velocities (rad/s) to (v, w)."""
        v_l = w_l * self.wheel_radius
        v_r = w_r * self.wheel_radius
        v = 0.5 * (v_l + v_r)
        w = (v_r - v_l) / self.wheel_base
        return v, w

    def update(self, v_cmd: float, w_cmd: float, dt: float) -> tuple[float, float]:
        """Compute PID wheel commands and send to motor driver."""
        target_l, target_r = self.twist_to_wheels(v_cmd, w_cmd)
        meas_l, meas_r = self.driver.get_wheel_velocities()
        cmd_l = self.pid_left.update(target_l, meas_l, dt)
        cmd_r = self.pid_right.update(target_r, meas_r, dt)
        self.driver.set_wheel_commands(cmd_l, cmd_r)
        return cmd_l, cmd_r

    def stop(self) -> None:
        self.pid_left.reset()
        self.pid_right.reset()
        self.driver.stop()
