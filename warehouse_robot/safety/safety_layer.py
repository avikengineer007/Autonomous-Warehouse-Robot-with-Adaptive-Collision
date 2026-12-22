"""Adaptive safety layer: stopping distance, sensor health watchdog, and E-stop."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from warehouse_robot.interfaces.hardware import (
    LidarScan,
    UltrasonicReading,
    EncoderReading,
    IMUReading,
)


@dataclass
class SafetyStatus:
    safe_to_move: bool
    e_stop_active: bool
    sensor_healthy: bool
    obstacle_too_close: bool
    stopping_distance: float
    sensor_confidence: float
    clutter_level: float
    reason: str = "OK"


class SafetyLayer:
    """Overrides motion commands when safety limits or sensor health are violated."""

    def __init__(self, robot_cfg: dict, safety_cfg: dict) -> None:
        self.robot_radius = float(robot_cfg["radius"])
        self.max_decel = float(robot_cfg["max_linear_decel"])
        self.latency = float(safety_cfg["latency"])
        self.base_margin = float(safety_cfg["base_margin"])
        self.clutter_gain = float(safety_cfg["clutter_gain"])
        self.low_conf_gain = float(safety_cfg["low_conf_gain"])
        self.min_confidence = float(safety_cfg["min_confidence"])
        self.stale_timeout = float(safety_cfg["sensor_stale_timeout"])

        self.manual_estop = False
        self._last_valid_lidar = 0.0
        self._last_valid_us = 0.0
        self._last_valid_enc = 0.0
        self._last_valid_imu = 0.0

    def reset(self, now: float = 0.0) -> None:
        self.manual_estop = False
        self._last_valid_lidar = now
        self._last_valid_us = now
        self._last_valid_enc = now
        self._last_valid_imu = now

    def compute_stopping_distance(
        self,
        v: float,
        clutter_level: float = 0.0,
        sensor_confidence: float = 1.0,
    ) -> float:
        """d_stop = v*latency + v^2/(2*max_decel) + adaptive_margin."""
        v_abs = abs(v)
        margin = (
            self.base_margin
            + self.clutter_gain * clutter_level
            + self.low_conf_gain * max(0.0, 1.0 - sensor_confidence)
        )
        return v_abs * self.latency + (v_abs ** 2) / (2.0 * self.max_decel) + margin

    def evaluate(
        self,
        now: float,
        v_curr: float,
        lidar: LidarScan,
        us: UltrasonicReading,
        enc: EncoderReading,
        imu: IMUReading,
    ) -> SafetyStatus:
        if lidar.valid:
            self._last_valid_lidar = lidar.timestamp
        if us.valid:
            self._last_valid_us = us.timestamp
        if enc.valid:
            self._last_valid_enc = enc.timestamp
        if imu.valid:
            self._last_valid_imu = imu.timestamp

        # Sensor confidence = fraction of sensors currently valid and fresh
        fresh_flags = [
            (now - self._last_valid_lidar) <= self.stale_timeout,
            (now - self._last_valid_us) <= self.stale_timeout,
            (now - self._last_valid_enc) <= self.stale_timeout,
            (now - self._last_valid_imu) <= self.stale_timeout,
        ]
        sensor_confidence = sum(1.0 for f in fresh_flags if f) / len(fresh_flags)
        sensor_healthy = sensor_confidence >= self.min_confidence and fresh_flags[0] and fresh_flags[2]

        # Clutter level = fraction of lidar rays within 1.5m
        clutter_level = 0.0
        min_front_dist = float("inf")
        if lidar.valid and len(lidar.ranges) > 0:
            clutter_level = float(np.mean(lidar.ranges < 1.5))
            front_mask = np.abs(lidar.angles) <= math.radians(35.0)
            if np.any(front_mask):
                min_front_dist = min(min_front_dist, float(np.min(lidar.ranges[front_mask])) - self.robot_radius)

        if us.valid and len(us.ranges) > 0:
            front_us = np.abs(us.angles) <= math.radians(45.0)
            if np.any(front_us):
                min_front_dist = min(min_front_dist, float(np.min(us.ranges[front_us])) - self.robot_radius)

        d_stop = self.compute_stopping_distance(v_curr, clutter_level, sensor_confidence)
        obstacle_too_close = min_front_dist < d_stop

        if self.manual_estop:
            return SafetyStatus(False, True, sensor_healthy, obstacle_too_close, d_stop, sensor_confidence, clutter_level, "E_STOP")
        if not sensor_healthy:
            return SafetyStatus(False, False, False, obstacle_too_close, d_stop, sensor_confidence, clutter_level, "SENSOR_FAILURE")
        if obstacle_too_close:
            return SafetyStatus(False, False, True, True, d_stop, sensor_confidence, clutter_level, "OBSTACLE_CLOSE")

        return SafetyStatus(True, False, True, False, d_stop, sensor_confidence, clutter_level, "OK")

    def filter_command(self, v_cmd: float, w_cmd: float, status: SafetyStatus) -> tuple[float, float]:
        """Override motion commands if safety is violated."""
        if status.e_stop_active or not status.sensor_healthy:
            return 0.0, 0.0
        if status.obstacle_too_close and v_cmd > 0.0:
            # Allow turning in place or backing up, but block forward motion
            return 0.0, w_cmd
        return v_cmd, w_cmd
