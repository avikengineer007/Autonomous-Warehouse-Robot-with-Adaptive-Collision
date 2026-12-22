"""Simulated 2D lidar, ultrasonic, wheel encoders, IMU, and floor markers."""
from __future__ import annotations

import math
import numpy as np

from warehouse_robot.interfaces.hardware import (
    SensorSuite,
    LidarScan,
    UltrasonicReading,
    EncoderReading,
    IMUReading,
    FloorMarkerReading,
)
from warehouse_robot.sim.world import WarehouseWorld
from warehouse_robot.sim.kinematics import RobotState, normalize_angle
from warehouse_robot.sim.motors import SimulatedMotorDriver


class SimulatedSensorSuite(SensorSuite):
    """Simulates all robot sensors with configurable Gaussian noise and dropouts."""

    def __init__(
        self,
        world: WarehouseWorld,
        motor_driver: SimulatedMotorDriver,
        wheel_base: float,
        wheel_radius: float,
        sensor_cfg: dict,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.world = world
        self.motor_driver = motor_driver
        self.wheel_base = wheel_base
        self.wheel_radius = wheel_radius
        self.cfg = sensor_cfg
        self.rng = rng if rng is not None else np.random.default_rng()

        self._true_state = RobotState(x=0.0, y=0.0, theta=0.0)
        self.force_lidar_fail = False
        self.force_ultrasonic_fail = False
        self.force_encoder_fail = False
        self.force_imu_fail = False

        lidar_cfg = sensor_cfg["lidar"]
        fov = math.radians(lidar_cfg["fov_deg"])
        self.lidar_angles = np.linspace(-0.5 * fov, 0.5 * fov, int(lidar_cfg["num_rays"]))

        us_cfg = sensor_cfg["ultrasonic"]
        self.us_angles = np.radians(np.array(us_cfg["angles_deg"], dtype=float))

    def set_true_state(self, state: RobotState) -> None:
        """Called ONLY by the simulator loop, never by the controller."""
        self._true_state = state

    def _raycast(self, angle_world: float, max_range: float, min_range: float) -> float:
        """Raymarch against static grid, unmapped, and moving obstacles."""
        step = 0.05
        x0, y0 = self._true_state.x, self._true_state.y
        cos_a = math.cos(angle_world)
        sin_a = math.sin(angle_world)

        dist = min_range
        while dist <= max_range:
            px = x0 + dist * cos_a
            py = y0 + dist * sin_a
            if px < 0 or px >= self.world.world_width or py < 0 or py >= self.world.world_height:
                return dist
            r, c = self.world.world_to_grid(px, py)
            if self.world.in_bounds(r, c) and self.world.static_grid[r, c] == 1:
                return dist
            for obs in self.world.unmapped_obstacles:
                if math.hypot(px - obs.x, py - obs.y) <= obs.radius:
                    return dist
            for obs in self.world.moving_obstacles:
                if math.hypot(px - obs.x, py - obs.y) <= obs.radius:
                    return dist
            dist += step
        return max_range

    def read_lidar(self, timestamp: float) -> LidarScan:
        cfg = self.cfg["lidar"]
        if self.force_lidar_fail or self.rng.random() < cfg["dropout_prob"]:
            return LidarScan(
                angles=self.lidar_angles.copy(),
                ranges=np.full_like(self.lidar_angles, cfg["max_range"]),
                valid=False,
                timestamp=timestamp,
            )
        ranges = np.empty_like(self.lidar_angles)
        for i, rel_a in enumerate(self.lidar_angles):
            r = self._raycast(self._true_state.theta + rel_a, cfg["max_range"], cfg["min_range"])
            r += self.rng.normal(0.0, cfg["noise_std"])
            ranges[i] = float(np.clip(r, cfg["min_range"], cfg["max_range"]))
        return LidarScan(angles=self.lidar_angles.copy(), ranges=ranges, valid=True, timestamp=timestamp)

    def read_ultrasonic(self, timestamp: float) -> UltrasonicReading:
        cfg = self.cfg["ultrasonic"]
        if self.force_ultrasonic_fail or self.rng.random() < cfg["dropout_prob"]:
            return UltrasonicReading(
                angles=self.us_angles.copy(),
                ranges=np.full_like(self.us_angles, cfg["max_range"]),
                valid=False,
                timestamp=timestamp,
            )
        ranges = np.empty_like(self.us_angles)
        for i, rel_a in enumerate(self.us_angles):
            r = self._raycast(self._true_state.theta + rel_a, cfg["max_range"], cfg["min_range"])
            r += self.rng.normal(0.0, cfg["noise_std"])
            ranges[i] = float(np.clip(r, cfg["min_range"], cfg["max_range"]))
        return UltrasonicReading(angles=self.us_angles.copy(), ranges=ranges, valid=True, timestamp=timestamp)

    def read_encoders(self, timestamp: float) -> EncoderReading:
        cfg = self.cfg["encoder"]
        if self.force_encoder_fail or self.rng.random() < cfg["dropout_prob"]:
            return EncoderReading(left_wheel_vel=0.0, right_wheel_vel=0.0, valid=False, timestamp=timestamp)
        w_l, w_r = self.motor_driver.get_wheel_velocities()
        w_l += float(self.rng.normal(0.0, cfg["noise_std"]))
        w_r += float(self.rng.normal(0.0, cfg["noise_std"]))
        return EncoderReading(left_wheel_vel=w_l, right_wheel_vel=w_r, valid=True, timestamp=timestamp)

    def read_imu(self, timestamp: float) -> IMUReading:
        cfg = self.cfg["imu"]
        if self.force_imu_fail or self.rng.random() < cfg["dropout_prob"]:
            return IMUReading(angular_vel=0.0, valid=False, timestamp=timestamp)
        w_true = self._true_state.w
        w_meas = w_true + cfg["gyro_bias"] + float(self.rng.normal(0.0, cfg["gyro_noise_std"]))
        return IMUReading(angular_vel=w_meas, valid=True, timestamp=timestamp)

    def read_floor_marker(self, timestamp: float) -> FloorMarkerReading:
        cfg = self.cfg["floor_marker"]
        rad = cfg["detection_radius"]
        for mx, my, myaw in self.world.floor_markers:
            if math.hypot(self._true_state.x - mx, self._true_state.y - my) <= rad:
                # Marker gives absolute position of robot relative to marker
                x_meas = self._true_state.x + float(self.rng.normal(0.0, cfg["pos_noise_std"]))
                y_meas = self._true_state.y + float(self.rng.normal(0.0, cfg["pos_noise_std"]))
                yaw_meas = normalize_angle(self._true_state.theta + float(self.rng.normal(0.0, cfg["yaw_noise_std"])))
                return FloorMarkerReading(detected=True, x=x_meas, y=y_meas, yaw=yaw_meas, timestamp=timestamp)
        return FloorMarkerReading(detected=False, timestamp=timestamp)
