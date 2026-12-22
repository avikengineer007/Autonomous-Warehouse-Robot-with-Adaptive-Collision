"""Pose estimation fusing wheel encoders, IMU, and floor markers."""
from __future__ import annotations

from dataclasses import dataclass
import math

from warehouse_robot.interfaces.hardware import EncoderReading, IMUReading, FloorMarkerReading
from warehouse_robot.sim.kinematics import normalize_angle


@dataclass
class EstimatedPose:
    x: float
    y: float
    theta: float
    v: float = 0.0
    w: float = 0.0


class PoseEstimator:
    """Dead-reckoning odometry + IMU yaw fusion + floor-marker drift correction."""

    def __init__(
        self,
        x: float,
        y: float,
        theta: float,
        wheel_base: float = 0.40,
        wheel_radius: float = 0.06,
        imu_weight: float = 0.7,
        marker_gain: float = 0.85,
    ) -> None:
        self.pose = EstimatedPose(x=x, y=y, theta=theta)
        self.wheel_base = wheel_base
        self.wheel_radius = wheel_radius
        self.imu_weight = imu_weight
        self.marker_gain = marker_gain

    def reset(self, x: float, y: float, theta: float) -> None:
        self.pose = EstimatedPose(x=x, y=y, theta=theta)

    def update(
        self,
        enc: EncoderReading,
        imu: IMUReading,
        marker: FloorMarkerReading,
        dt: float,
    ) -> EstimatedPose:
        v = self.pose.v
        w_enc = self.pose.w

        if enc.valid:
            v_l = enc.left_wheel_vel * self.wheel_radius
            v_r = enc.right_wheel_vel * self.wheel_radius
            v = 0.5 * (v_l + v_r)
            w_enc = (v_r - v_l) / self.wheel_base

        if imu.valid and enc.valid:
            w = self.imu_weight * imu.angular_vel + (1.0 - self.imu_weight) * w_enc
        elif imu.valid:
            w = imu.angular_vel
        else:
            w = w_enc

        theta_mid = self.pose.theta + 0.5 * w * dt
        self.pose.x += v * math.cos(theta_mid) * dt
        self.pose.y += v * math.sin(theta_mid) * dt
        self.pose.theta = normalize_angle(self.pose.theta + w * dt)
        self.pose.v = v
        self.pose.w = w

        # Correct odometry drift when passing over a floor marker
        if marker.detected:
            self.pose.x += self.marker_gain * (marker.x - self.pose.x)
            self.pose.y += self.marker_gain * (marker.y - self.pose.y)
            err_yaw = normalize_angle(marker.yaw - self.pose.theta)
            self.pose.theta = normalize_angle(self.pose.theta + self.marker_gain * err_yaw)

        return self.pose
