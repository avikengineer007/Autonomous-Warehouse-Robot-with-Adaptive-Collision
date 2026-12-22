"""Abstract hardware interfaces for sensors and motors."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class LidarScan:
    angles: np.ndarray        # rad, relative to robot heading
    ranges: np.ndarray        # m (inf or max_range if no hit)
    valid: bool
    timestamp: float


@dataclass
class UltrasonicReading:
    angles: np.ndarray        # rad, relative to robot heading
    ranges: np.ndarray        # m
    valid: bool
    timestamp: float


@dataclass
class EncoderReading:
    left_wheel_vel: float     # rad/s
    right_wheel_vel: float    # rad/s
    valid: bool
    timestamp: float


@dataclass
class IMUReading:
    angular_vel: float        # rad/s (yaw rate)
    valid: bool
    timestamp: float


@dataclass
class FloorMarkerReading:
    detected: bool
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    timestamp: float = 0.0


class MotorDriver(ABC):
    """Abstract interface for differential-drive motor hardware/simulation."""

    @abstractmethod
    def set_wheel_commands(self, left_cmd: float, right_cmd: float) -> None:
        """Send target wheel angular velocities (rad/s) or effort."""

    @abstractmethod
    def get_wheel_velocities(self) -> tuple[float, float]:
        """Return measured (left_rad_s, right_rad_s)."""

    @abstractmethod
    def stop(self) -> None:
        """Immediately zero motor commands."""


class SensorSuite(ABC):
    """Abstract interface for the robot's sensor suite."""

    @abstractmethod
    def read_lidar(self, timestamp: float) -> LidarScan: ...

    @abstractmethod
    def read_ultrasonic(self, timestamp: float) -> UltrasonicReading: ...

    @abstractmethod
    def read_encoders(self, timestamp: float) -> EncoderReading: ...

    @abstractmethod
    def read_imu(self, timestamp: float) -> IMUReading: ...

    @abstractmethod
    def read_floor_marker(self, timestamp: float) -> FloorMarkerReading: ...
