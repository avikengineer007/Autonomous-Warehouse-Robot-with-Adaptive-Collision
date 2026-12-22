"""Unified robot controller using only sensor data and the known static map."""
from __future__ import annotations

import math
import numpy as np

from warehouse_robot.interfaces.hardware import MotorDriver, SensorSuite
from warehouse_robot.estimation.pose_estimator import PoseEstimator
from warehouse_robot.planning.astar import AStarPlanner
from warehouse_robot.planning.dwa import DWAPlanner
from warehouse_robot.safety.safety_layer import SafetyLayer, SafetyStatus
from warehouse_robot.control.motor_control import MotorController
from warehouse_robot.tasks.state_machine import TaskStateMachine, RobotTaskState


class RobotController:
    """High-level autonomy stack: estimation, planning, DWA, safety, and motor PID."""

    def __init__(
        self,
        static_grid: np.ndarray,
        resolution: float,
        start_pose: tuple[float, float, float],
        cfg: dict,
        sensors: SensorSuite,
        motor_driver: MotorDriver,
    ) -> None:
        self.cfg = cfg
        self.sensors = sensors
        self.estimator = PoseEstimator(
            x=start_pose[0],
            y=start_pose[1],
            theta=start_pose[2],
            wheel_base=cfg["robot"]["wheel_base"],
            wheel_radius=cfg["robot"]["wheel_radius"],
        )
        self.planner = AStarPlanner(
            static_grid=static_grid,
            resolution=resolution,
            inflation_radius=cfg["planning"]["inflation_radius"],
        )
        self.dwa = DWAPlanner(cfg["robot"], cfg["planning"]["dwa"])
        self.safety = SafetyLayer(cfg["robot"], cfg["safety"])
        self.motor_ctrl = MotorController(
            driver=motor_driver,
            wheel_base=cfg["robot"]["wheel_base"],
            wheel_radius=cfg["robot"]["wheel_radius"],
            pid_params=cfg["motor"]["pid"],
        )
        self.tasks = TaskStateMachine(cfg["tasks"])

        self.path: list[tuple[float, float]] = []
        self._wp_idx = 0
        self._last_replan_t = -10.0
        self.last_safety: SafetyStatus | None = None
        self.last_lidar_points: list[tuple[float, float]] = []

    def step(self, now: float, dt: float) -> SafetyStatus:
        lidar = self.sensors.read_lidar(now)
        us = self.sensors.read_ultrasonic(now)
        enc = self.sensors.read_encoders(now)
        imu = self.sensors.read_imu(now)
        marker = self.sensors.read_floor_marker(now)

        pose = self.estimator.update(enc, imu, marker, dt)
        status = self.safety.evaluate(now, pose.v, lidar, us, enc, imu)
        self.last_safety = status

        # Convert valid lidar hits to world points for DWA and replanning
        obs_pts: list[tuple[float, float]] = []
        if lidar.valid:
            max_r = self.cfg["sensors"]["lidar"]["max_range"]
            for ang, rng in zip(lidar.angles, lidar.ranges):
                if rng < max_r - 0.05:
                    wx = pose.x + rng * math.cos(pose.theta + ang)
                    wy = pose.y + rng * math.sin(pose.theta + ang)
                    obs_pts.append((wx, wy))
        self.last_lidar_points = obs_pts
        obs_arr = np.array(obs_pts, dtype=float) if obs_pts else np.empty((0, 2), dtype=float)

        state = self.tasks.step(
            pos=(pose.x, pose.y),
            dt=dt,
            e_stop=status.e_stop_active,
            obstacle_close=status.obstacle_too_close,
            goal_tolerance=self.cfg["planning"]["waypoint_tolerance"] + 0.10,
        )

        v_cmd, w_cmd = 0.0, 0.0
        if state in (RobotTaskState.IDLE, RobotTaskState.LOADING, RobotTaskState.E_STOP):
            v_cmd, w_cmd = 0.0, 0.0
        elif state == RobotTaskState.RECOVERY:
            # Rotate in place to clear local minima, then replan
            v_cmd, w_cmd = 0.0, 0.8
            self.path = []
        else:
            goal = self.tasks.current_goal()
            if goal is not None:
                # Replan if no path, blocked, or periodic interval
                if obs_pts:
                    near_pts = [p for p in obs_pts if math.hypot(p[0] - pose.x, p[1] - pose.y) < 2.5]
                    if near_pts:
                        self.planner.mark_dynamic_points(near_pts)

                need_replan = (
                    not self.path
                    or self.planner.is_path_blocked(self.path[self._wp_idx :])
                    or (now - self._last_replan_t >= self.cfg["planning"]["replan_interval"] and status.obstacle_too_close)
                )
                if need_replan:
                    self.path = self.planner.plan((pose.x, pose.y), goal)
                    self._wp_idx = 0
                    self._last_replan_t = now

                if self.path:
                    while self._wp_idx < len(self.path) - 1:
                        wx, wy = self.path[self._wp_idx]
                        if math.hypot(wx - pose.x, wy - pose.y) <= self.cfg["planning"]["waypoint_tolerance"]:
                            self._wp_idx += 1
                        else:
                            break
                    target = self.path[self._wp_idx]
                    # Adaptive speed cap based on clutter & sensor confidence
                    v_cap = self.cfg["robot"]["max_linear_speed"] * max(
                        0.35, status.sensor_confidence * (1.0 - 0.5 * status.clutter_level)
                    )
                    v_cmd, w_cmd = self.dwa.compute_velocity(
                        pose=pose,
                        goal=target,
                        obstacle_points=obs_arr,
                        dt=dt,
                        max_allowed_v=v_cap,
                        safety_margin=status.stopping_distance * 0.4,
                    )

        v_safe, w_safe = self.safety.filter_command(v_cmd, w_cmd, status)
        self.motor_ctrl.update(v_safe, w_safe, dt)
        self.tasks.update_battery(abs(v_safe) > 0.02 or abs(w_safe) > 0.05, dt)
        return status
