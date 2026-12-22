"""Dynamic Window Approach (DWA) local collision avoidance planner."""
from __future__ import annotations

import math
import numpy as np

from warehouse_robot.estimation.pose_estimator import EstimatedPose
from warehouse_robot.sim.kinematics import normalize_angle


class DWAPlanner:
    """Samples (v, w) in the dynamic window and scores trajectories."""

    def __init__(self, robot_cfg: dict, dwa_cfg: dict) -> None:
        self.max_v = float(robot_cfg["max_linear_speed"])
        self.max_w = float(robot_cfg["max_angular_speed"])
        self.max_a = float(robot_cfg["max_linear_accel"])
        self.max_d = float(robot_cfg["max_linear_decel"])
        self.max_alpha = float(robot_cfg["max_angular_accel"])
        self.robot_radius = float(robot_cfg["radius"])

        self.sim_time = float(dwa_cfg["sim_time"])
        self.sim_dt = float(dwa_cfg["sim_dt"])
        self.v_samples = int(dwa_cfg["v_samples"])
        self.w_samples = int(dwa_cfg["w_samples"])
        self.heading_weight = float(dwa_cfg["heading_weight"])
        self.clearance_weight = float(dwa_cfg["clearance_weight"])
        self.velocity_weight = float(dwa_cfg["velocity_weight"])

    def compute_velocity(
        self,
        pose: EstimatedPose,
        goal: tuple[float, float],
        obstacle_points: np.ndarray,
        dt: float,
        max_allowed_v: float | None = None,
        safety_margin: float = 0.18,
    ) -> tuple[float, float]:
        """Return best (v, w) toward goal avoiding obstacle_points (N, 2)."""
        v_cap = self.max_v if max_allowed_v is None else min(self.max_v, max_allowed_v)

        v_min = max(0.0, pose.v - self.max_d * dt)
        v_max = min(v_cap, pose.v + self.max_a * dt)
        if v_min > v_max:
            v_min = 0.0

        w_min = max(-self.max_w, pose.w - self.max_alpha * dt)
        w_max = min(self.max_w, pose.w + self.max_alpha * dt)

        vs = np.linspace(v_min, v_max, self.v_samples)
        ws = np.linspace(w_min, w_max, self.w_samples)

        best_score = -float("inf")
        best_v, best_w = 0.0, 0.0
        steps = max(1, int(self.sim_time / self.sim_dt))

        for v in vs:
            for w in ws:
                x, y, th = pose.x, pose.y, pose.theta
                min_dist = float("inf")
                collision = False

                for _ in range(steps):
                    th = normalize_angle(th + w * self.sim_dt)
                    x += v * math.cos(th) * self.sim_dt
                    y += v * math.sin(th) * self.sim_dt
                    if len(obstacle_points) > 0:
                        dists = np.hypot(obstacle_points[:, 0] - x, obstacle_points[:, 1] - y) - self.robot_radius
                        d = float(np.min(dists))
                        if d < min_dist:
                            min_dist = d
                        if d < safety_margin * 0.6:
                            collision = True
                            break

                if collision:
                    continue

                goal_angle = math.atan2(goal[1] - y, goal[0] - x)
                heading_err = abs(normalize_angle(goal_angle - th))
                heading_score = (math.pi - heading_err) / math.pi

                clearance_score = min(min_dist, 1.5) / 1.5 if min_dist < float("inf") else 1.0
                vel_score = v / max(self.max_v, 1e-6)

                score = (
                    self.heading_weight * heading_score
                    + self.clearance_weight * clearance_score
                    + self.velocity_weight * vel_score
                )
                if score > best_score:
                    best_score = score
                    best_v, best_w = float(v), float(w)

        if best_score == -float("inf"):
            # No collision-free forward trajectory: rotate in place toward goal
            goal_angle = math.atan2(goal[1] - pose.y, goal[0] - pose.x)
            err = normalize_angle(goal_angle - pose.theta)
            return 0.0, float(np.clip(1.5 * err, -self.max_w, self.max_w))

        return best_v, best_w
