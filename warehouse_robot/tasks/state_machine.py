"""Task state machine, battery model, and stuck-robot recovery."""
from __future__ import annotations

from enum import Enum, auto
import math


class RobotTaskState(Enum):
    IDLE = auto()
    TO_PICKUP = auto()
    LOADING = auto()
    TO_DROP = auto()
    AVOIDING = auto()
    RECOVERY = auto()
    CHARGING = auto()
    E_STOP = auto()


class TaskStateMachine:
    """Manages delivery tasks, battery level, and recovery behavior."""

    def __init__(self, tasks_cfg: dict) -> None:
        self.loading_duration = float(tasks_cfg["loading_duration"])
        self.battery_capacity = float(tasks_cfg["battery_capacity"])
        self.drain_idle = float(tasks_cfg["drain_idle_per_s"])
        self.drain_move = float(tasks_cfg["drain_move_per_s"])
        self.charge_rate = float(tasks_cfg["charge_rate_per_s"])
        self.low_battery = float(tasks_cfg["low_battery_threshold"])
        self.stuck_timeout = float(tasks_cfg["stuck_timeout"])
        self.recovery_duration = float(tasks_cfg["recovery_duration"])

        self.state = RobotTaskState.IDLE
        self.battery = self.battery_capacity
        self.pickup_goal: tuple[float, float] | None = None
        self.drop_goal: tuple[float, float] | None = None
        self.dock_goal: tuple[float, float] | None = None

        self._timer = 0.0
        self._last_progress_pos: tuple[float, float] | None = None
        self._stuck_timer = 0.0
        self._pre_avoid_state: RobotTaskState = RobotTaskState.IDLE
        self.deliveries_completed = 0

    def assign_delivery(
        self,
        pickup: tuple[float, float],
        drop: tuple[float, float],
        dock: tuple[float, float],
    ) -> None:
        self.pickup_goal = pickup
        self.drop_goal = drop
        self.dock_goal = dock
        self.state = RobotTaskState.TO_PICKUP
        self._stuck_timer = 0.0
        self._last_progress_pos = None

    def update_battery(self, is_moving: bool, dt: float) -> None:
        if self.state == RobotTaskState.CHARGING:
            self.battery = min(self.battery_capacity, self.battery + self.charge_rate * dt)
        else:
            rate = self.drain_move if is_moving else self.drain_idle
            self.battery = max(0.0, self.battery - rate * dt)

    def current_goal(self) -> tuple[float, float] | None:
        if self.state in (RobotTaskState.TO_PICKUP, RobotTaskState.AVOIDING) and self._pre_avoid_state == RobotTaskState.TO_PICKUP:
            return self.pickup_goal
        if self.state == RobotTaskState.TO_PICKUP:
            return self.pickup_goal
        if self.state == RobotTaskState.TO_DROP or (
            self.state == RobotTaskState.AVOIDING and self._pre_avoid_state == RobotTaskState.TO_DROP
        ):
            return self.drop_goal
        if self.state == RobotTaskState.CHARGING:
            return self.dock_goal
        return None

    def step(
        self,
        pos: tuple[float, float],
        dt: float,
        e_stop: bool,
        obstacle_close: bool,
        goal_tolerance: float = 0.30,
    ) -> RobotTaskState:
        if e_stop:
            self.state = RobotTaskState.E_STOP
            return self.state

        if self.state == RobotTaskState.E_STOP and not e_stop:
            self.state = RobotTaskState.IDLE
            return self.state

        if self.state == RobotTaskState.IDLE:
            if self.battery <= self.low_battery and self.dock_goal is not None:
                self.state = RobotTaskState.CHARGING
            return self.state

        if self.state == RobotTaskState.LOADING:
            self._timer += dt
            if self._timer >= self.loading_duration:
                self._timer = 0.0
                self.state = RobotTaskState.TO_DROP
                self._stuck_timer = 0.0
            return self.state

        if self.state == RobotTaskState.RECOVERY:
            self._timer += dt
            if self._timer >= self.recovery_duration:
                self._timer = 0.0
                self._stuck_timer = 0.0
                self.state = self._pre_avoid_state if self._pre_avoid_state != RobotTaskState.IDLE else RobotTaskState.TO_PICKUP
            return self.state

        if self.state == RobotTaskState.CHARGING:
            if self.battery >= self.battery_capacity - 1.0:
                self.state = RobotTaskState.IDLE
            return self.state

        # Navigation states: TO_PICKUP, TO_DROP, AVOIDING
        goal = self.current_goal()
        if goal is not None and math.hypot(pos[0] - goal[0], pos[1] - goal[1]) <= goal_tolerance:
            if self.state in (RobotTaskState.TO_PICKUP, RobotTaskState.AVOIDING) and goal == self.pickup_goal:
                self.state = RobotTaskState.LOADING
                self._timer = 0.0
                self._stuck_timer = 0.0
                return self.state
            if self.state in (RobotTaskState.TO_DROP, RobotTaskState.AVOIDING) and goal == self.drop_goal:
                self.deliveries_completed += 1
                self.state = RobotTaskState.IDLE
                self._stuck_timer = 0.0
                return self.state

        if obstacle_close and self.state in (RobotTaskState.TO_PICKUP, RobotTaskState.TO_DROP):
            self._pre_avoid_state = self.state
            self.state = RobotTaskState.AVOIDING
        elif not obstacle_close and self.state == RobotTaskState.AVOIDING:
            self.state = self._pre_avoid_state

        # Stuck detection
        if self._last_progress_pos is None:
            self._last_progress_pos = pos
        elif math.hypot(pos[0] - self._last_progress_pos[0], pos[1] - self._last_progress_pos[1]) > 0.12:
            self._last_progress_pos = pos
            self._stuck_timer = 0.0
        else:
            self._stuck_timer += dt
            if self._stuck_timer >= self.stuck_timeout:
                if self.state in (RobotTaskState.TO_PICKUP, RobotTaskState.TO_DROP):
                    self._pre_avoid_state = self.state
                self.state = RobotTaskState.RECOVERY
                self._timer = 0.0
                self._stuck_timer = 0.0

        return self.state
