"""Headless seeded scenario runner and acceptance metrics reporter."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from warehouse_robot.config import load_config
from warehouse_robot.sim.world import WarehouseWorld, MovingObstacle
from warehouse_robot.sim.kinematics import DifferentialDriveKinematics, RobotState
from warehouse_robot.sim.motors import SimulatedMotorDriver
from warehouse_robot.sensors.sim_sensors import SimulatedSensorSuite
from warehouse_robot.controller import RobotController
from warehouse_robot.tasks.state_machine import RobotTaskState


@dataclass
class TrialResult:
    success: bool
    collisions: int
    delivery_time: float
    path_length: float
    min_clearance: float
    safe_stopped: bool = False


def run_single_trial(scenario: str, seed: int, cfg: dict | None = None, max_time: float = 60.0) -> TrialResult:
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    world = WarehouseWorld("config/maps/warehouse_default.yaml")
    dt = float(cfg["sim"]["dt"])
    radius = float(cfg["robot"]["radius"])

    # Configure scenario
    start_x, start_y = world.charging_docks[0]
    pickup = world.pickup_points[0]
    drop = world.drop_zones[0]

    if scenario == "empty_aisle":
        pass
    elif scenario == "blocked_aisle":
        # Place an unmapped obstacle in the upper corridor
        world.add_unmapped_obstacle(5.25, 2.75, radius=0.25)
    elif scenario == "crossing_worker":
        # Worker patrolling across a central aisle
        world.add_moving_obstacle(
            MovingObstacle(
                x=6.25, y=5.25, vx=0.0, vy=0.5, radius=0.25,
                waypoints=[(6.25, 4.25), (6.25, 6.75)], speed=0.55,
            )
        )
    elif scenario == "narrow_passage":
        # Two unmapped obstacles forming a 0.9m gate
        world.add_unmapped_obstacle(4.25, 1.0, radius=0.22)
        world.add_unmapped_obstacle(4.25, 2.2, radius=0.22)
    elif scenario == "sensor_failure":
        pass
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    kin = DifferentialDriveKinematics(
        max_linear_speed=cfg["robot"]["max_linear_speed"],
        max_angular_speed=cfg["robot"]["max_angular_speed"],
        max_linear_accel=cfg["robot"]["max_linear_accel"],
        max_linear_decel=cfg["robot"]["max_linear_decel"],
        max_angular_accel=cfg["robot"]["max_angular_accel"],
    )
    driver = SimulatedMotorDriver(
        time_constant=cfg["motor"]["time_constant"],
        left_gain=cfg["motor"]["left_gain"],
        right_gain=cfg["motor"]["right_gain"],
        max_wheel_speed=cfg["motor"]["max_wheel_speed"],
    )
    sensors = SimulatedSensorSuite(
        world=world,
        motor_driver=driver,
        wheel_base=cfg["robot"]["wheel_base"],
        wheel_radius=cfg["robot"]["wheel_radius"],
        sensor_cfg=cfg["sensors"],
        rng=rng,
    )
    ctrl = RobotController(
        static_grid=world.static_grid,
        resolution=world.resolution,
        start_pose=(start_x, start_y, 0.0),
        cfg=cfg,
        sensors=sensors,
        motor_driver=driver,
    )
    ctrl.tasks.assign_delivery(pickup=pickup, drop=drop, dock=(start_x, start_y))

    state = RobotState(x=start_x, y=start_y, theta=0.0, v=0.0, w=0.0)
    collisions = 0
    in_collision = False
    path_length = 0.0
    min_clearance = float("inf")
    safe_stopped = False

    steps = int(max_time / dt)
    for step_idx in range(steps):
        now = step_idx * dt
        if scenario == "sensor_failure" and now >= 2.0:
            sensors.force_lidar_fail = True
            sensors.force_encoder_fail = True

        sensors.set_true_state(state)
        safety_status = ctrl.step(now, dt)

        w_l, w_r = driver.step(dt)
        v_target, w_target = ctrl.motor_ctrl.wheels_to_twist(w_l, w_r)
        next_state = kin.step(state, v_target, w_target, dt)
        path_length += math.hypot(next_state.x - state.x, next_state.y - state.y)
        state = next_state
        world.step(dt)

        clr = world.min_clearance(state.x, state.y, radius)
        if clr < min_clearance:
            min_clearance = clr

        collided_now = world.check_collision(state.x, state.y, radius)
        if collided_now and not in_collision:
            collisions += 1
        in_collision = collided_now

        if scenario == "sensor_failure" and now >= 2.5:
            if not safety_status.sensor_healthy and abs(state.v) < 0.02 and abs(state.w) < 0.02:
                safe_stopped = True
                return TrialResult(
                    success=True,
                    collisions=collisions,
                    delivery_time=now,
                    path_length=path_length,
                    min_clearance=min_clearance,
                    safe_stopped=True,
                )

        if ctrl.tasks.deliveries_completed >= 1 and ctrl.tasks.state == RobotTaskState.IDLE:
            return TrialResult(
                success=(collisions == 0),
                collisions=collisions,
                delivery_time=now,
                path_length=path_length,
                min_clearance=min_clearance,
            )

    return TrialResult(
        success=False,
        collisions=collisions,
        delivery_time=max_time,
        path_length=path_length,
        min_clearance=min_clearance,
        safe_stopped=safe_stopped,
    )


def run_benchmark(num_trials: int = 100) -> dict[str, dict]:
    cfg = load_config()
    scenarios = ["empty_aisle", "blocked_aisle", "crossing_worker", "narrow_passage", "sensor_failure"]
    summary: dict[str, dict] = {}

    for sc in scenarios:
        results = [run_single_trial(sc, seed=1000 + i, cfg=cfg) for i in range(num_trials)]
        success_rate = 100.0 * sum(1 for r in results if r.success) / num_trials
        total_collisions = sum(r.collisions for r in results)
        avg_time = float(np.mean([r.delivery_time for r in results]))
        avg_len = float(np.mean([r.path_length for r in results]))
        min_clr = float(np.min([r.min_clearance for r in results]))
        summary[sc] = {
            "trials": num_trials,
            "success_rate_pct": success_rate,
            "total_collisions": total_collisions,
            "avg_delivery_time_s": avg_time,
            "avg_path_length_m": avg_len,
            "min_clearance_m": min_clr,
        }
    return summary
