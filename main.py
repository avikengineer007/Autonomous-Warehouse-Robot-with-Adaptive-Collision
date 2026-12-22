"""CLI entry point for UI simulation and headless benchmark."""
from __future__ import annotations

import argparse
import numpy as np

from warehouse_robot.config import load_config
from warehouse_robot.sim.world import WarehouseWorld
from warehouse_robot.sim.kinematics import DifferentialDriveKinematics, RobotState
from warehouse_robot.sim.motors import SimulatedMotorDriver
from warehouse_robot.sensors.sim_sensors import SimulatedSensorSuite
from warehouse_robot.controller import RobotController
from warehouse_robot.ui.visualizer import WarehouseVisualizer
from warehouse_robot.scenarios.runner import run_benchmark


def run_ui() -> None:
    cfg = load_config()
    world = WarehouseWorld("config/maps/warehouse_default.yaml")
    dt = float(cfg["sim"]["dt"])
    radius = float(cfg["robot"]["radius"])

    def create_sim():
        sx, sy = world.charging_docks[0]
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
            world, driver, cfg["robot"]["wheel_base"], cfg["robot"]["wheel_radius"], cfg["sensors"], np.random.default_rng(42)
        )
        ctrl = RobotController(world.static_grid, world.resolution, (sx, sy, 0.0), cfg, sensors, driver)
        ctrl.tasks.assign_delivery(world.pickup_points[0], world.drop_zones[0], world.charging_docks[0])
        return RobotState(x=sx, y=sy, theta=0.0), kin, driver, sensors, ctrl

    state, kin, driver, sensors, ctrl = create_sim()
    vis = WarehouseVisualizer(world)
    paused = False

    def toggle_pause():
        nonlocal paused
        paused = not paused

    def reset_sim():
        nonlocal state, kin, driver, sensors, ctrl
        world.clear_dynamic()
        state, kin, driver, sensors, ctrl = create_sim()

    def toggle_estop():
        ctrl.safety.manual_estop = not ctrl.safety.manual_estop

    t = 0.0
    running = True
    while running:
        running = vis.handle_events(toggle_pause, reset_sim, toggle_estop)
        if not paused:
            sensors.set_true_state(state)
            status = ctrl.step(t, dt)
            w_l, w_r = driver.step(dt)
            v_t, w_t = ctrl.motor_ctrl.wheels_to_twist(w_l, w_r)
            state = kin.step(state, v_t, w_t, dt)
            world.step(dt)
            t += dt
            s_dist = status.stopping_distance
        else:
            s_dist = ctrl.last_safety.stopping_distance if ctrl.last_safety else 0.3

        vis.render(
            robot=state,
            robot_radius=radius,
            state_name=ctrl.tasks.state.name,
            battery=ctrl.tasks.battery,
            safety_dist=s_dist,
            lidar_points=ctrl.last_lidar_points,
            path=ctrl.path,
            paused=paused,
            fps=int(cfg["sim"]["render_fps"]),
        )
    vis.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous Warehouse Robot Simulation")
    parser.add_argument("--headless", action="store_true", help="Run headless seeded benchmark")
    parser.add_argument("--trials", type=int, default=100, help="Trials per scenario in headless mode")
    args = parser.parse_args()

    if args.headless:
        summary = run_benchmark(num_trials=args.trials)
        print(f"\n=== Headless Benchmark ({args.trials} trials/scenario) ===")
        for sc, m in summary.items():
            print(
                f"{sc:18s} | success={m['success_rate_pct']:5.1f}% | "
                f"collisions={m['total_collisions']:3d} | "
                f"avg_time={m['avg_delivery_time_s']:5.2f}s | "
                f"avg_len={m['avg_path_length_m']:5.2f}m | "
                f"min_clr={m['min_clearance_m']:5.3f}m"
            )
    else:
        run_ui()


if __name__ == "__main__":
    main()
