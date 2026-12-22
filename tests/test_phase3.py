"""Phase 3 tests: Simulated sensors, dropouts, and floor-marker drift correction."""
import math
import numpy as np

from warehouse_robot.config import load_config
from warehouse_robot.sim.world import WarehouseWorld
from warehouse_robot.sim.motors import SimulatedMotorDriver
from warehouse_robot.sim.kinematics import RobotState
from warehouse_robot.sensors.sim_sensors import SimulatedSensorSuite
from warehouse_robot.estimation.pose_estimator import PoseEstimator


def test_sensors_and_floor_marker_correction():
    cfg = load_config()
    world = WarehouseWorld("config/maps/warehouse_default.yaml")
    driver = SimulatedMotorDriver()
    sensors = SimulatedSensorSuite(
        world,
        driver,
        wheel_base=cfg["robot"]["wheel_base"],
        wheel_radius=cfg["robot"]["wheel_radius"],
        sensor_cfg=cfg["sensors"],
        rng=np.random.default_rng(42),
    )

    # Place robot on the first floor marker
    mx, my, myaw = world.floor_markers[0]
    true_state = RobotState(x=mx, y=my, theta=myaw, v=0.0, w=0.0)
    sensors.set_true_state(true_state)

    lidar = sensors.read_lidar(0.0)
    us = sensors.read_ultrasonic(0.0)
    assert lidar.valid and len(lidar.ranges) == cfg["sensors"]["lidar"]["num_rays"]
    assert us.valid and len(us.ranges) == len(cfg["sensors"]["ultrasonic"]["angles_deg"])

    # Deliberately introduce 0.5m drift in estimator, then update with floor marker
    est = PoseEstimator(x=mx + 0.5, y=my - 0.5, theta=myaw + 0.4)
    enc = sensors.read_encoders(0.0)
    imu = sensors.read_imu(0.0)
    marker = sensors.read_floor_marker(0.0)
    assert marker.detected

    pose = est.update(enc, imu, marker, dt=0.05)
    assert math.hypot(pose.x - mx, pose.y - my) < 0.15
