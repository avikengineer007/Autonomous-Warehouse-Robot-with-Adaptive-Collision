"""Phase 5 tests: Stopping distance, sensor-failure safe stop, and DWA avoidance."""
import math
import numpy as np

from warehouse_robot.config import load_config
from warehouse_robot.interfaces.hardware import LidarScan, UltrasonicReading, EncoderReading, IMUReading
from warehouse_robot.safety.safety_layer import SafetyLayer
from warehouse_robot.planning.dwa import DWAPlanner
from warehouse_robot.estimation.pose_estimator import EstimatedPose


def test_stopping_distance_formula():
    cfg = load_config()
    safety = SafetyLayer(cfg["robot"], cfg["safety"])
    v = 1.0
    d = safety.compute_stopping_distance(v, clutter_level=0.0, sensor_confidence=1.0)
    expected = v * cfg["safety"]["latency"] + (v ** 2) / (2.0 * cfg["robot"]["max_linear_decel"]) + cfg["safety"]["base_margin"]
    assert math.isclose(d, expected, rel_tol=1e-6)


def test_sensor_failure_triggers_safe_stop():
    cfg = load_config()
    safety = SafetyLayer(cfg["robot"], cfg["safety"])
    angles = np.linspace(-1.0, 1.0, 10)
    lidar_bad = LidarScan(angles=angles, ranges=np.full(10, 6.0), valid=False, timestamp=1.0)
    us_bad = UltrasonicReading(angles=np.array([0.0]), ranges=np.array([1.5]), valid=False, timestamp=1.0)
    enc_bad = EncoderReading(0.0, 0.0, valid=False, timestamp=1.0)
    imu_bad = IMUReading(0.0, valid=False, timestamp=1.0)

    status = safety.evaluate(now=1.0, v_curr=0.5, lidar=lidar_bad, us=us_bad, enc=enc_bad, imu=imu_bad)
    assert not status.sensor_healthy
    assert not status.safe_to_move
    v_out, w_out = safety.filter_command(0.8, 0.5, status)
    assert v_out == 0.0 and w_out == 0.0


def test_dwa_avoids_obstacle_in_front():
    cfg = load_config()
    dwa = DWAPlanner(cfg["robot"], cfg["planning"]["dwa"])
    pose = EstimatedPose(x=0.0, y=0.0, theta=0.0, v=0.5, w=0.0)
    obs = np.array([[0.8, 0.0]])
    v, w = dwa.compute_velocity(pose, goal=(3.0, 0.0), obstacle_points=obs, dt=0.05)
    # Should either turn away (w != 0) or slow down
    assert abs(w) > 0.05 or v < 0.5
