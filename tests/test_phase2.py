"""Phase 2 tests: Motor lag, mismatch compensation via PID, and anti-windup."""
import math
from warehouse_robot.sim.motors import SimulatedMotorDriver
from warehouse_robot.control.motor_control import MotorController, WheelPID


def test_pid_compensates_motor_mismatch():
    driver = SimulatedMotorDriver(time_constant=0.08, left_gain=1.0, right_gain=0.90)
    ctrl = MotorController(driver, wheel_base=0.40, wheel_radius=0.06)

    for _ in range(80):
        ctrl.update(v_cmd=0.8, w_cmd=0.0, dt=0.05)
        driver.step(0.05)

    w_l, w_r = driver.get_wheel_velocities()
    v_meas, w_meas = ctrl.wheels_to_twist(w_l, w_r)
    assert math.isclose(v_meas, 0.8, abs_tol=0.02)
    assert math.isclose(w_meas, 0.0, abs_tol=0.02)


def test_pid_anti_windup_clamps_integral():
    pid = WheelPID(kp=1.0, ki=2.0, kd=0.0, integral_limit=3.0, output_limit=10.0)
    for _ in range(100):
        out = pid.update(target=100.0, measured=0.0, dt=0.1)
    assert out == 10.0
    assert pid._integral <= 3.0
