"""Phase 1 tests: World loading, kinematics limits, and collision detection."""
import math
from warehouse_robot.sim.world import WarehouseWorld, MovingObstacle
from warehouse_robot.sim.kinematics import DifferentialDriveKinematics, RobotState


def test_world_loads_zones():
    world = WarehouseWorld("config/maps/warehouse_default.yaml")
    assert world.width == 40
    assert world.height == 28
    assert len(world.pickup_points) >= 1
    assert len(world.drop_zones) >= 1
    assert len(world.charging_docks) >= 1
    assert len(world.floor_markers) >= 1


def test_kinematics_respects_speed_and_accel_limits():
    kin = DifferentialDriveKinematics(
        max_linear_speed=1.0,
        max_angular_speed=2.0,
        max_linear_accel=1.0,
        max_linear_decel=2.0,
        max_angular_accel=2.0,
    )
    state = RobotState(x=1.0, y=1.0, theta=0.0, v=0.0, w=0.0)
    # Request 5.0 m/s over 0.1s -> should be limited to 0.1 m/s
    next_state = kin.step(state, v_target=5.0, w_target=10.0, dt=0.1)
    assert math.isclose(next_state.v, 0.1, rel_tol=1e-6)
    assert math.isclose(next_state.w, 0.2, rel_tol=1e-6)
    assert next_state.x > state.x


def test_collision_detection_static_and_dynamic():
    world = WarehouseWorld("config/maps/warehouse_default.yaml")
    # Wall at (0, 0)
    assert world.check_collision(0.1, 0.1, 0.25)
    # Free aisle near (1.25, 1.25)
    assert not world.check_collision(1.25, 1.25, 0.25)
    world.add_unmapped_obstacle(1.25, 1.25, 0.25)
    assert world.check_collision(1.25, 1.25, 0.25)
    world.clear_dynamic()
    world.add_moving_obstacle(MovingObstacle(x=1.25, y=1.25, vx=0.0, vy=0.0, radius=0.25))
    assert world.check_collision(1.25, 1.25, 0.25)
