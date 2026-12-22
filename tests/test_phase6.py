"""Phase 6 tests: Task state machine, battery drain/charge, and recovery."""
from warehouse_robot.config import load_config
from warehouse_robot.tasks.state_machine import TaskStateMachine, RobotTaskState


def test_task_state_machine_lifecycle():
    cfg = load_config()
    sm = TaskStateMachine(cfg["tasks"])
    assert sm.state == RobotTaskState.IDLE

    sm.assign_delivery(pickup=(2.0, 2.0), drop=(5.0, 5.0), dock=(1.0, 1.0))
    assert sm.state == RobotTaskState.TO_PICKUP

    # Arrive at pickup
    sm.step((2.0, 2.0), dt=0.05, e_stop=False, obstacle_close=False)
    assert sm.state == RobotTaskState.LOADING

    # Finish loading
    for _ in range(35):
        sm.step((2.0, 2.0), dt=0.05, e_stop=False, obstacle_close=False)
    assert sm.state == RobotTaskState.TO_DROP

    # Arrive at drop
    sm.step((5.0, 5.0), dt=0.05, e_stop=False, obstacle_close=False)
    assert sm.state == RobotTaskState.IDLE
    assert sm.deliveries_completed == 1


def test_stuck_triggers_recovery_and_estop_overrides():
    cfg = load_config()
    sm = TaskStateMachine(cfg["tasks"])
    sm.assign_delivery(pickup=(10.0, 10.0), drop=(12.0, 12.0), dock=(1.0, 1.0))

    for _ in range(70):
        sm.step((1.0, 1.0), dt=0.05, e_stop=False, obstacle_close=False)
    assert sm.state == RobotTaskState.RECOVERY

    sm.step((1.0, 1.0), dt=0.05, e_stop=True, obstacle_close=False)
    assert sm.state == RobotTaskState.E_STOP
