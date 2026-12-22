"""Phase 7 tests: Headless scenario runner smoke test."""
from warehouse_robot.scenarios.runner import run_single_trial


def test_headless_scenarios_smoke():
    r_empty = run_single_trial("empty_aisle", seed=1)
    assert r_empty.collisions == 0

    r_fail = run_single_trial("sensor_failure", seed=1)
    assert r_fail.safe_stopped
    assert r_fail.success
