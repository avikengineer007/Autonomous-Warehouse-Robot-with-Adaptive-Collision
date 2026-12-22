"""Phase 4 tests: A* planning, obstacle inflation, and dynamic replanning."""
from warehouse_robot.sim.world import WarehouseWorld
from warehouse_robot.planning.astar import AStarPlanner


def test_astar_finds_path_and_replans_when_blocked():
    world = WarehouseWorld("config/maps/warehouse_default.yaml")
    planner = AStarPlanner(world.static_grid, world.resolution, inflation_radius=0.30)

    start = world.charging_docks[0]
    goal = world.pickup_points[0]
    path = planner.plan(start, goal)
    assert len(path) > 2
    assert not planner.is_path_blocked(path)

    # Block a point along the path
    mid_x, mid_y = path[len(path) // 2]
    planner.mark_dynamic_points([(mid_x, mid_y)])
    assert planner.is_path_blocked(path)

    new_path = planner.plan(start, goal)
    assert len(new_path) > 2
    assert new_path != path
