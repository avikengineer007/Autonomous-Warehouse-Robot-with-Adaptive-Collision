"""2D grid warehouse world with static, unmapped, and moving obstacles."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import numpy as np
import yaml


@dataclass
class MovingObstacle:
    """A dynamic circular obstacle (worker or other cart)."""
    x: float
    y: float
    vx: float
    vy: float
    radius: float = 0.25
    kind: str = "worker"
    waypoints: list[tuple[float, float]] = field(default_factory=list)
    _wp_idx: int = 0
    speed: float = 0.6

    def step(self, dt: float, world: WarehouseWorld) -> None:
        """Advance obstacle position, patrolling waypoints or bouncing off walls."""
        if self.waypoints:
            tx, ty = self.waypoints[self._wp_idx]
            dx, dy = tx - self.x, ty - self.y
            dist = math.hypot(dx, dy)
            if dist < 0.15:
                self._wp_idx = (self._wp_idx + 1) % len(self.waypoints)
                tx, ty = self.waypoints[self._wp_idx]
                dx, dy = tx - self.x, ty - self.y
                dist = math.hypot(dx, dy)
            if dist > 1e-6:
                self.vx = self.speed * dx / dist
                self.vy = self.speed * dy / dist
            else:
                self.vx, self.vy = 0.0, 0.0

        nx = self.x + self.vx * dt
        ny = self.y + self.vy * dt
        if not world.is_static_occupied(nx, self.y, self.radius):
            self.x = nx
        else:
            self.vx = -self.vx
        if not world.is_static_occupied(self.x, ny, self.radius):
            self.y = ny
        else:
            self.vy = -self.vy


@dataclass
class UnmappedObstacle:
    """A static obstacle not present in the known static map."""
    x: float
    y: float
    radius: float = 0.25


class WarehouseWorld:
    """2D grid warehouse world loaded from YAML."""

    def __init__(self, map_path: str | Path = "config/maps/warehouse_default.yaml") -> None:
        with open(Path(map_path), "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        self.resolution: float = float(data["resolution"])
        self.width: int = int(data["width"])
        self.height: int = int(data["height"])
        self.world_width: float = self.width * self.resolution
        self.world_height: float = self.height * self.resolution

        # 1 = static wall/shelf, 0 = free
        self.static_grid: np.ndarray = np.zeros((self.height, self.width), dtype=np.uint8)
        self.pickup_points: list[tuple[float, float]] = []
        self.drop_zones: list[tuple[float, float]] = []
        self.charging_docks: list[tuple[float, float]] = []
        self.floor_markers: list[tuple[float, float, float]] = []  # (x, y, yaw)

        grid_lines: list[str] = data["grid"]
        for r, line in enumerate(grid_lines):
            for c, ch in enumerate(line):
                wx, wy = self.grid_to_world(r, c)
                if ch == "#":
                    self.static_grid[r, c] = 1
                elif ch == "P":
                    self.pickup_points.append((wx, wy))
                elif ch == "D":
                    self.drop_zones.append((wx, wy))
                elif ch == "C":
                    self.charging_docks.append((wx, wy))
                elif ch == "M":
                    self.floor_markers.append((wx, wy, 0.0))

        self.unmapped_obstacles: list[UnmappedObstacle] = []
        self.moving_obstacles: list[MovingObstacle] = []

    def grid_to_world(self, row: int, col: int) -> tuple[float, float]:
        """Convert (row, col) cell index to cell center (x, y) in meters."""
        x = (col + 0.5) * self.resolution
        y = (row + 0.5) * self.resolution
        return x, y

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Convert world (x, y) in meters to (row, col) cell index."""
        col = int(math.floor(x / self.resolution))
        row = int(math.floor(y / self.resolution))
        return row, col

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def add_unmapped_obstacle(self, x: float, y: float, radius: float = 0.25) -> None:
        self.unmapped_obstacles.append(UnmappedObstacle(x=x, y=y, radius=radius))

    def add_moving_obstacle(self, obs: MovingObstacle) -> None:
        self.moving_obstacles.append(obs)

    def clear_dynamic(self) -> None:
        self.unmapped_obstacles.clear()
        self.moving_obstacles.clear()

    def step(self, dt: float) -> None:
        for obs in self.moving_obstacles:
            obs.step(dt, self)

    def is_static_occupied(self, x: float, y: float, radius: float = 0.0) -> bool:
        """Check if a circle at (x, y) with given radius overlaps any static cell."""
        if x - radius < 0 or x + radius > self.world_width:
            return True
        if y - radius < 0 or y + radius > self.world_height:
            return True

        min_r = max(0, int(math.floor((y - radius) / self.resolution)))
        max_r = min(self.height - 1, int(math.floor((y + radius) / self.resolution)))
        min_c = max(0, int(math.floor((x - radius) / self.resolution)))
        max_c = min(self.width - 1, int(math.floor((x + radius) / self.resolution)))

        for r in range(min_r, max_r + 1):
            for c in range(min_c, max_c + 1):
                if self.static_grid[r, c] == 1:
                    # Closest point on cell AABB to circle center
                    cx0 = c * self.resolution
                    cx1 = (c + 1) * self.resolution
                    cy0 = r * self.resolution
                    cy1 = (r + 1) * self.resolution
                    closest_x = min(max(x, cx0), cx1)
                    closest_y = min(max(y, cy0), cy1)
                    if math.hypot(x - closest_x, y - closest_y) < radius - 1e-6:
                        return True
        return False

    def check_collision(self, x: float, y: float, radius: float) -> bool:
        """Check if a robot at (x, y, radius) collides with any obstacle."""
        if self.is_static_occupied(x, y, radius):
            return True
        for obs in self.unmapped_obstacles:
            if math.hypot(x - obs.x, y - obs.y) < radius + obs.radius - 1e-6:
                return True
        for obs in self.moving_obstacles:
            if math.hypot(x - obs.x, y - obs.y) < radius + obs.radius - 1e-6:
                return True
        return False

    def min_clearance(self, x: float, y: float, radius: float) -> float:
        """Compute minimum distance from robot boundary to any obstacle."""
        min_d = min(
            x - radius,
            self.world_width - (x + radius),
            y - radius,
            self.world_height - (y + radius),
        )
        # Check nearby static cells
        search_cells = int(math.ceil(3.0 / self.resolution))
        r0, c0 = self.world_to_grid(x, y)
        for r in range(max(0, r0 - search_cells), min(self.height, r0 + search_cells + 1)):
            for c in range(max(0, c0 - search_cells), min(self.width, c0 + search_cells + 1)):
                if self.static_grid[r, c] == 1:
                    cx0 = c * self.resolution
                    cx1 = (c + 1) * self.resolution
                    cy0 = r * self.resolution
                    cy1 = (r + 1) * self.resolution
                    closest_x = min(max(x, cx0), cx1)
                    closest_y = min(max(y, cy0), cy1)
                    d = math.hypot(x - closest_x, y - closest_y) - radius
                    if d < min_d:
                        min_d = d
        for obs in self.unmapped_obstacles:
            d = math.hypot(x - obs.x, y - obs.y) - (radius + obs.radius)
            if d < min_d:
                min_d = d
        for obs in self.moving_obstacles:
            d = math.hypot(x - obs.x, y - obs.y) - (radius + obs.radius)
            if d < min_d:
                min_d = d
        return min_d
