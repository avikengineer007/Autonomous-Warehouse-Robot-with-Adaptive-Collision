"""A* global path planner with obstacle inflation and dynamic replanning."""
from __future__ import annotations

import heapq
import math
import numpy as np


class AStarPlanner:
    """Grid-based A* planner with Euclidean heuristic and obstacle inflation."""

    def __init__(
        self,
        static_grid: np.ndarray,
        resolution: float,
        inflation_radius: float = 0.32,
    ) -> None:
        self.static_grid = static_grid.copy()
        self.height, self.width = static_grid.shape
        self.resolution = resolution
        self.inflation_radius = inflation_radius
        self.dynamic_grid = np.zeros_like(static_grid, dtype=np.uint8)
        self._inflated_grid = self._build_inflated_grid()

    def _build_inflated_grid(self) -> np.ndarray:
        combined = np.clip(self.static_grid + self.dynamic_grid, 0, 1)
        inflated = combined.copy()
        cells = int(math.ceil(self.inflation_radius / self.resolution))
        if cells <= 0:
            return inflated

        occ_r, occ_c = np.where(combined == 1)
        for r, c in zip(occ_r, occ_c):
            r0 = max(0, r - cells)
            r1 = min(self.height, r + cells + 1)
            c0 = max(0, c - cells)
            c1 = min(self.width, c + cells + 1)
            for rr in range(r0, r1):
                for cc in range(c0, c1):
                    if math.hypot((rr - r) * self.resolution, (cc - c) * self.resolution) <= self.inflation_radius:
                        inflated[rr, cc] = 1
        return inflated

    def clear_dynamic_obstacles(self) -> None:
        self.dynamic_grid.fill(0)
        self._inflated_grid = self._build_inflated_grid()

    def mark_dynamic_points(self, points_world: list[tuple[float, float]]) -> None:
        """Mark sensor-detected obstacle points in the dynamic grid and re-inflate."""
        changed = False
        for wx, wy in points_world:
            c = int(math.floor(wx / self.resolution))
            r = int(math.floor(wy / self.resolution))
            if 0 <= r < self.height and 0 <= c < self.width:
                if self.static_grid[r, c] == 0 and self.dynamic_grid[r, c] == 0:
                    self.dynamic_grid[r, c] = 1
                    changed = True
        if changed:
            self._inflated_grid = self._build_inflated_grid()

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        c = max(0, min(self.width - 1, int(math.floor(x / self.resolution))))
        r = max(0, min(self.height - 1, int(math.floor(y / self.resolution))))
        return r, c

    def grid_to_world(self, r: int, c: int) -> tuple[float, float]:
        return (c + 0.5) * self.resolution, (r + 0.5) * self.resolution

    def is_path_blocked(self, path: list[tuple[float, float]]) -> bool:
        for wx, wy in path:
            r, c = self.world_to_grid(wx, wy)
            if self._inflated_grid[r, c] == 1:
                return True
        return False

    def plan(
        self,
        start_world: tuple[float, float],
        goal_world: tuple[float, float],
    ) -> list[tuple[float, float]]:
        """Compute A* path from start_world to goal_world. Returns [] if unreachable."""
        sr, sc = self.world_to_grid(*start_world)
        gr, gc = self.world_to_grid(*goal_world)

        # Allow start/goal even if on inflation fringe, as long as not in static wall
        if self.static_grid[sr, sc] == 1 or self.static_grid[gr, gc] == 1:
            return []

        neighbors = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
            (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
        ]

        open_heap: list[tuple[float, tuple[int, int]]] = []
        heapq.heappush(open_heap, (0.0, (sr, sc)))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {(sr, sc): 0.0}
        closed: set[tuple[int, int]] = set()

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == (gr, gc):
                path = []
                while current in came_from:
                    path.append(self.grid_to_world(*current))
                    current = came_from[current]
                path.append(self.grid_to_world(sr, sc))
                path.reverse()
                return path

            if current in closed:
                continue
            closed.add(current)

            cr, cc = current
            for dr, dc, cost in neighbors:
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < self.height and 0 <= nc < self.width):
                    continue
                if (nr, nc) != (gr, gc) and self._inflated_grid[nr, nc] == 1:
                    continue
                # Prevent corner cutting
                if dr != 0 and dc != 0:
                    if self._inflated_grid[cr + dr, cc] == 1 or self._inflated_grid[cr, cc + dc] == 1:
                        continue

                tentative_g = g_score[current] + cost
                if tentative_g < g_score.get((nr, nc), float("inf")):
                    came_from[(nr, nc)] = current
                    g_score[(nr, nc)] = tentative_g
                    h = math.hypot(gr - nr, gc - nc)
                    heapq.heappush(open_heap, (tentative_g + h, (nr, nc)))

        return []
