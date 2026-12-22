"""Pygame 2D visualization and interactive controls."""
from __future__ import annotations

import math
from typing import Callable
import pygame

from warehouse_robot.sim.world import WarehouseWorld
from warehouse_robot.sim.kinematics import RobotState


class WarehouseVisualizer:
    """Renders the warehouse map, robot, lidar rays, path, safety zone, and HUD."""

    def __init__(self, world: WarehouseWorld, scale: int = 44) -> None:
        pygame.init()
        self.world = world
        self.scale = scale
        self.hud_height = 70
        self.win_w = int(world.world_width * scale)
        self.win_h = int(world.world_height * scale) + self.hud_height
        self.screen = pygame.display.set_mode((self.win_w, self.win_h))
        pygame.display.set_caption("Autonomous Warehouse Robot - Adaptive Collision Avoidance")
        self.font = pygame.font.SysFont("consolas", 16)
        self.clock = pygame.time.Clock()

    def world_to_px(self, x: float, y: float) -> tuple[int, int]:
        return int(x * self.scale), int(y * self.scale)

    def px_to_world(self, px: int, py: int) -> tuple[float, float]:
        return px / self.scale, py / self.scale

    def handle_events(
        self,
        on_toggle_pause: Callable[[], None],
        on_reset: Callable[[], None],
        on_estop: Callable[[], None],
    ) -> bool:
        """Process Pygame events. Returns False if user closed the window."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    on_toggle_pause()
                elif event.key == pygame.K_r:
                    on_reset()
                elif event.key == pygame.K_e:
                    on_estop()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if my < self.win_h - self.hud_height:
                    wx, wy = self.px_to_world(mx, my)
                    self.world.add_unmapped_obstacle(wx, wy, radius=0.25)
        return True

    def render(
        self,
        robot: RobotState,
        robot_radius: float,
        state_name: str = "IDLE",
        battery: float = 100.0,
        safety_dist: float = 0.5,
        lidar_points: list[tuple[float, float]] | None = None,
        path: list[tuple[float, float]] | None = None,
        paused: bool = False,
        fps: int = 30,
    ) -> None:
        self.screen.fill((240, 242, 245))

        # Static grid
        cell_px = int(self.world.resolution * self.scale)
        for r in range(self.world.height):
            for c in range(self.world.width):
                if self.world.static_grid[r, c] == 1:
                    rect = pygame.Rect(c * cell_px, r * cell_px, cell_px, cell_px)
                    pygame.draw.rect(self.screen, (55, 65, 81), rect)

        # Zones
        for px, py in self.world.pickup_points:
            pygame.draw.circle(self.screen, (34, 197, 94), self.world_to_px(px, py), int(0.3 * self.scale))
        for dx, dy in self.world.drop_zones:
            pygame.draw.circle(self.screen, (59, 130, 246), self.world_to_px(dx, dy), int(0.3 * self.scale))
        for cx, cy in self.world.charging_docks:
            pygame.draw.circle(self.screen, (234, 179, 8), self.world_to_px(cx, cy), int(0.3 * self.scale))
        for mx, my, _ in self.world.floor_markers:
            pygame.draw.circle(self.screen, (168, 85, 247), self.world_to_px(mx, my), 4)

        # Unmapped & moving obstacles
        for obs in self.world.unmapped_obstacles:
            pygame.draw.circle(
                self.screen, (239, 68, 68), self.world_to_px(obs.x, obs.y), int(obs.radius * self.scale)
            )
        for obs in self.world.moving_obstacles:
            pygame.draw.circle(
                self.screen, (249, 115, 22), self.world_to_px(obs.x, obs.y), int(obs.radius * self.scale)
            )

        # Planned path
        if path and len(path) >= 2:
            pts = [self.world_to_px(x, y) for x, y in path]
            pygame.draw.lines(self.screen, (16, 185, 129), False, pts, 2)

        # Lidar rays
        rx, ry = self.world_to_px(robot.x, robot.y)
        if lidar_points:
            for lx, ly in lidar_points:
                pygame.draw.line(self.screen, (147, 197, 253), (rx, ry), self.world_to_px(lx, ly), 1)

        # Safety zone
        pygame.draw.circle(
            self.screen, (251, 191, 36), (rx, ry), max(1, int((robot_radius + safety_dist) * self.scale)), 1
        )

        # Robot body & heading
        r_px = max(4, int(robot_radius * self.scale))
        pygame.draw.circle(self.screen, (37, 99, 235), (rx, ry), r_px)
        hx = rx + int(r_px * math.cos(robot.theta))
        hy = ry + int(r_px * math.sin(robot.theta))
        pygame.draw.line(self.screen, (255, 255, 255), (rx, ry), (hx, hy), 3)

        # HUD
        hud_rect = pygame.Rect(0, self.win_h - self.hud_height, self.win_w, self.hud_height)
        pygame.draw.rect(self.screen, (31, 41, 55), hud_rect)
        info = (
            f"State: {state_name}  |  Speed: {robot.v:.2f} m/s  |  "
            f"Battery: {battery:.1f}%  |  {'PAUSED' if paused else 'RUNNING'}"
        )
        controls = "Controls: [Click] Add Obstacle  |  [Space] Pause  |  [R] Reset  |  [E] E-Stop"
        self.screen.blit(self.font.render(info, True, (243, 244, 246)), (12, self.win_h - 58))
        self.screen.blit(self.font.render(controls, True, (156, 163, 175)), (12, self.win_h - 30))

        pygame.display.flip()
        self.clock.tick(fps)

    def close(self) -> None:
        pygame.quit()
