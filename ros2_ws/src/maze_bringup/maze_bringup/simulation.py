"""Planar motion, swept collision checks, and wall ray casting without ROS."""

import math


class RobotSimulation:
    def __init__(self, maze, radius=.10, wall_thickness=.05):
        if not 0 < radius < maze.cell_size / 2:
            raise ValueError('Robot radius must fit inside a maze cell')
        if not 0 < wall_thickness < maze.cell_size:
            raise ValueError('Invalid wall thickness')
        self.maze = maze
        self.radius = radius
        self.clearance = radius + wall_thickness / 2
        self.walls = maze.wall_segments()
        self.reset()

    def reset(self, x=None, y=None, yaw=math.pi / 2):
        if x is None and y is None:
            x, y = self.maze.cell_center(self.maze.start)
        if x is None or y is None or not all(math.isfinite(v) for v in (x, y, yaw)):
            raise ValueError('Robot pose must be finite')
        if not self.is_free(x, y):
            raise ValueError('Robot pose intersects a wall or is outside the maze')
        self.x, self.y, self.yaw = x, y, yaw

    def is_free(self, x, y):
        ox, oy = self.maze.origin
        size = self.maze.grid * self.maze.cell_size
        if not ox < x < ox + size or not oy < y < oy + size:
            return False
        for (x0, y0), (x1, y1) in self.walls:
            px = min(max(x, x0), x1)
            py = min(max(y, y0), y1)
            if math.hypot(x - px, y - py) < self.clearance - 1e-9:
                return False
        return True

    def advance(self, linear, angular, dt):
        if not all(math.isfinite(v) for v in (linear, angular, dt)) or dt < 0:
            raise ValueError('Motion must be finite with a non-negative dt')
        if dt == 0:
            return 0., 0.
        count = max(1, math.ceil(abs(linear) * dt / .01),
                    math.ceil(abs(angular) * dt / .1))
        step = dt / count
        travelled = 0.
        for _ in range(count):
            if abs(angular) > 1e-9:
                nx = self.x + linear / angular * (
                    math.sin(self.yaw + angular * step) - math.sin(self.yaw))
                ny = self.y - linear / angular * (
                    math.cos(self.yaw + angular * step) - math.cos(self.yaw))
            else:
                nx = self.x + linear * step * math.cos(self.yaw)
                ny = self.y + linear * step * math.sin(self.yaw)
            if self.is_free(nx, ny):
                self.x, self.y = nx, ny
                travelled += linear * step
            self.yaw = math.atan2(math.sin(self.yaw + angular * step),
                                  math.cos(self.yaw + angular * step))
        return travelled / dt, angular

    def raycast(self, angle, max_range=4.):
        dx, dy = math.cos(angle), math.sin(angle)
        closest = max_range
        for (x0, y0), (x1, y1) in self.walls:
            if x0 == x1 and abs(dx) > 1e-10:
                distance = (x0 - self.x) / dx
                hit = self.y + distance * dy
                valid = y0 - 1e-9 <= hit <= y1 + 1e-9
            elif y0 == y1 and abs(dy) > 1e-10:
                distance = (y0 - self.y) / dy
                hit = self.x + distance * dx
                valid = x0 - 1e-9 <= hit <= x1 + 1e-9
            else:
                continue
            if valid and 0 <= distance < closest:
                closest = distance
        return closest if closest < max_range else math.inf
