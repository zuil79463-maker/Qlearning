"""Closed-loop half-metre moves and quarter turns, independent of ROS."""

from collections import deque
import math

from .simulation import RobotSimulation


FORWARD_DISTANCE = .5
CRUISE_SPEED = 1.08
TURN_SPEED = 4.2
STEP_COSTS = {'w': 1, 'a': 1, 'd': 1}


def angle_error(target, actual):
    return math.atan2(math.sin(target - actual), math.cos(target - actual))


class DiscreteMotion:
    def __init__(self, maze):
        self.geometry = RobotSimulation(maze, radius=.12)
        self.queue = deque()
        self.step = 0
        self.action_count = 0
        self.active = None
        self.last_result = 'ready'
        self.last_command = ''

    def accept(self, command, target=None, continuous=False):
        if command not in STEP_COSTS:
            return False
        self.step += STEP_COSTS[command]
        self.action_count += 1
        self.queue.append((self.step, command, target, continuous))
        return True

    def stop(self, result='stopped'):
        self.queue.clear()
        self.active = None
        self.last_result = result

    def start_next(self, pose, now):
        number, command, target, continuous = self.queue.popleft()
        x, y, yaw = pose
        if command in ('a', 'd') and target is not None and abs(angle_error(target[2], yaw)) > math.radians(96):
            self.last_command, self.last_result = command, 'invalid_turn_target'
            return
        heading = target[2] if target is not None else yaw
        requested = FORWARD_DISTANCE
        if target is not None and command == 'w':
            requested = max(0., (target[0] - x) * math.cos(heading) + (target[1] - y) * math.sin(heading))
        distance = requested
        if command == 'w':
            # Scan the entire commanded segment, never jumping across a thin wall.
            distance = 0.
            for index in range(1, math.ceil(requested / .005) + 1):
                candidate = min(requested, index * .005)
                if not self.geometry.is_free(x + candidate * math.cos(heading),
                                             y + candidate * math.sin(heading)):
                    break
                distance = candidate
        self.active = dict(step=number, command=command, start=(x, y, heading), started=now,
                           distance=distance, requested=requested, target=target,
                           continuous=continuous and command == 'w' and distance >= requested - 1e-9,
                           yaw=target[2] if target is not None else yaw +
                           {'a': math.pi / 2, 'd': -math.pi / 2}.get(command, 0.))
        self.last_command = command
        self.last_result = 'running'

    def update(self, pose, now):
        if self.active is None:
            if not self.queue:
                return 0., 0.
            self.start_next(pose, now)
            if self.active is None:
                return 0., 0.
        action = self.active
        x, y, yaw = pose
        sx, sy, heading = action['start']
        if now - action['started'] > 40:
            self.stop('timeout')
            return 0., 0.
        if action['command'] == 'w':
            progress = (x - sx) * math.cos(heading) + (y - sy) * math.sin(heading)
            error = action['distance'] - progress
            if error <= .004:
                self.last_result = 'completed' if action['distance'] >= action['requested'] - 1e-9 else 'blocked'
                self.active = None
                return (CRUISE_SPEED, 0.) if action['continuous'] else (0., 0.)
            if not self.geometry.is_free(x + .015 * math.cos(yaw), y + .015 * math.sin(yaw)):
                self.last_result, self.active = 'blocked', None
                return 0., 0.
            correction = angle_error(heading, yaw) * 18
            if action['target'] is not None:
                tx, ty, _ = action['target']
                correction += 24 * (-(tx - x) * math.sin(heading) + (ty - y) * math.cos(heading))
            speed = CRUISE_SPEED if action['continuous'] else min(CRUISE_SPEED, max(.09, error * 9))
            return speed, max(-3., min(3., correction))
        error = angle_error(action['yaw'], yaw)
        if abs(error) <= math.radians(.5):
            self.last_result, self.active = 'completed', None
            return 0., 0.
        return 0., math.copysign(min(TURN_SPEED, max(.36, abs(error) * 12)), error)

    def status(self):
        return dict(step=self.step, action_count=self.action_count, busy=self.active is not None,
                    action=self.active['command'] if self.active else self.last_command,
                    active_step=self.active['step'] if self.active else None,
                    queued=len(self.queue), result=self.last_result)
