"""Read RobotWork Q tables without its training environment or a stored trajectory."""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path


GROUND, CARRIED, DELIVERED = range(3)
DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))
COMMANDS = ('w', 'a', 'd')


@dataclass(frozen=True)
class PolicyState:
    x: int = 0
    y: int = 0
    direction: int = 0
    blue: int = GROUND
    red: int = GROUND

    @property
    def key(self):
        return self.x, self.y, self.direction, self.blue, self.red

    @property
    def complete(self):
        return self.blue == self.red == DELIVERED


class JsonPolicy:
    def __init__(self, path, maze):
        self.path = Path(path).resolve()
        self.model_bytes = self.path.read_bytes()
        self.config_bytes = (self.path.parent / 'config.json').read_bytes()
        data = json.loads(self.model_bytes)
        self.training_actions = data.get('real_updates') if isinstance(data, dict) else None
        self.config = json.loads(self.config_bytes)
        if not isinstance(self.config, dict):
            raise ValueError('Model config.json must be an object')
        if self.config.get('algorithm') != 'qlearning':
            raise ValueError('Expected a RobotWork Q-learning / Dyna-Q JSON model')
        if self.config.get('action_names') != ['forward', 'left_90', 'right_90']:
            raise ValueError('当前只支持前进、左转90°、右转90°三个动作；旧四动作模型需重新训练。')
        if maze.grid != 16 or maze.start != (0, 0):
            raise ValueError('RobotWork models require a 16x16 map and start cell [0, 0]')
        self.maze = maze
        self.balls = tuple(self.coordinate(self.config[name]) for name in ('blue', 'red'))
        self.targets = ((7, 7), (8, 8))  # RobotWork/draw_map.py TARGETS: blue, red.
        if not all(target in maze.destinations.values() for target in self.targets):
            raise ValueError('Maze destinations do not match the RobotWork blue/red targets')
        self.max_actions = self.config.get('max_actions', 1000)
        if type(self.max_actions) is not int or self.max_actions <= 0:
            raise ValueError('Invalid model max_actions')
        self.table = {}
        if not isinstance(data, dict) or not isinstance(data.get('table'), list):
            raise ValueError('Select q_table.json, not config.json or a saved trajectory')
        for item in data['table']:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError('Invalid Q-table entry')
            key, values = item
            if (not isinstance(key, list) or len(key) != 5 or
                    any(type(v) is not int for v in key) or
                    not 0 <= key[0] < 16 or not 0 <= key[1] < 16 or
                    not 0 <= key[2] < 4 or any(v not in range(3) for v in key[3:])):
                raise ValueError(f'Invalid Q state: {key}')
            if (not isinstance(values, list) or len(values) != 3 or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
                raise ValueError('Q values must be three finite numbers')
            if tuple(key) in self.table:
                raise ValueError(f'Duplicate Q state: {key}')
            self.table[tuple(key)] = tuple(values)
        if not self.table:
            raise ValueError('The Q table is empty')
        self.initial = self.settle(PolicyState())

    @staticmethod
    def coordinate(value):
        if (not isinstance(value, list) or len(value) != 2 or
                any(type(v) is not int or not 0 <= v < 16 for v in value)):
            raise ValueError(f'Invalid model ball coordinate: {value}')
        return tuple(value)

    def settle(self, state):
        statuses = [state.blue, state.red]
        position = (state.x, state.y)
        while True:
            if CARRIED in statuses:
                index = statuses.index(CARRIED)
                if position != self.targets[index]:
                    break
                statuses[index] = DELIVERED
            else:
                index = next((i for i in range(2) if statuses[i] == GROUND and position == self.balls[i]), None)
                if index is None:
                    break
                statuses[index] = CARRIED
        return replace(state, blue=statuses[0], red=statuses[1])

    def predict(self, state):
        try:
            values = self.table[state.key]
        except KeyError as error:
            raise ValueError(f'Model has no Q values for observed state {state.key}') from error
        # np.argmax in RobotWork uses the first action when values tie.
        return max(range(len(COMMANDS)), key=lambda action: values[action])

    def transition(self, state, action):
        if state.complete:
            raise ValueError('The model task is already complete')
        if action == 0:
            if self.maze.cells[state.y][state.x] & (1, 2, 4, 8)[state.direction]:
                return state
            dx, dy = DIRECTIONS[state.direction]
            state = replace(state, x=state.x + dx, y=state.y + dy)
        elif action in (1, 2):
            state = replace(state, direction=(state.direction + {1: -1, 2: 1}[action]) % 4)
        else:
            raise ValueError(f'Invalid policy action: {action}')
        return self.settle(state)

    def target_pose(self, state):
        x, y = self.maze.cell_center((state.x, state.y))
        return x, y, math.pi / 2 - state.direction * math.pi / 2

    def observe(self, pose, previous):
        x, y, yaw = pose
        ox, oy = self.maze.origin
        size = self.maze.cell_size
        column, row = round((x - ox) / size - .5), round((y - oy) / size - .5)
        direction = round((math.pi / 2 - yaw) / (math.pi / 2)) % 4
        if not (0 <= column < 16 and 0 <= row < 16):
            raise ValueError('Robot left the model map')
        expected_x, expected_y = self.maze.cell_center((column, row))
        expected_yaw = math.pi / 2 - direction * math.pi / 2
        yaw_error = math.atan2(math.sin(yaw - expected_yaw), math.cos(yaw - expected_yaw))
        if math.hypot(x - expected_x, y - expected_y) > .065 or abs(yaw_error) > math.radians(6):
            raise ValueError(f'Robot did not reach a grid-centred cardinal pose: {pose}')
        return self.settle(PolicyState(column, row, direction, previous.blue, previous.red))

    def rollout(self):
        state, actions, seen = self.initial, [], {}
        while not state.complete:
            if state in seen:
                raise ValueError(self.training_diagnostic(
                    f'This model policy loops at state {state.key} after {len(actions)} actions '
                    f'(cycle length {len(actions)-seen[state]}).'))
            if len(actions) >= self.max_actions:
                raise ValueError(self.training_diagnostic(f'This model exceeds max_actions={self.max_actions}.'))
            seen[state] = len(actions)
            action = self.predict(state)
            actions.append(action)
            state = self.transition(state, action)
        return actions

    def training_diagnostic(self, reason):
        budget = self.config.get('timesteps')
        if type(self.training_actions) is int and type(budget) is int:
            reason += f' 训练进度：{self.training_actions}/{budget} 次动作。'
            if self.training_actions < budget:
                reason += ' 这是未完成训练的模型快照，请使用 --resume 续训；--headless 可无窗口不限速训练。'
            else:
                reason += ' 当前确定性策略尚未成功，请增加训练预算并重新评估。'
        return reason


def select_model(runs_dir, maze, model=''):
    if model:
        policy = JsonPolicy(model, maze)
        policy.rollout()
        return policy
    paths = sorted(Path(runs_dir).rglob('q_table.json'),
                   key=lambda path: (path.stat().st_mtime_ns, str(path)), reverse=True)
    errors = []
    for path in paths:
        try:
            policy = JsonPolicy(path, maze)
            policy.rollout()
            return policy
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f'{path}: {error}')
    raise ValueError('No compatible trained Q-table found in ' + str(runs_dir) +
                     ('\n' + '\n'.join(errors) if errors else ''))
