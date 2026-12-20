"""纯 Python 搬运规则与 BFS 最优解。训练和搜索共用同一状态转移。"""

from collections import deque
from dataclasses import dataclass

from draw_map import GRID_SIZE, HORIZONTAL_WALLS, VERTICAL_WALLS, TARGETS

COLORS = ("blue", "red")
DEFAULT_BLUE = (7, 11)
DEFAULT_RED = (2, 9)
DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))  # 上、右、下、左
ACTION_NAMES = ("前进", "左转", "右转")
ACTION_KEYS = ("forward", "left_90", "right_90")
GROUND, CARRIED, DELIVERED = range(3)


class ViewerClosed(Exception):
    """窗口关闭时中止训练，并由入口保存模型。"""


@dataclass(frozen=True)
class State:
    x: int = 0
    y: int = 0
    direction: int = 0
    blue: int = GROUND
    red: int = GROUND

    @property
    def position(self):
        return self.x, self.y

    @property
    def statuses(self):
        return self.blue, self.red

    @property
    def carrying(self):
        return next((COLORS[i] for i, s in enumerate(self.statuses)
                     if s == CARRIED), None)

    @property
    def complete(self):
        return self.blue == self.red == DELIVERED


class TransportTask:
    def __init__(self, blue=DEFAULT_BLUE, red=DEFAULT_RED):
        self.balls = (tuple(blue), tuple(red))
        for position in self.balls:
            if len(position) != 2 or any(type(v) is not int or not 0 <= v < GRID_SIZE
                                         for v in position):
                raise ValueError("球坐标必须是 0～15 之间的两个整数")
        self.targets = tuple(TARGETS[c] for c in COLORS)
        self.moves = {}
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                for d, (dx, dy) in enumerate(DIRECTIONS):
                    nx, ny = x + dx, y + dy
                    blocked = not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE)
                    if dx:
                        blocked |= any(wx == max(x, nx) and a <= y < b
                                       for wx, a, b in VERTICAL_WALLS)
                    else:
                        blocked |= any(wy == max(y, ny) and a <= x < b
                                       for wy, a, b in HORIZONTAL_WALLS)
                    self.moves[x, y, d] = (x, y) if blocked else (nx, ny)
        self.distances = {p: self._distances(p) for p in set(self.balls + self.targets)}
        reachable = self._distances((0, 0))
        unreachable = [p for p in self.balls + self.targets if p not in reachable]
        if unreachable:
            raise ValueError(f"坐标 {unreachable} 被实线墙隔离，起点不可达；请更换球坐标")
        self.initial, _ = self._settle(State())

    def _distances(self, start):
        distances = {start: 0}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            for d in range(4):
                neighbor = self.moves[x, y, d]
                if neighbor not in distances:
                    distances[neighbor] = distances[x, y] + 1
                    queue.append(neighbor)
        return distances

    def _settle(self, state):
        """同格自动拾取/投放，不计成本；重叠球按蓝球优先处理。"""
        statuses = list(state.statuses)
        events = []
        while True:
            if CARRIED in statuses:
                i = statuses.index(CARRIED)
                if state.position != self.targets[i]:
                    break
                statuses[i] = DELIVERED
                events.append("deliver_" + COLORS[i])
            else:
                i = next((i for i in range(2) if statuses[i] == GROUND
                          and state.position == self.balls[i]), None)
                if i is None:
                    break
                statuses[i] = CARRIED
                events.append("pickup_" + COLORS[i])
        return State(state.x, state.y, state.direction, *statuses), events

    def transition(self, state, action):
        if action not in range(len(ACTION_NAMES)):
            raise ValueError("动作必须为 0（前进）、1（左转90°）、2（右转90°）")
        if state.complete:
            raise RuntimeError("任务已经完成，请重置后再执行动作")
        if action == 0:
            position = self.moves[state.x, state.y, state.direction]
            if position == state.position:
                return state, 0, ["collision"]
            result = State(*position, state.direction, *state.statuses)
        else:
            direction = (state.direction + {1: -1, 2: 1}[action]) % 4
            result = State(state.x, state.y, direction, *state.statuses)
        result, events = self._settle(result)
        return result, 1, events

    def remaining_distance(self, state):
        """忽略转向的剩余运输距离，用作势函数，不提供动作示范。"""
        def distance(a, b):
            return self.distances[b][a]
        statuses = state.statuses
        if state.complete:
            return 0
        if CARRIED in statuses:
            i = statuses.index(CARRIED)
            value = distance(state.position, self.targets[i])
            j = 1 - i
            if statuses[j] != DELIVERED:
                value += distance(self.targets[i], self.balls[j])
                value += distance(self.balls[j], self.targets[j])
            return value
        remaining = [i for i in range(2) if statuses[i] != DELIVERED]
        options = []
        for first in remaining:
            value = distance(state.position, self.balls[first])
            value += distance(self.balls[first], self.targets[first])
            for second in remaining:
                if second != first:
                    value += distance(self.targets[first], self.balls[second])
                    value += distance(self.balls[second], self.targets[second])
            options.append(value)
        return min(options)

    def solve(self):
        """所有有效动作成本均为 1；跳过成本为 0 的撞墙自环。"""
        queue = deque([self.initial])
        parents = {self.initial: None}
        while queue:
            state = queue.popleft()
            if state.complete:
                actions = []
                while parents[state] is not None:
                    state, action = parents[state]
                    actions.append(action)
                return list(reversed(actions)), len(parents)
            for action in range(len(ACTION_NAMES)):
                next_state, cost, _ = self.transition(state, action)
                if cost and next_state not in parents:
                    parents[next_state] = (state, action)
                    queue.append(next_state)
        raise ValueError("没有可完成搬运的路径")

    def describe_path(self, actions, source):
        state = self.initial
        path = [dict(x=state.x, y=state.y, direction=state.direction,
                     carrying=state.carrying, statuses=state.statuses)]
        moves = turns = collisions = 0
        for action in actions:
            state, cost, events = self.transition(state, int(action))
            moves += int(action == 0 and cost == 1)
            turns += int(action != 0)
            collisions += int("collision" in events)
            path.append(dict(x=state.x, y=state.y, direction=state.direction,
                             carrying=state.carrying, statuses=state.statuses,
                             action=int(action), events=events))
        return dict(source=source, blue=self.balls[0], red=self.balls[1],
                    actions=list(map(int, actions)), path=path, steps=moves + turns,
                    moves=moves, turns=turns, collisions=collisions,
                    success=state.complete)


class Episode:
    """单回合运行记录；不依赖 Pygame、Gymnasium 或神经网络。"""
    def __init__(self, task, max_actions=1000, gamma=1.0, shaping=0.5):
        self.task = task
        self.max_actions = max_actions
        self.gamma = gamma
        self.shaping = shaping
        self.state = task.initial
        self.actions = []
        self.path = [(self.state.position, self.state.carrying, self.state.direction)]
        self.moves = self.turns = self.collisions = 0
        self.events = []
        self.last_action = None
        self.reward = self.total_reward = 0.0

    @property
    def steps(self):
        return self.moves + self.turns

    @property
    def ended(self):
        return self.state.complete or len(self.actions) >= self.max_actions

    def advance(self, action):
        if self.ended:
            raise RuntimeError("本回合已结束，请先重置")
        previous_distance = self.task.remaining_distance(self.state)
        self.state, cost, self.events = self.task.transition(self.state, action)
        self.moves += int(action == 0 and cost == 1)
        self.turns += int(action != 0)
        self.collisions += int("collision" in self.events)
        self.last_action = action
        self.actions.append(action)
        self.path.append((self.state.position, self.state.carrying, self.state.direction))
        next_distance = self.task.remaining_distance(self.state)
        # 训练与回放使用同一奖励规则，避免回放面板的奖励一直为零。
        self.reward = -float(cost) - (2.0 if "collision" in self.events else 0.0)
        self.reward += self.shaping * (previous_distance - self.gamma * next_distance)
        self.reward += 5 * sum(e.startswith("pickup_") for e in self.events)
        self.reward += 50 * sum(e.startswith("deliver_") for e in self.events)
        if self.state.complete:
            self.reward += 100
        self.total_reward += self.reward
        return cost
